"""Train / evaluate the PCCR retriever.

Training optimises L = L_ITC + L_ITM + omega * L_CRS, Eq. (10), where L_CRS uses the
counterfactual samples produced offline by tools/pchc_*.py. Evaluation reports the preliminary
ranking S^(0) before re-ranking. The test result with CRRM (Sec. 3.2) comes from scripts/test.sh.

    # train
    python train.py --config configs/cuhk.yaml --output_dir output/cuhk
    # train on several GPUs
    python -m torch.distributed.run --nproc_per_node=4 train.py --config configs/cuhk.yaml --output_dir output/cuhk
    # evaluate S^(0) only
    python train.py --config configs/cuhk.yaml --output_dir output/cuhk --evaluate
"""
import argparse
import datetime
import json
import os
import random
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import yaml

import utils
from data import create_counterfactual_dataset, create_loader, create_sampler, create_test_dataset, create_train_dataset
from models.pccr import build_model
from pccr.config import load_config
from pccr.metrics import evaluate_scores, format_result
from pccr.pchc import CRS_MODES
from pccr.retrieval import score_queries


def infinite(loader):
    """Endless iteration over a loader whose epoch length differs from the main loader."""
    epoch = 0
    while True:
        if hasattr(loader.sampler, 'set_epoch'):
            loader.sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


def train_one_epoch(model, data_loader, cf_iter, optimizer, epoch, device, config):
    model.train()
    crs_weight = config['pchc'].get('crs_weight', 0.1)

    metric_logger = utils.MetricLogger(delimiter='  ')
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.8f}'))
    for name in ('loss_itc', 'loss_itm', 'loss_crs'):
        metric_logger.add_meter(name, utils.SmoothedValue(window_size=1, fmt='{value:.4f}'))
    header = 'Train Epoch: [{}]'.format(epoch)

    for batch in metric_logger.log_every(data_loader, 100, header):
        image = batch['image'].to(device, non_blocking=True)
        pid = batch['pid'].to(device, non_blocking=True)
        pos_images = batch['pos_images'].to(device, non_blocking=True) if 'pos_images' in batch else None

        cf = None
        if cf_iter is not None:
            cf = {k: v.to(device, non_blocking=True) if k.startswith('img') else v for k, v in next(cf_iter).items()}

        losses = model(image, batch['caption'], pid, cf=cf,
                       pos_images=pos_images, pos_captions=batch.get('pos_captions'))
        loss = losses['itc'] + losses['itm'] + crs_weight * losses['crs']      # Eq. (10)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        metric_logger.update(loss_itc=losses['itc'].item(), loss_itm=losses['itm'].item(),
                             loss_crs=losses['crs'].item(), lr=optimizer.param_groups[0]['lr'])

    metric_logger.synchronize_between_processes()
    print('Averaged stats:', metric_logger.global_avg())
    return {k: '{:.8f}'.format(meter.global_avg) for k, meter in metric_logger.meters.items()}


def create_model(config, pretrained):
    legacy = config['legacy']
    return build_model(pretrained=pretrained, image_size=config['image_size'], vit=config['vit'],
                       vit_grad_ckpt=config['vit_grad_ckpt'], vit_ckpt_layer=config['vit_ckpt_layer'],
                       crs_margin=config['pchc'].get('crs_margin', 0.1),
                       crs_mode=config['pchc'].get('crs_mode', 'pair'),
                       legacy_mlm_prob=legacy.get('mlm_mask_prob', 0.0),
                       legacy_pos_swap_ratio=legacy.get('pos_swap_ratio', 0.0),
                       legacy_itm_raw_sim=legacy.get('itm_raw_sim', False))


def run_evaluation(args, config, device):
    dataset = create_test_dataset(config, args.split, args.erase_ratio, args.erase_seed)
    print('{} images: {}\t queries: {}'.format(args.split, len(dataset), len(dataset.index.text)))
    loader = create_loader(dataset, config['batch_size_test'], is_train=False)
    model = create_model(config, args.checkpoint).to(device)
    scores = score_queries(model, loader, device, k_test=config['k_test'])
    result = evaluate_scores(scores, dataset.index)
    if utils.is_main_process():
        print(format_result(result))
        with open(os.path.join(args.output_dir, 'evaluate.txt'), 'a') as f:
            f.write(json.dumps({**{'{}_{}'.format(args.split, k): v for k, v in result.items()},
                                'checkpoint': args.checkpoint, 'k_test': config['k_test'],
                                'erase_ratio': args.erase_ratio}) + '\n')
        if args.save_scores:
            np.save(os.path.join(args.output_dir, 'S0.npy'), scores)


def run_training(args, config, device):
    train_dataset = create_train_dataset(config)
    print('train pairs: {}\t train ids: {}'.format(len(train_dataset), len(train_dataset.img_ids)))
    cf_dataset = create_counterfactual_dataset(config)
    if cf_dataset is not None:
        print('counterfactual samples ({}): {}'.format(config['pchc'].get('crs_mode', 'pair'), len(cf_dataset)))
    # Pre-training has no test split of its own and is monitored on a benchmark.
    eval_config = load_config(config['eval_config'], data_root=args.data_root) if config.get('eval_config') else config
    test_dataset = create_test_dataset(eval_config, args.split)
    print('{} images: {}\t queries: {}'.format(args.split, len(test_dataset), len(test_dataset.index.text)))

    datasets = [train_dataset] + ([cf_dataset] if cf_dataset is not None else [])
    samplers = [None] * len(datasets)
    if args.distributed:
        samplers = create_sampler(datasets, [True] * len(datasets), utils.get_world_size(), utils.get_rank())
    train_loader = create_loader(train_dataset, config['batch_size_train'], is_train=True, sampler=samplers[0])
    cf_iter = None
    if cf_dataset is not None:
        cf_iter = infinite(create_loader(cf_dataset, config['pchc'].get('cf_batch_size', 8), is_train=True,
                                         sampler=samplers[1]))
    test_loader = create_loader(test_dataset, config['batch_size_test'], is_train=False)

    model = create_model(config, config['pretrained']).to(device)
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    optimizer = torch.optim.AdamW(params=[p for p in model.parameters() if p.requires_grad],
                                  lr=config['init_lr'], weight_decay=config['weight_decay'])

    best, best_epoch = 0, 0
    print('Start training')
    start_time = time.time()
    for epoch in range(config['max_epoch']):
        if args.distributed:
            train_loader.sampler.set_epoch(epoch)
        utils.cosine_lr_schedule(optimizer, epoch, config['max_epoch'], config['init_lr'], config['min_lr'])
        train_stats = train_one_epoch(model, train_loader, cf_iter, optimizer, epoch, device, config)

        if epoch % args.epoch_eval != 0 and epoch != config['max_epoch'] - 1:
            continue
        scores = score_queries(model_without_ddp, test_loader, device, k_test=config['k_test_train'])
        result = evaluate_scores(scores, test_dataset.index)
        if utils.is_main_process():
            print('epoch {}: {}'.format(epoch, format_result(result)))
            if result['r_mean'] > best:
                best, best_epoch = result['r_mean'], epoch
                torch.save({'model': model_without_ddp.state_dict(), 'optimizer': optimizer.state_dict(),
                            'config': config, 'epoch': epoch},
                           os.path.join(args.output_dir, 'checkpoint_best.pth'))
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps({**{'train_{}'.format(k): v for k, v in train_stats.items()},
                                    **{'{}_{}'.format(args.split, k): v for k, v in result.items()},
                                    'epoch': epoch, 'best_epoch': best_epoch}) + '\n')
        if args.distributed:
            torch.distributed.barrier()
    print('Training time {}'.format(datetime.timedelta(seconds=int(time.time() - start_time))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--data_root', help='dataset directory (default: data_root of the config)')
    parser.add_argument('--legacy', action='store_true', help='apply legacy_preset, the setting of the released checkpoints')
    parser.add_argument('--evaluate', action='store_true', help='evaluate S^(0), the ranking before CRRM')
    parser.add_argument('--checkpoint', default='', help='with --evaluate (default: <output_dir>/checkpoint_best.pth)')
    parser.add_argument('--split', default='test', choices=['test', 'val'],
                        help='split used for --evaluate and to select the best epoch')
    parser.add_argument('--erase_ratio', default=0.0, type=float, help='with --evaluate: fraction of query words to delete (Table 3)')
    parser.add_argument('--erase_seed', default=0, type=int)
    parser.add_argument('--save_scores', action='store_true', help='with --evaluate: save S^(0) as S0.npy')
    parser.add_argument('--epoch_eval', default=1, type=int, help='evaluate every n-th epoch')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    # overrides of the config
    overrides = ('max_epoch', 'batch_size_train', 'batch_size_test', 'init_lr', 'k_test', 'pretrained', 'pchc_file')
    parser.add_argument('--max_epoch', type=int)
    parser.add_argument('--batch_size_train', type=int)
    parser.add_argument('--batch_size_test', type=int)
    parser.add_argument('--init_lr', type=float)
    parser.add_argument('--k_test', type=int)
    parser.add_argument('--pretrained', help='initial weights for training')
    parser.add_argument('--pchc_file', help='PCHC records, e.g. those of an ablation')
    parser.add_argument('--crs_mode', choices=sorted(CRS_MODES) + ['off'],
                        help='variant of L_CRS; no_cs = ablation "w/o CS", off = BLIP baseline')
    args = parser.parse_args()

    config = load_config(args.config, legacy=args.legacy, data_root=args.data_root)
    for key in overrides:
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.crs_mode:
        config['pchc']['enable_crs'] = args.crs_mode != 'off'
        if args.crs_mode != 'off':
            config['pchc']['crs_mode'] = args.crs_mode
    if args.evaluate and not args.checkpoint:
        args.checkpoint = os.path.join(args.output_dir, 'checkpoint_best.pth')

    utils.init_distributed_mode(args)
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    os.makedirs(args.output_dir, exist_ok=True)
    if utils.is_main_process():
        name = 'config_eval.yaml' if args.evaluate else 'config.yaml'
        with open(os.path.join(args.output_dir, name), 'w') as f:
            yaml.safe_dump(config, f, sort_keys=False)

    (run_evaluation if args.evaluate else run_training)(args, config, torch.device(args.device))


if __name__ == '__main__':
    main()
