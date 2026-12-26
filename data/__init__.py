import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from data.datasets import CounterfactualDataset, GalleryDataset, LUPersonDataset, PersonTrainDataset
from pccr.annotations import (counterfactual_pairs_as_identities, load_pchc_records, load_test_index,
                              load_train_list)

NORMALIZE = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


def _image_size(config):
    size = config['image_size']
    return (size, size) if isinstance(size, int) else tuple(size)


def build_transforms(config):
    size = _image_size(config)
    train = transforms.Compose([
        transforms.Resize(size),
        transforms.RandomHorizontalFlip(0.5),
        transforms.Pad(10),
        transforms.RandomCrop(size),
        transforms.ToTensor(),
        NORMALIZE,
        transforms.RandomErasing(scale=(0.02, 0.4), value=(0.48145466, 0.4578275, 0.40821073)),
    ])
    # Counterfactual samples: no crop / erasing, which could remove the edited body part.
    counterfactual = transforms.Compose([
        transforms.Resize(size),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(),
        NORMALIZE,
    ])
    test = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        NORMALIZE,
    ])
    return {'train': train, 'counterfactual': counterfactual, 'test': test}


def create_train_dataset(config):
    transform = build_transforms(config)['train']
    max_words = config.get('max_words', 72)
    if config['dataset'] == 'luperson':
        return LUPersonDataset(config['json_path'], config['lmdb_path'], transform, keys_path=config.get('keys_path'),
                               pid_level=config.get('pid_level', 'tracklet'), max_words=max_words)

    legacy = config['legacy']
    train_list = load_train_list(config['ann_file'], config['captions_per_image'],
                                 use_detailed_captions=legacy.get('use_detailed_captions', False))
    if legacy.get('cf_as_new_ids', False):
        train_list = counterfactual_pairs_as_identities(
            train_list, config['pchc_file'],
            sort_by_part_score=legacy.get('cf_sort_by_part_score', False),
            max_records=legacy.get('cf_max_records'),
            include_nondistinct=legacy.get('cf_include_nondistinct', False))
    num_pos = legacy.get('num_pos_samples', 4) if legacy.get('pos_swap_ratio', 0) > 0 else 0
    return PersonTrainDataset(train_list, transform, config['image_root'], max_words=max_words, num_pos=num_pos)


def create_counterfactual_dataset(config):
    """Dataset of PCHC samples for L_CRS, or None when the loss is disabled."""
    pchc = config['pchc']
    if not pchc.get('enable_crs', False):
        return None
    mode = pchc.get('crs_mode', 'pair')
    records = load_pchc_records(config['pchc_file'], part_sim_th=pchc.get('part_sim_th'),
                                require_edit=mode != 'no_cs')
    if not records:
        raise RuntimeError('no usable counterfactual records in {}'.format(config['pchc_file']))
    return CounterfactualDataset(records, build_transforms(config)['counterfactual'], config['image_root'],
                                 max_words=config.get('max_words', 72), crs_mode=mode)


def create_test_dataset(config, split='test', erase_ratio=0.0, erase_seed=0):
    index = load_test_index(config, split, erase_ratio, erase_seed)
    return GalleryDataset(index, build_transforms(config)['test'], config['image_root'])


def create_sampler(datasets, shuffles, num_tasks, global_rank):
    return [torch.utils.data.DistributedSampler(d, num_replicas=num_tasks, rank=global_rank, shuffle=s)
            for d, s in zip(datasets, shuffles)]


def create_loader(dataset, batch_size, is_train, sampler=None, num_workers=4):
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True, sampler=sampler,
                      shuffle=is_train and sampler is None, drop_last=is_train)
