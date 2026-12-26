"""CRRM, retriever side (Sec. 3.2, Algorithm 1). Runs in the retriever environment.

Stage 1  `candidates`  (Alg. 1 lines 1-6)
    S^(0) for all test queries (Eq. 11), confidence margin c (Eq. 12), and the top-K
    candidates (Eq. 13) of every query with c < tau_c. Writes <out_dir>/S0.npy and
    <out_dir>/candidates.json for tools/crrm_mllm.py.

Stage 2  tools/crrm_mllm.py writes <out_dir>/mllm.json.

Stage 3  `rerank`  (Alg. 1 lines 10, 12-17)
    Scores the enhanced queries against the gallery (Eq. 15) with the same scoring function as
    S^(0), caches them as <out_dir>/view_scores.npy, fuses them (Eq. 18-22) and evaluates.
    Once view_scores.npy exists this stage only needs numpy.

scripts/test.sh runs the three stages:

    python tools/crrm_retrieve.py candidates --config configs/cuhk.yaml \
        --checkpoint output/cuhk/checkpoint_best.pth --out_dir output/cuhk/crrm
    python tools/crrm_mllm.py --config configs/cuhk.yaml --out_dir output/cuhk/crrm
    python tools/crrm_retrieve.py rerank --config configs/cuhk.yaml \
        --checkpoint output/cuhk/checkpoint_best.pth --out_dir output/cuhk/crrm

Studies of the paper
    Table 2(c)  candidates --all, then rerank --no_gating [--no_scs]
    Table 3     candidates --erase_ratio 0.2 (0.4, 0.6) with a separate --out_dir per ratio
    Fig. 4      candidates --all --top_k 5, then rerank --sensitivity
"""
import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from pccr import crrm
from pccr.annotations import load_test_index
from pccr.config import load_config
from pccr.metrics import evaluate_scores, format_result, per_query_metrics, summarize

# Values tried by --sensitivity, one parameter at a time around the setting of the config.
SENSITIVITY = {
    'top_k': [1, 2, 3, 4, 5],
    'tau_c': [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4],
    'mu_s': [0.2, 0.4, 0.6, 0.8],           # mu_v = 1 - mu_s
    'delta': [0.4, 0.5, 0.6, 0.7, 0.8],
    'eta': [0.2, 0.4, 0.6, 0.8],
    'lam': [0.5, 0.7, 0.8, 0.9, 0.95],
}


def write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def retriever(args, cfg, dataset):
    """(model, gallery loader, device); torch is only imported when scores have to be computed."""
    import torch
    from data import create_loader
    from models.pccr import build_model

    if not args.checkpoint:
        raise SystemExit('--checkpoint is required to compute scores')
    device = torch.device(args.device)
    model = build_model(pretrained=args.checkpoint, image_size=cfg['image_size'], vit=cfg['vit'])
    return model.to(device).eval(), create_loader(dataset, cfg['batch_size_test'], is_train=False), device


def stage_candidates(args, cfg, params):
    from data import create_test_dataset
    from pccr.retrieval import score_queries

    dataset = create_test_dataset(cfg, 'test', args.erase_ratio, args.erase_seed)
    index = dataset.index
    model, loader, device = retriever(args, cfg, dataset)
    S0 = score_queries(model, loader, device, k_test=cfg['k_test'])                     # Eq. (11)
    np.save(os.path.join(args.out_dir, 'S0.npy'), S0)
    print('before re-ranking:', format_result(evaluate_scores(S0, index)))

    margin = crrm.confidence_margin(S0)                                                 # Eq. (12)
    threshold = None if args.all else params.tau_c
    selected = np.arange(len(margin)) if args.all else np.flatnonzero(margin < threshold)
    candidates = []
    for q in selected:
        idx = crrm.top_k_indices(S0[q], params.top_k)                                   # Eq. (13)
        candidates.append({
            'q': int(q),
            'text': index.text[q],
            'margin': float(margin[q]),
            'topk_indices': idx.tolist(),
            'topk_images': [index.image[i] for i in idx],
            'topk_scores': S0[q, idx].tolist(),
            'attributes': index.attributes[q],
        })
    write_json(os.path.join(args.out_dir, 'candidates.json'), {
        'dataset': cfg['dataset'], 'checkpoint': args.checkpoint, 'k_test': cfg['k_test'],
        'threshold': threshold, 'top_k': params.top_k,
        'erase_ratio': args.erase_ratio, 'erase_seed': args.erase_seed, 'candidates': candidates})
    print('{} of {} queries selected ({}) -> {}'.format(
        len(candidates), len(margin), 'all' if args.all else 'c < {}'.format(threshold), args.out_dir))


def load_views(args, cfg, index, S0, meta):
    """{query index: view} for crrm.rerank_rows, from mllm.json and the (cached) view scores."""
    mllm_out = read_json(os.path.join(args.out_dir, 'mllm.json'))
    # Unlike the dataset captions, enhanced queries are tokenised as generated (no pre_caption).
    texts = [t for e in mllm_out for t in e['refined_queries']]
    cache = os.path.join(args.out_dir, 'view_scores.npy')
    digest = crrm.views_digest(mllm_out)
    if os.path.isfile(cache) and not args.recompute:
        view_scores = np.load(cache, mmap_mode='r')
        if view_scores.shape != (len(texts), len(index.image)) or read_json(cache + '.json')['digest'] != digest:
            raise SystemExit('{} was not computed from the current mllm.json; use --recompute'.format(cache))
    else:
        if args.checkpoint and meta.get('checkpoint') not in (None, args.checkpoint):
            print('warning: S0.npy was computed with {}'.format(meta['checkpoint']))
        from data import create_test_dataset
        from pccr.retrieval import encode_images, encode_texts, score_t2i

        model, loader, device = retriever(args, cfg, create_test_dataset(cfg))
        gallery = encode_images(model, loader, device)          # computed once, reused for every view
        view_scores = np.zeros((len(texts), len(index.image)), dtype=np.float32)
        for s in range(0, len(texts), 4096):                    # Eq. (15), in chunks to bound GPU memory
            view_scores[s:s + 4096] = score_t2i(model, *encode_texts(model, texts[s:s + 4096], device), *gallery,
                                                device, k_test=meta.get('k_test') or cfg['k_test'],
                                                log_header='Views {}:'.format(s))
        np.save(cache, view_scores)
        write_json(cache + '.json', {'digest': digest, 'checkpoint': args.checkpoint})

    path_index = {p: i for i, p in enumerate(index.image)}
    views, row = {}, 0
    for e in mllm_out:
        K = len(e['refined_queries'])
        scores = e.get('topk_scores')
        if scores is None:
            scores = S0[e['q'], [path_index[p] for p in e['topk_images'][:K]]]
        views[e['q']] = {'view_scores': view_scores[row:row + K],
                         'topk_scores': np.asarray(scores[:K], dtype=np.float64),
                         'semantic_conf': np.asarray(e['semantic_conf'][:K], dtype=np.float64)}
        row += K
    return views


def stage_rerank(args, cfg, params):
    meta = read_json(os.path.join(args.out_dir, 'candidates.json'))
    index = load_test_index(cfg, 'test', meta.get('erase_ratio', 0.0), meta.get('erase_seed', 0))
    S0 = np.load(os.path.join(args.out_dir, 'S0.npy'), mmap_mode='r')
    if S0.shape != (len(index.text), len(index.image)):
        raise SystemExit('S0.npy has shape {}, expected {}'.format(S0.shape, (len(index.text), len(index.image))))
    views = load_views(args, cfg, index, S0, meta)

    # Only re-ranked rows change, so metrics are updated for those rows only.
    margin = np.concatenate([crrm.confidence_margin(S0[s:s + 1024]) for s in range(0, len(S0), 1024)])
    base_ranks, base_ap = per_query_metrics(S0, np.arange(len(S0)), index.img2pid, index.txt2pid)

    def run(p):
        rows, info = crrm.rerank_rows(S0, views, p, margin)
        ranks, ap = base_ranks.copy(), base_ap.copy()
        qs = np.fromiter(rows, dtype=np.int64, count=len(rows))
        for s in range(0, len(qs), 512):
            part = qs[s:s + 512]
            ranks[part], ap[part] = per_query_metrics(np.stack([rows[q] for q in part]), part,
                                                      index.img2pid, index.txt2pid)
        if info['missing']:
            print('warning: {} selected queries have no enhanced queries and keep S^(0); run `candidates` '
                  'with a larger tau_c or --all'.format(info['missing']))
        if rows and info['views_per_query'] < p.top_k:
            print('warning: top_k={} but only {} views per query are available'.format(p.top_k, info['views_per_query']))
        return rows, info, summarize(ranks, ap)

    base = summarize(base_ranks, base_ap)
    rows, info, result = run(params)
    print('before re-ranking:', format_result(base))
    print('re-ranked {reranked} of {num_queries} queries with {views_per_query} views each'.format(**info))
    print('test result (CRRM):', format_result(result))
    write_json(os.path.join(args.out_dir, 'crrm_result.json'),
               {'params': asdict(params), 'S0': base, 'crrm': result, 'info': info})
    if args.save_scores:
        S_final = np.array(S0, dtype=np.float32)
        for q, row in rows.items():
            S_final[q] = row
        np.save(os.path.join(args.out_dir, 'S_final.npy'), S_final)

    if args.sensitivity:
        with open(os.path.join(args.out_dir, 'sensitivity.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['parameter', 'value', 'R@1', 'R@5', 'R@10', 'mAP', 'reranked'])
            for name, values in SENSITIVITY.items():
                for value in values:
                    change = {name: value, 'mu_v': round(1 - value, 6)} if name == 'mu_s' else {name: value}
                    _, inf, r = run(replace(params, **change))
                    print('{:6s} {:<5} {}'.format(name, value, format_result(r)))
                    writer.writerow([name, value] + ['{:.4f}'.format(r[k]) for k in ('img_r1', 'img_r5', 'img_r10', 'mAP')]
                                    + [inf['reranked']])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['candidates', 'rerank'])
    parser.add_argument('--config', required=True)
    parser.add_argument('--data_root', help='dataset directory (default: data_root of the config)')
    parser.add_argument('--checkpoint', help='trained PCCR retriever')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--device', default='cuda')
    for name, kind in (('top_k', int), ('mu_s', float), ('mu_v', float), ('delta', float), ('eta', float),
                       ('lam', float), ('tau_c', float)):
        parser.add_argument('--' + name, type=kind, help='default: crrm.{} of the config'.format(name))
    group = parser.add_argument_group('candidates')
    group.add_argument('--all', action='store_true', help='send every query to the MLLM, not only c < tau_c')
    group.add_argument('--erase_ratio', type=float, default=0.0, help='fraction of query words to delete (Table 3)')
    group.add_argument('--erase_seed', type=int, default=0)
    group = parser.add_argument_group('rerank')
    group.add_argument('--no_scs', action='store_true', help='ablation: uniform view weights')
    group.add_argument('--no_gating', action='store_true', help='ablation: refine every query')
    group.add_argument('--sensitivity', action='store_true', help='vary one parameter at a time -> sensitivity.csv')
    group.add_argument('--recompute', action='store_true', help='ignore a cached view_scores.npy')
    group.add_argument('--save_scores', action='store_true', help='save S_final.npy')
    args = parser.parse_args()

    cfg = load_config(args.config, data_root=args.data_root)
    params = crrm.CRRMParams.from_dict(cfg['crrm'])
    changes = {k: getattr(args, k) for k in cfg['crrm'] if getattr(args, k, None) is not None}
    params = replace(params, scs=not args.no_scs, gating=not args.no_gating, **changes)
    os.makedirs(args.out_dir, exist_ok=True)
    (stage_candidates if args.stage == 'candidates' else stage_rerank)(args, cfg, params)


if __name__ == '__main__':
    main()
