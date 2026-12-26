"""Import cached results of the original CRRM experiments into the layout of
tools/crrm_retrieve.py, so that `rerank` can reproduce them with numpy only.

--mllm    JSON list with one entry per test query (in dataset order):
            topk_images / top5_images            candidate images
            topk_scorces / top5_scores           their preliminary scores
            detailed_captions                    enhanced queries, one per candidate
            topk_vlm_scores / top5_vlm_scores    semantic confidences v_k
--s0      S^(0), (N_q, N_g) .npy
--views   S^(1) S^(2) ..., one (N_q, N_g) .npy per enhanced query

    python tools/crrm_import.py --config configs/icfg.yaml --mllm text_topk_vlms.json \
        --s0 score_test_t2i.npy --views score_test_t2i_top1.npy score_test_t2i_top2.npy score_test_t2i_top3.npy \
        --out_dir output/icfg/crrm
    python tools/crrm_retrieve.py rerank --config configs/icfg.yaml --out_dir output/icfg/crrm
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from pccr import crrm
from pccr.annotations import load_json, load_test_index
from pccr.config import load_config


def first(entry, *keys):
    return next((entry[k] for k in keys if entry.get(k) is not None), None)


def clean_scores(values, n):
    """v_k as n floats; missing values count as 0, as in the original experiments."""
    if values is None or isinstance(values, (int, float)):
        values = [values] * n
    values = [0.0 if v is None or v != v else float(v) for v in list(values)[:n]]
    return values + [0.0] * (n - len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data_root')
    parser.add_argument('--mllm', required=True)
    parser.add_argument('--s0', required=True)
    parser.add_argument('--views', required=True, nargs='+')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--max_margin', type=float, help='keep the queries with c < max_margin (default: tau_c)')
    args = parser.parse_args()

    cfg = load_config(args.config, data_root=args.data_root)
    index = load_test_index(cfg)
    params = crrm.CRRMParams.from_dict(cfg['crrm'])
    entries = load_json(args.mllm)
    S0 = np.load(args.s0, mmap_mode='r')
    views = [np.load(v, mmap_mode='r') for v in args.views]
    shape = (len(index.text), len(index.image))
    for name, a in [(args.s0, S0)] + list(zip(args.views, views)):
        if a.shape != shape:
            raise SystemExit('{} has shape {}, expected {}'.format(name, a.shape, shape))
    if len(entries) != shape[0]:
        raise SystemExit('{} has {} entries, expected {}'.format(args.mllm, len(entries), shape[0]))

    margin = np.concatenate([crrm.confidence_margin(S0[s:s + 1024]) for s in range(0, len(S0), 1024)])
    threshold = params.tau_c if args.max_margin is None else args.max_margin
    selected = np.flatnonzero(margin < threshold)
    os.makedirs(args.out_dir, exist_ok=True)
    out, same, K = [], 0, len(views)
    view_scores = np.lib.format.open_memmap(os.path.join(args.out_dir, 'view_scores.npy'), mode='w+',
                                            dtype=np.float32, shape=(len(selected) * K, shape[1]))
    for n, q in enumerate(selected):
        e = entries[q]
        images = first(e, 'topk_images', 'top5_images')[:K]
        same += images == [index.image[i] for i in crrm.top_k_indices(S0[q], K)]
        out.append({
            'q': int(q),
            'text': index.text[q],
            'topk_images': images,
            'topk_scores': first(e, 'topk_scorces', 'topk_scores', 'top5_scores')[:K],
            'refined_queries': e['detailed_captions'][:K],
            'semantic_conf': clean_scores(first(e, 'topk_vlm_scores', 'top5_vlm_scores'), K),
        })
        for k in range(K):
            view_scores[n * K + k] = views[k][q]
    view_scores.flush()
    with open(os.path.join(args.out_dir, 'view_scores.npy.json'), 'w') as f:
        json.dump({'digest': crrm.views_digest(out), 'imported_from': args.views}, f, indent=2)
    np.save(os.path.join(args.out_dir, 'S0.npy'), S0)
    with open(os.path.join(args.out_dir, 'mllm.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out_dir, 'candidates.json'), 'w', encoding='utf-8') as f:
        json.dump({'dataset': cfg['dataset'], 'k_test': cfg['k_test'], 'threshold': threshold,
                   'top_k': K, 'imported_from': args.mllm, 'candidates': []}, f, indent=2)
    print('imported {} queries with {} views each -> {}'.format(len(out), K, args.out_dir))
    print('candidates used by the MLLM equal the top-{} of S^(0) for {:.1f}% of them'.format(K, 100.0 * same / max(len(out), 1)))


if __name__ == '__main__':
    main()
