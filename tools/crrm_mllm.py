"""CRRM, MLLM side (Sec. 3.2, Algorithm 1 lines 7-11). Runs in the MLLM environment.

For every low-confidence query in <out_dir>/candidates.json:
  * IGQR, Prompt 3: one enhanced query T^_k = MLLM(T_q, I_k) per candidate          Eq. (14)
  * SCS,  Prompt 4: attribute set A(T_q) extracted once from the original query       Eq. (16)
  * SCS,  Prompt 5: v_{k,l} for every candidate and attribute; v_k = mean_l v_{k,l}   Eq. (17)
Writes <out_dir>/mllm.json (resumable). Cost per query: K + 1 + K * |A(T_q)| MLLM calls.

    python tools/crrm_mllm.py --config configs/cuhk.yaml --out_dir output/cuhk/crrm
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pccr import prompts
from pccr.config import load_config
from pccr.crrm import semantic_confidence
from pccr.mllm import QwenVL, normalize_attributes, parse_attribute_list, parse_score


def process_chunk(mllm, chunk, image_root, args):
    """Run Prompts 3-5 for a list of candidate entries; returns mllm.json entries."""
    def img(path):
        return os.path.join(image_root, path)

    # Prompt 3 (IGQR): K calls per query.
    jobs = [(e, k) for e in chunk for k in range(len(e['topk_images']))]
    answers = mllm.ask([prompts.query_refinement(e['text']) for e, _ in jobs],
                       images=[[img(e['topk_images'][k])] for e, k in jobs],
                       max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    refined = {}
    for (e, k), ans in zip(jobs, answers):
        refined.setdefault(e['q'], [None] * len(e['topk_images']))[k] = ans or e['text']

    # Prompt 4 (attribute extraction): one call per query, unless annotated attributes are reused.
    attributes = {}
    need = []
    for e in chunk:
        given = normalize_attributes(e.get('attributes')) if args.use_annotation_attributes else []
        if given:
            attributes[e['q']] = given
        else:
            need.append(e)
    answers = mllm.ask([prompts.attribute_extraction(e['text']) for e in need],
                       max_new_tokens=128, batch_size=args.batch_size)
    for e, ans in zip(need, answers):
        attributes[e['q']] = parse_attribute_list(ans)

    # Prompt 5 (attribute verification): K * |A| calls per query.
    jobs = [(e, k, l) for e in chunk for k in range(len(e['topk_images'])) for l in range(len(attributes[e['q']]))]
    answers = mllm.ask([prompts.attribute_verification(attributes[e['q']][l]) for e, _, l in jobs],
                       images=[[img(e['topk_images'][k])] for e, k, _ in jobs],
                       max_new_tokens=8, batch_size=args.batch_size)
    scores = {e['q']: [[None] * len(attributes[e['q']]) for _ in e['topk_images']] for e in chunk}
    for (e, k, l), ans in zip(jobs, answers):
        scores[e['q']][k][l] = parse_score(ans)

    out = []
    for e in chunk:
        q = e['q']
        out.append({
            'q': q,
            'text': e['text'],
            'topk_images': e['topk_images'],
            'refined_queries': refined[q],
            'attributes': attributes[q],
            'attr_scores': scores[q],
            'semantic_conf': semantic_confidence(scores[q]).tolist(),
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data_root', default=None)
    parser.add_argument('--out_dir', required=True, help='directory with candidates.json')
    parser.add_argument('--model_path', default=None)
    parser.add_argument('--use_annotation_attributes', action='store_true',
                        help='reuse the "attributes" of test_ann_file, if it has any, instead of Prompt 4')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--queries_per_chunk', type=int, default=32)
    parser.add_argument('--max_new_tokens', type=int, default=160)
    args = parser.parse_args()

    cfg = load_config(args.config, data_root=args.data_root)
    with open(os.path.join(args.out_dir, 'candidates.json'), 'r', encoding='utf-8') as f:
        candidates = json.load(f)['candidates']
    out_path = os.path.join(args.out_dir, 'mllm.json')
    results = []
    if os.path.isfile(out_path):                     # resume
        with open(out_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        # Enhanced queries are conditioned on the candidates, so answers for other candidates
        # (e.g. of another checkpoint) must not be reused.
        current = {c['q']: (c['text'], c['topk_images']) for c in candidates}
        results = [r for r in results if current.get(r['q']) == (r.get('text'), r['topk_images'])]
    done = {r['q'] for r in results}
    todo = [c for c in candidates if c['q'] not in done]
    print('{} candidate queries, {} left'.format(len(candidates), len(todo)))

    mllm = QwenVL(args.model_path or cfg['mllm']['model_path'])
    for s in range(0, len(todo), args.queries_per_chunk):
        results += process_chunk(mllm, todo[s:s + args.queries_per_chunk], cfg['image_root'], args)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print('[{}/{}]'.format(min(s + args.queries_per_chunk, len(todo)), len(todo)))
    print('wrote', out_path)


if __name__ == '__main__':
    main()
