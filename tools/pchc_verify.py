"""PCHC step 3a (Sec. 3.1.1): cross-modal semantic verification with the MLLM (Prompt 1).
Runs in the MLLM environment; text-only.

For every record of tools/pchc_mine.py:
  * skip the MLLM when sim(p^a_{m*}, p^b_{m*}) >= tau_p, since Eq. (7) cannot hold
  * ask the MLLM to compare T_a and T_b on the selected part -> (y_ab, alpha_a, alpha_b)
  * Eq. (6): D = 1[y_ab = yes AND alpha_a != NS AND alpha_b != NS]
  * T_c = T_a with alpha_a replaced by alpha_b
  * Isdistinction = 'yes' iff D = 1, the tau_p test of Eq. (7) holds and T_c could be built

    python tools/pchc_verify.py --config configs/cuhk.yaml \
        --input annotations/pchc/cuhk_candidates.json --output annotations/pchc/cuhk_verified.json

--no_verification ignores the MLLM's verdict y_ab (ablation "w/o SV"): every visually
discrepant part is edited as long as both captions name an attribute for it, which the editing
prompts need.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pccr import pchc, prompts
from pccr.config import load_config
from pccr.mllm import QwenVL, parse_json


def verify(record, answer, tau_p, use_verdict=True):
    parsed = parse_json(answer, expect=dict) or {}
    attr_a = parsed.get('attr_a')
    attr_b = parsed.get('attr_b')
    verdict = parsed.get('different', 'no') if use_verdict else 'yes'
    delta = pchc.semantic_discrepancy(verdict, attr_a, attr_b)                         # Eq. (6)
    new_caption = pchc.counterfactual_caption(record['caption'], attr_a, attr_b)
    construct = pchc.should_construct(delta, record['part_scores'].get(record['selected_part']), tau_p)  # Eq. (7)
    record.update({
        'Isdistinction': 'yes' if construct and new_caption else 'no',
        'caption_attribute': attr_a,
        'neg_caption_attribute': attr_b,
        'new_caption': new_caption,
        'fuse_path': record.get('fuse_path'),
        'mllm_answer': answer,
    })
    if construct and not new_caption:
        record['skip_reason'] = 'attr_a not found in caption'
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--input', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--model_path', default=None)
    parser.add_argument('--tau_p', type=float, default=None)
    parser.add_argument('--no_verification', action='store_true', help='ablation "w/o SV"')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--save_every', type=int, default=500)
    args = parser.parse_args()

    cfg = load_config(args.config)
    name = cfg['dataset']
    inp = args.input or os.path.join('annotations', 'pchc', '{}_candidates.json'.format(name))
    out = args.output or os.path.join('annotations', 'pchc', '{}_verified.json'.format(name))
    tau_p = args.tau_p if args.tau_p is not None else cfg['pchc'].get('tau_p', 0.65)

    with open(inp, 'r', encoding='utf-8') as f:
        records = json.load(f)
    done = {}
    if os.path.isfile(out):                       # resume
        with open(out, 'r', encoding='utf-8') as f:
            previous = json.load(f)
        if not pchc.same_records(records, previous):
            raise SystemExit('{} exists and was not created from {}; choose another --output'.format(out, inp))
        done = {i: r for i, r in enumerate(previous) if 'Isdistinction' in r}
        print('resuming: {} records already verified'.format(len(done)))

    todo = []
    for i, r in enumerate(records):
        if i in done:
            records[i] = done[i]
            continue
        r['selected_part'] = pchc.canonical_part(r['selected_part'])
        r['part_scores'] = {pchc.canonical_part(k): v for k, v in r['part_scores'].items()}
        if not r['part_scores'].get(r['selected_part'], 1.0) < tau_p:
            r.update({'Isdistinction': 'no', 'skip_reason': 'part similarity >= tau_p'})
            continue
        todo.append(i)
    print('{} records, {} sent to the MLLM (tau_p = {})'.format(len(records), len(todo), tau_p))

    mllm = QwenVL(args.model_path or cfg['mllm']['model_path'])

    def save():
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

    for n, start in enumerate(range(0, len(todo), args.batch_size)):
        idx = todo[start:start + args.batch_size]
        questions = [prompts.semantic_verification(records[i]['caption'], records[i]['neg_path_caption'],
                                                   pchc.PART_NAMES[records[i]['selected_part']]) for i in idx]
        answers = mllm.ask(questions, max_new_tokens=96, batch_size=args.batch_size)
        for i, ans in zip(idx, answers):
            records[i] = verify(records[i], ans, tau_p, use_verdict=not args.no_verification)
        if (n + 1) * args.batch_size % args.save_every < args.batch_size:
            save()
            print('[{}/{}]'.format(start + len(idx), len(todo)))
    save()
    print('Isdistinction = yes: {} / {}  -> {}'.format(
        sum(r.get('Isdistinction') == 'yes' for r in records), len(records), out))


if __name__ == '__main__':
    main()
