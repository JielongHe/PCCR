"""Reduce a training checkpoint to the weights PCCR uses, for release.

Drops the optimizer state, the training config (it contains local paths) and modules that
models/pccr.py does not have (e.g. BLIP's text decoder). train.py and the tools load the
result like any other checkpoint.

    python tools/export_checkpoint.py output/cuhk/checkpoint_best.pth pccr_cuhk.pth
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

KEEP = ('visual_encoder.', 'text_encoder.', 'vision_proj.', 'text_proj.', 'itm_head.')


def select_weights(state_dict):
    """Entries of the state dict that belong to the PCCR retriever."""
    kept = {k: v for k, v in state_dict.items() if k.startswith(KEEP)}
    missing = [p for p in KEEP if not any(k.startswith(p) for k in kept)]
    if missing:
        raise ValueError('not a PCCR / BLIP retriever checkpoint, missing: {}'.format(missing))
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input')
    parser.add_argument('output')
    args = parser.parse_args()
    if os.path.exists(args.output):
        raise SystemExit('{} exists'.format(args.output))

    import torch

    checkpoint = torch.load(args.input, map_location='cpu')
    weights = select_weights(checkpoint['model'])
    torch.save({'model': weights}, args.output)
    print('{} of {} tensors, {:.0f} MB -> {}'.format(
        len(weights), len(checkpoint['model']), os.path.getsize(args.output) / 2 ** 20, args.output))


if __name__ == '__main__':
    main()
