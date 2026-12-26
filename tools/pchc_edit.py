"""PCHC step 3b (Sec. 3.1.1): counterfactual image construction with Qwen-Image-Edit (Prompt 2).
Runs in an environment with diffusers >= 0.35 (QwenImageEditPipeline).

For every verified record (Isdistinction == 'yes'):
  * positive prompt from the target attribute alpha_b, negative prompt from the source
    attribute alpha_a (pccr/prompts.py)
  * the SCHP mask of the selected part p is the editable region: the edited image is
    composited back into I_a through the (slightly dilated, feathered) mask, so only that
    region changes
  * I_c is written to <image_root>/<pchc.edit_dir>/<name of the output file>/ and stored as
    `fuse_path`

The output is the `pchc_file` of the config, i.e. the PCHC records train.py reads.

    python tools/pchc_edit.py --config configs/cuhk.yaml --input annotations/pchc/cuhk_verified.json
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from PIL import Image, ImageFilter

from pccr import pchc, prompts
from pccr.config import load_config


def part_mask(parsing_root, img_path, part, scheme, size, dilate=5, feather=3):
    """Soft mask (H, W) in [0, 1] of the selected part, resized to the image size."""
    path = os.path.join(parsing_root, os.path.splitext(img_path)[0] + '.png')
    label = np.array(Image.open(path))
    mask = pchc.part_masks(label, scheme)[part]
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize(size, Image.NEAREST)
    if dilate > 0:
        m = m.filter(ImageFilter.MaxFilter(2 * dilate + 1))
    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(feather))
    return np.asarray(m, dtype=np.float32)[..., None] / 255.0


def composite(original, edited, mask):
    edited = edited.convert('RGB').resize(original.size, Image.BICUBIC)
    out = mask * np.asarray(edited, dtype=np.float32) + (1 - mask) * np.asarray(original, dtype=np.float32)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data_root', default=None)
    parser.add_argument('--input', default=None)
    parser.add_argument('--output', default=None, help='default: pchc_file of the config')
    parser.add_argument('--model_path', default=None)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--true_cfg_scale', type=float, default=4.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--save_every', type=int, default=100)
    args = parser.parse_args()

    from diffusers import QwenImageEditPipeline

    cfg = load_config(args.config, data_root=args.data_root)
    pc = cfg['pchc']
    inp = args.input or os.path.join('annotations', 'pchc', '{}_verified.json'.format(cfg['dataset']))
    out = args.output or cfg['pchc_file']

    with open(inp, 'r', encoding='utf-8') as f:
        records = json.load(f)
    if os.path.isfile(out):                       # resume: keep images that were already edited
        with open(out, 'r', encoding='utf-8') as f:
            previous = json.load(f)
        if not pchc.same_records(records, previous, ('caption', 'pos_image', 'caption_attribute', 'neg_caption_attribute')):
            raise SystemExit('{} exists and was not created from {}; choose another --output'.format(out, inp))
        for r, p in zip(records, previous):
            if p.get('fuse_path') and os.path.isfile(os.path.join(cfg['image_root'], p['fuse_path'])):
                r['fuse_path'] = p['fuse_path']

    # One folder per output file, so that ablations do not overwrite each other's images.
    edit_dir = '{}/{}'.format(pc.get('edit_dir', 'pchc_edit'), os.path.splitext(os.path.basename(out))[0])
    os.makedirs(os.path.join(cfg['image_root'], edit_dir), exist_ok=True)

    pipe = QwenImageEditPipeline.from_pretrained(args.model_path or cfg['editor']['model_path'],
                                                 torch_dtype=torch.bfloat16).to('cuda')
    pipe.set_progress_bar_config(disable=True)

    def save():
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

    todo = [i for i, r in enumerate(records) if r.get('Isdistinction') == 'yes' and not r.get('fuse_path')]
    print('{} records to edit'.format(len(todo)))
    for n, i in enumerate(todo):
        r = records[i]
        part = pchc.canonical_part(r['selected_part'])
        original = Image.open(os.path.join(cfg['image_root'], r['pos_image'])).convert('RGB')
        positive, negative = prompts.edit_prompts(pchc.PART_NAMES[part], r['caption_attribute'],
                                                  r['neg_caption_attribute'])
        edited = pipe(image=original, prompt=positive, negative_prompt=negative,
                      true_cfg_scale=args.true_cfg_scale, num_inference_steps=args.steps,
                      generator=torch.manual_seed(args.seed)).images[0]
        mask = part_mask(pc['parsing_root'], r['pos_image'], part, pc.get('schp_scheme', 'lip'), original.size)
        rel = '{}/{:06d}.jpg'.format(edit_dir, i)
        composite(original, edited, mask).save(os.path.join(cfg['image_root'], rel), quality=95)
        r['fuse_path'] = rel
        if (n + 1) % args.save_every == 0:
            save()
            print('[{}/{}]'.format(n + 1, len(todo)))
    save()
    print('wrote {} ({} counterfactual images)'.format(out, sum(bool(r.get('fuse_path')) for r in records)))


if __name__ == '__main__':
    main()
