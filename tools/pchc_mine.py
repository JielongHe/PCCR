"""PCHC step 1 + 2 (Sec. 3.1.1): text-driven hard negative mining and part-level
discrepancy localisation. Runs in the retriever environment.

For every anchor pair (T_a, I_a) of the training split:
  * Eq. (1)-(2)  I_b = argmax_{I_j, ID(I_j) != ID(I_a)} s(T_a, I_j)
  * Eq. (3)      split I_a and I_b into M = 4 regions with SCHP label maps
  * Eq. (4)      sim(p^a_m, p^b_m): cosine of masked-average ViT patch features
  * Eq. (5)      p = the least similar region present in both images

SCHP (https://github.com/GoGoDuck912/Self-Correction-Human-Parsing) has to be run first;
its label maps are read from <pchc.parsing_root>/<image path with .png extension>.

    python tools/pchc_mine.py --config configs/cuhk.yaml --output annotations/pchc/cuhk_candidates.json

--random_negative draws I_b at random among the other identities (ablation "w/o HN").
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
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data import build_transforms
from models.pccr import build_model
from pccr import pchc
from pccr.annotations import load_train_list, pre_caption
from pccr.config import load_config
from pccr.retrieval import encode_texts


class ImageList(Dataset):
    def __init__(self, paths, image_root, transform):
        self.paths, self.image_root, self.transform = paths, image_root, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.image_root, self.paths[i])).convert('RGB')
        return self.transform(img), i


def parsing_path(parsing_root, img_path):
    return os.path.join(parsing_root, os.path.splitext(img_path)[0] + '.png')


def load_part_masks(parsing_root, img_path, scheme, grid, min_area):
    """SCHP label map -> {part: (h, w) soft mask on the ViT patch grid} (missing parts dropped)."""
    path = parsing_path(parsing_root, img_path)
    if not os.path.isfile(path):
        return None
    label = np.array(Image.open(path))
    out = {}
    for part, mask in pchc.part_masks(label, scheme).items():
        if mask.mean() < min_area:
            continue
        m = torch.from_numpy(mask.astype(np.float32))[None, None]
        out[part] = F.adaptive_avg_pool2d(m, grid)[0, 0]     # fraction of each patch covered
    return out


@torch.no_grad()
def part_similarities(tokens_a, tokens_b, masks_a, masks_b):
    """Eq. (4) for one image pair. tokens: (h*w, D) patch features."""
    scores = {}
    for part in pchc.PARTS:
        if part not in masks_a or part not in masks_b:
            scores[part] = pchc.MISSING_PART_SCORE
            continue
        wa = masks_a[part].reshape(-1, 1).to(tokens_a)
        wb = masks_b[part].reshape(-1, 1).to(tokens_b)
        fa = (tokens_a * wa).sum(0) / wa.sum().clamp_min(1e-6)
        fb = (tokens_b * wb).sum(0) / wb.sum().clamp_min(1e-6)
        scores[part] = float(F.cosine_similarity(fa, fb, dim=0))
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data_root', default=None)
    parser.add_argument('--checkpoint', default=None, help='retriever used for mining (default: config pretrained)')
    parser.add_argument('--output', default=None)
    parser.add_argument('--max_anchors', type=int, default=None, help='mine only the first N anchor pairs')
    parser.add_argument('--stride', type=int, default=1, help='use every n-th anchor pair')
    parser.add_argument('--random_negative', action='store_true', help='ablation "w/o HN"')
    parser.add_argument('--seed', type=int, default=0, help='with --random_negative')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--min_part_area', type=float, default=0.005, help='minimum mask area to count a part as present')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    cfg = load_config(args.config, data_root=args.data_root)
    output = args.output or os.path.join('annotations', 'pchc', '{}_candidates.json'.format(cfg['dataset']))
    device = torch.device(args.device)
    pc = cfg['pchc']

    # ---------------------------------------------------------------- training split
    train = load_train_list(cfg['ann_file'], cfg['captions_per_image'])
    images = sorted({a['img_path'] for a in train})
    img_index = {p: i for i, p in enumerate(images)}
    img_pid = np.zeros(len(images), dtype=np.int64)
    img_caption = {}
    for a in train:
        img_pid[img_index[a['img_path']]] = a['id']
        img_caption.setdefault(a['img_path'], a['caption'])      # T_b: first caption of I_b
    anchors = train[::args.stride][:args.max_anchors]
    print('train images: {}  anchors: {}'.format(len(images), len(anchors)))

    model = build_model(pretrained=args.checkpoint or cfg['pretrained'], image_size=cfg['image_size'], vit=cfg['vit'])
    model = model.to(device).eval()
    transform = build_transforms(cfg)['test']

    # ---------------------------------------------------------------- Eq. (1)-(2)
    loader = DataLoader(ImageList(images, cfg['image_root'], transform), batch_size=args.batch_size,
                        num_workers=4, pin_memory=True)
    img_embeds = []
    with torch.no_grad():
        for img, _ in loader:
            feats = model.visual_encoder(img.to(device))
            img_embeds.append(F.normalize(model.vision_proj(feats[:, 0, :]), dim=-1))
    img_embeds = torch.cat(img_embeds)
    pid_t = torch.as_tensor(img_pid, device=device)

    neg_index = []
    rng = torch.Generator(device=device).manual_seed(args.seed)
    texts = [pre_caption(a['caption'], cfg.get('max_words', 72)) for a in anchors]
    for i in range(0, len(anchors), 1024):
        t_emb, _, _ = encode_texts(model, texts[i:i + 1024], device)
        sims = t_emb @ img_embeds.t()                                      # s(T_a, I_j)
        anchor_pid = torch.as_tensor([a['id'] for a in anchors[i:i + 1024]], device=device)
        if args.random_negative:
            sims = torch.rand(sims.shape, device=device, generator=rng)
        sims[anchor_pid[:, None] == pid_t[None, :]] = float('-inf')        # different identity only
        neg_index.extend(sims.argmax(dim=1).tolist())

    # ---------------------------------------------------------------- Eq. (3)-(5)
    patch = model.visual_encoder.patch_embed.patch_size
    patch = patch[0] if isinstance(patch, (tuple, list)) else patch
    size = cfg['image_size'] if isinstance(cfg['image_size'], (tuple, list)) else (cfg['image_size'],) * 2
    grid = (size[0] // patch, size[1] // patch)

    records, skipped = [], 0
    for start in range(0, len(anchors), args.batch_size):
        batch = list(range(start, min(start + args.batch_size, len(anchors))))
        pairs = []
        for i in batch:
            a = anchors[i]
            b_path = images[neg_index[i]]
            masks_a = load_part_masks(pc['parsing_root'], a['img_path'], pc.get('schp_scheme', 'lip'), grid, args.min_part_area)
            masks_b = load_part_masks(pc['parsing_root'], b_path, pc.get('schp_scheme', 'lip'), grid, args.min_part_area)
            if masks_a is None or masks_b is None:
                skipped += 1
                continue
            pairs.append((a, b_path, masks_a, masks_b))
        if not pairs:
            continue
        imgs = [transform(Image.open(os.path.join(cfg['image_root'], p)).convert('RGB'))
                for a, b_path, _, _ in pairs for p in (a['img_path'], b_path)]
        with torch.no_grad():
            tokens = model.visual_encoder(torch.stack(imgs).to(device))[:, 1:, :]    # patch features
        for j, (a, b_path, masks_a, masks_b) in enumerate(pairs):
            scores = part_similarities(tokens[2 * j], tokens[2 * j + 1], masks_a, masks_b)
            part, score = pchc.select_discrepant_part(scores)
            if part is None:
                skipped += 1
                continue
            records.append({
                'caption': a['caption'],
                'pos_image': a['img_path'],
                'pos_id': int(a['id']),
                'neg_image': b_path,
                'neg_id': int(img_pid[img_index[b_path]]),
                'neg_path_caption': img_caption[b_path],
                'selected_part': part,
                'selected_part_score': score,
                'part_scores': scores,
            })
        if (start // args.batch_size) % 50 == 0:
            print('[{}/{}] records: {} skipped: {}'.format(start, len(anchors), len(records), skipped))

    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print('wrote {} records to {} ({} anchors skipped: no parsing map or no shared part)'.format(
        len(records), output, skipped))


if __name__ == '__main__':
    main()
