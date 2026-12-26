"""Annotation readers and text preprocessing (standard library only).

The three benchmarks differ only in their annotation files, so one reader handles all of
them. An annotation file is a list of

    {"split", "id", "file_path" | "img_path", "captions", optional "detailed_captions",
     optional "attributes"}

which is the format of the public files reid_raw.json (CUHK-PEDES), ICFG-PEDES.json and
data_captions.json (RSTPReid).
"""
import json
import random
import re


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _image_path(item):
    return item.get('file_path') or item.get('img_path')


def _as_list(x):
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


# ---------------------------------------------------------------------- text
def pre_caption(caption, max_words=72):
    """Lower-case, strip punctuation, truncate to max_words."""
    caption = re.sub(r"([.!\"()*#:;~])", ' ', caption.lower())
    caption = re.sub(r"\s{2,}", ' ', caption)
    caption = caption.rstrip('\n').strip(' ')
    words = caption.split(' ')
    if len(words) > max_words:
        caption = ' '.join(words[:max_words])
    return caption


def erase_words(caption, ratio, rng):
    """Delete round(ratio * n) randomly chosen words, keeping the order of the others and at
    least one word (query-erasure robustness, Sec. 4.6 / Table 3)."""
    words = caption.split()
    n_drop = min(int(round(ratio * len(words))), len(words) - 1)
    if n_drop <= 0:
        return ' '.join(words)
    drop = set(rng.sample(range(len(words)), n_drop))
    return ' '.join(w for i, w in enumerate(words) if i not in drop)


# ---------------------------------------------------------------------- splits
def load_train_list(ann_file, captions_per_image, use_detailed_captions=False):
    """One entry per (image, caption) of the training split."""
    train, n_detailed = [], 0
    for item in load_json(ann_file):
        if item.get('split') != 'train':
            continue
        caps = _as_list(item['captions'])[:captions_per_image]
        if use_detailed_captions:
            detailed = _as_list(item.get('detailed_captions'))[:captions_per_image]
            caps += detailed
            n_detailed += len(detailed)
        train += [{'id': item['id'], 'img_path': _image_path(item), 'caption': c} for c in caps]
    if use_detailed_captions and n_detailed == 0:
        raise RuntimeError('legacy.use_detailed_captions is on, but {} has no "detailed_captions"'.format(ann_file))
    return train


def load_test_list(ann_file, captions_per_image=None, split='test'):
    """One entry per image of `split` with its captions and (optional) per-caption attributes."""
    test = []
    for item in load_json(ann_file):
        if item.get('split', 'test') != split:
            continue
        caps = _as_list(item['captions'])[:captions_per_image]
        attrs = _as_list(item.get('attributes'))[:len(caps)]
        test.append({'id': item['id'], 'img_path': _image_path(item), 'captions': caps,
                     'attributes': attrs if len(attrs) == len(caps) else None})
    if not test:
        raise RuntimeError('no "{}" entries in {}'.format(split, ann_file))
    return test


class RetrievalIndex:
    """Queries, gallery and ground truth of a test split.

    text[t]       preprocessed query t          image[i]     path of gallery image i
    txt2pid[t]    identity of query t           img2pid[i]   identity of gallery image i
    txt2img[t]    relevant gallery images       attributes[t] annotated attributes or None

    erase_ratio > 0 deletes words of every query (see erase_words); annotated attributes are
    dropped in that case because they were extracted from the complete query.
    """

    def __init__(self, test_list, max_words=72, erase_ratio=0.0, erase_seed=0):
        self.text, self.image, self.attributes = [], [], []
        self.txt2pid, self.img2pid = [], []
        rng = random.Random(erase_seed)
        gallery = {}
        for img_id, ann in enumerate(test_list):
            self.image.append(ann['img_path'])
            self.img2pid.append(ann['id'])
            gallery.setdefault(ann['id'], []).append(img_id)
            attrs = ann.get('attributes')
            for j, cap in enumerate(ann['captions']):
                cap = pre_caption(cap, max_words)
                if erase_ratio > 0:
                    cap = erase_words(cap, erase_ratio, rng)
                self.text.append(cap)
                self.txt2pid.append(ann['id'])
                self.attributes.append(attrs[j] if attrs and erase_ratio <= 0 else None)
        self.txt2img = {t: gallery[pid] for t, pid in enumerate(self.txt2pid)}


def load_test_index(cfg, split='test', erase_ratio=0.0, erase_seed=0):
    """RetrievalIndex for a dataset config (see configs/)."""
    ann = (cfg.get('test_ann_file') if split == 'test' else None) or cfg['ann_file']
    test_list = load_test_list(ann, captions_per_image=cfg.get('captions_per_image'), split=split)
    return RetrievalIndex(test_list, cfg.get('max_words', 72), erase_ratio, erase_seed)


# ---------------------------------------------------------------------- PCHC records
def selected_part_score(record):
    return record.get('part_scores', {}).get(record.get('selected_part'), float('-inf'))


def load_pchc_records(path, part_sim_th=None, require_edit=True):
    """PCHC records (see pccr/pchc.py) usable for the counterfactual loss: verified
    (Isdistinction == 'yes', Eq. 6) and, when require_edit, edited (fuse_path and new_caption
    present). The 'no_cs' ablation needs no edit, so it keeps every verified record.
    part_sim_th optionally re-applies the tau_p test of Eq. (7)."""
    records = []
    for r in load_json(path):
        if r.get('Isdistinction') != 'yes':
            continue
        if require_edit and not (r.get('fuse_path') and r.get('new_caption')):
            continue
        if part_sim_th is not None and not selected_part_score(r) < part_sim_th:
            continue
        records.append(r)
    return records


def counterfactual_pairs_as_identities(train_list, pchc_path, sort_by_part_score=False, max_records=None,
                                       include_nondistinct=False):
    """Alternative use of the PCHC samples (`legacy.cf_as_new_ids`): every counterfactual pair
    (I_c, T_c) joins the training set as a new identity instead of entering L_CRS."""
    records = load_json(pchc_path)
    if sort_by_part_score:
        records = sorted(records, key=selected_part_score, reverse=True)
    if max_records:
        records = records[:max_records]
    next_pid = max(a['id'] for a in train_list) + 1
    extra = []
    for r in records:
        if r.get('Isdistinction') == 'yes' and r.get('fuse_path'):
            extra.append({'id': next_pid, 'img_path': r['fuse_path'], 'caption': r['new_caption']})
            next_pid += 1
        elif include_nondistinct and r.get('new_caption'):
            extra.append({'id': r['pos_id'], 'img_path': r['pos_image'], 'caption': r['new_caption']})
    return train_list + extra
