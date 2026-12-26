"""Helpers for the Part-Awareness-Based Counterfactual Hard Sample Constraint (PCHC), Sec. 3.1.

Only numpy / the standard library are needed here; the tools in tools/pchc_*.py combine
these helpers with the retriever, the SCHP parser, the MLLM and the image editor.

A PCHC record (one per anchor pair, stored in annotations/pchc/<dataset>.json):

    caption                T_a, anchor description
    pos_image, pos_id      I_a and its identity
    neg_image, neg_id      I_b, the text-driven hard negative of T_a        Eq. (2)
    neg_path_caption       T_b, a description of I_b
    part_scores            sim(p^a_m, p^b_m) per body part (-1 = part missing)   Eq. (4)
    selected_part          p = p_{m*}, the least similar part                 Eq. (5)
    Isdistinction          'yes' when D(T_a, T_b, p) = 1                   Eq. (6)
    caption_attribute      alpha_a, the part phrase of T_a (source, suppressed)
    neg_caption_attribute  alpha_b, the part phrase of T_b (target, introduced)
    new_caption            T_c, T_a with alpha_a replaced by alpha_b
    fuse_path              I_c, the edited counterfactual image (relative to image_root)
"""
import re

import numpy as np

# M = 4 semantic regions (Sec. 3.1.1 / 4.2).
PARTS = ('head', 'upper_body', 'lower_body', 'footwear')

# Human-readable names used inside the MLLM / editing prompts.
PART_NAMES = {
    'head': 'head (hair, hat, face, glasses)',
    'upper_body': 'upper body (top, coat, jacket, sleeves)',
    'lower_body': 'lower body (pants, shorts, skirt)',
    'footwear': 'footwear (shoes, boots, socks)',
}

# SCHP label ids grouped into the four regions.
# LIP: 0 bg, 1 hat, 2 hair, 3 glove, 4 sunglasses, 5 upper-clothes, 6 dress, 7 coat, 8 socks,
#      9 pants, 10 jumpsuits, 11 scarf, 12 skirt, 13 face, 14 l-arm, 15 r-arm, 16 l-leg,
#      17 r-leg, 18 l-shoe, 19 r-shoe
# ATR: 0 bg, 1 hat, 2 hair, 3 sunglasses, 4 upper-clothes, 5 skirt, 6 pants, 7 dress, 8 belt,
#      9 l-shoe, 10 r-shoe, 11 face, 12 l-leg, 13 r-leg, 14 l-arm, 15 r-arm, 16 bag, 17 scarf
SCHP_PART_LABELS = {
    'lip': {
        'head': (1, 2, 4, 13),
        'upper_body': (3, 5, 6, 7, 10, 11, 14, 15),
        'lower_body': (9, 12, 16, 17),
        'footwear': (8, 18, 19),
    },
    'atr': {
        'head': (1, 2, 3, 11),
        'upper_body': (4, 7, 14, 15, 17),
        'lower_body': (5, 6, 8, 12, 13),
        'footwear': (9, 10),
    },
}

# Older records use these names for the same regions.
PART_ALIASES = {'upper': 'upper_body', 'lower': 'lower_body', 'feet': 'footwear', 'shoes': 'footwear'}

MISSING_PART_SCORE = -1.0

# Counterfactual ranking loss L_CRS, Eq. (8)-(9): ordered constraints
# s(T_t, I_pos) > s(T_t, I_neg), written as (t, pos, neg) with a = anchor, b = mined hard
# negative, c = counterfactual.
CRS_CONSTRAINTS = {
    # paper: each description matches the image whose edited part it describes
    'pair': (('a', 'a', 'c'), ('c', 'c', 'a')),
    # ranking chains s(T_c,I_c) > s(T_c,I_a) > s(T_c,I_b) and s(T_a,I_a) > s(T_a,I_c) > s(T_a,I_b)
    'chain': (('a', 'a', 'c'), ('c', 'c', 'a'), ('c', 'a', 'b'), ('a', 'c', 'b')),
    # ablation "w/o CS": no I_c / T_c, the constraint is applied to the mined pair itself
    'no_cs': (('a', 'a', 'b'),),
}


def _crs_fields(constraints):
    images = sorted({i for _, pos, neg in constraints for i in (pos, neg)})
    texts = sorted({t for t, _, _ in constraints})
    return tuple('img_' + i for i in images) + tuple('text_' + t for t in texts)


# Sample fields each variant needs, e.g. 'pair' -> ('img_a', 'img_c', 'text_a', 'text_c').
CRS_MODES = {mode: _crs_fields(c) for mode, c in CRS_CONSTRAINTS.items()}


def crs_loss(mode, sim, margin, relu):
    """Eq. (9): sum over the constraints of [gamma + s(T_t, I_neg) - s(T_t, I_pos)]_+ (per sample).

    sim(t, i) returns the scores s(T_t, I_i) of a batch; relu is the hinge of the array
    library in use (F.relu in models/pccr.py).
    """
    return sum(relu(margin + sim(t, neg) - sim(t, pos)) for t, pos, neg in CRS_CONSTRAINTS[mode])


def canonical_part(name):
    return PART_ALIASES.get(name, name)


def part_masks(label_map, scheme='lip'):
    """Split an SCHP label map (H, W) into the M binary part masks of Eq. (3)."""
    label_map = np.asarray(label_map)
    groups = SCHP_PART_LABELS[scheme]
    return {part: np.isin(label_map, groups[part]) for part in PARTS}


def select_discrepant_part(part_scores):
    """Eq. (5): m* = argmin_m sim(p^a_m, p^b_m) over the parts present in both images.

    Returns (part, score), or (None, None) when no part is present in both images.
    """
    valid = {p: s for p, s in part_scores.items() if s is not None and s > MISSING_PART_SCORE}
    if not valid:
        return None, None
    part = min(valid, key=valid.get)
    return part, valid[part]


def is_not_specified(attr):
    if attr is None:
        return True
    a = str(attr).strip().strip('.').lower()
    return a in ('', 'ns', 'n/a', 'na', 'none', 'not specified', 'not mentioned', 'unknown')


def semantic_discrepancy(different, attr_a, attr_b):
    """Eq. (6): D(T_a, T_b, p) = 1[y_ab = yes AND alpha_a != NS AND alpha_b != NS]."""
    y = str(different).strip().lower() in ('yes', 'true', '1')
    return int(y and not is_not_specified(attr_a) and not is_not_specified(attr_b))


def should_construct(delta, part_sim, tau_p):
    """Eq. (7): construct (I_c, T_c) iff D = 1 and sim(p^a_{m*}, p^b_{m*}) < tau_p."""
    return bool(delta) and part_sim is not None and part_sim < tau_p


def counterfactual_caption(caption, attr_a, attr_b):
    """T_c: replace the part-level phrase alpha_a of T_a with alpha_b.

    Matching is case-insensitive and tolerant to extra whitespace. Returns None when
    alpha_a does not occur in T_a, so the caller can drop the sample instead of training
    on a T_c that still contains the source attribute.
    """
    if is_not_specified(attr_a) or is_not_specified(attr_b):
        return None
    words = [re.escape(w) for w in str(attr_a).strip().split()]
    if not words:
        return None
    pattern = re.compile(r'\s+'.join(words), flags=re.IGNORECASE)
    if not pattern.search(caption):
        return None
    return pattern.sub(lambda _: str(attr_b).strip(), caption, count=1)


def same_records(records, previous, keys=('caption', 'pos_image', 'neg_image')):
    """True if two record lists describe the same samples (checked before resuming)."""
    return len(records) == len(previous) and all(
        a.get(k) == b.get(k) for a, b in zip(records, previous) for k in keys)
