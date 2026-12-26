"""Confidence-based Re-Ranking Mechanism (CRRM), Sec. 3.2 and Algorithm 1.

Pure numpy, so the fusion can be re-run on a CPU from cached score matrices, for example for
the ablation and sensitivity studies. Notation follows the paper:

    S0        preliminary scores S^(0) of every query, shape (N_q, N_g)       Eq. (11)
    c         confidence margin, top-1 minus top-2 score of a query           Eq. (12)
    S^(k)     scores of the k-th image-guided enhanced query over the gallery Eq. (15)
    v_k       semantic confidence of the k-th candidate                       Eq. (17)
    u_k, r_k  weighted score and rank-decay factor                            Eq. (18), (19)
    w_k       view weight                                                     Eq. (20)
    S_re      multi-view re-ranked score                                      Eq. (21)
    S~        final score of a low-confidence query                           Eq. (22)
"""
import hashlib
from dataclasses import dataclass, fields

import numpy as np


@dataclass
class CRRMParams:
    top_k: int = 4        # K, number of candidates / enhanced query views
    mu_s: float = 0.4     # weight of the normalised preliminary score, Eq. (18)
    mu_v: float = 0.6     # weight of the normalised semantic confidence, Eq. (18)
    delta: float = 0.6    # rank-decay coefficient, Eq. (19)
    eta: float = 0.4      # softmax temperature, Eq. (20)
    lam: float = 0.9      # fusion weight lambda between S^(0) and S_re, Eq. (22)
    tau_c: float = 0.2    # confidence gating threshold, Sec. 3.2.1
    # ablations of Table 2(c)
    scs: bool = True      # False: uniform view weights instead of Eq. (18)-(20) ("w/o SCS")
    gating: bool = True   # False: refine every query regardless of its margin ("w/o CG")

    @classmethod
    def from_dict(cls, cfg):
        cfg = cfg or {}
        unknown = set(cfg) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError('unknown CRRM parameters: {}'.format(sorted(unknown)))
        return cls(**cfg)


def confidence_margin(S0):
    """Eq. (12): c = S^(0)_1 - S^(0)_2 for every query (row)."""
    S0 = np.asarray(S0)
    top2 = np.partition(S0, -2, axis=-1)[..., -2:]
    return top2.max(axis=-1) - top2.min(axis=-1)


def top_k_indices(scores, k):
    """Eq. (13): indices of the top-k gallery images of one query, best first."""
    scores = np.asarray(scores)
    k = min(k, scores.shape[-1])
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind='stable')]


def zscore(x, axis=-1, eps=1e-6):
    """Normalisation applied to s^(0)_k and v_k over the K candidates before Eq. (18)."""
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + eps)


def semantic_confidence(attr_scores):
    """Eq. (17): v_k = mean_l v_{k,l}.

    attr_scores: list (length K) of per-attribute scores in [0, 1]; entries may be None
    when the MLLM answer could not be parsed. A candidate without any usable score gets
    the mean of the other candidates, so it is neither promoted nor demoted by Eq. (18).
    """
    v = []
    for scores in attr_scores:
        vals = [float(s) for s in (scores or []) if s is not None]
        v.append(np.mean(vals) if vals else np.nan)
    v = np.asarray(v, dtype=np.float64)
    if np.all(np.isnan(v)):
        return np.zeros_like(v)
    return np.where(np.isnan(v), np.nanmean(v), v)


def view_weights(s0_topk, v, params):
    """Eq. (18)-(20) for one query.

    s0_topk: preliminary scores s^(0)_k of the K candidates, best first, shape (K,)
    v:       semantic confidences v_k, shape (K,)
    """
    s0_topk = np.asarray(s0_topk, dtype=np.float64)
    K = s0_topk.shape[0]
    if not params.scs:
        return np.full(K, 1.0 / K)
    u = params.mu_s * zscore(s0_topk) + params.mu_v * zscore(v)      # Eq. (18)
    r = params.delta ** np.arange(K, dtype=np.float64)                 # Eq. (19), r_1 = 1
    logits = u / params.eta
    w = np.exp(logits - logits.max()) * r                              # Eq. (20), shifted for stability
    return w / w.sum()


def fuse_query(S0_row, view_scores, w, lam):
    """Eq. (21)-(22) for one query.

    S0_row:      (N_g,) preliminary scores
    view_scores: (K, N_g) scores S^(k) of the K enhanced queries
    w:           (K,) view weights
    """
    S_re = np.tensordot(np.asarray(w), np.asarray(view_scores, dtype=np.float64), axes=1)    # Eq. (21)
    return lam * np.asarray(S0_row, dtype=np.float64) + (1.0 - lam) * S_re                   # Eq. (22)


def rerank_rows(S0, views, params, margin=None):
    """Algorithm 1 for the low-confidence queries only.

    S0:     (N_q, N_g) preliminary score matrix.
    views:  dict query_index -> {'view_scores': (K', N_g), 'topk_scores': (K',),
            'semantic_conf': (K',)} for queries that went through the MLLM branch.
            Only the first min(K', params.top_k) views are used.
    margin: optional precomputed confidence margins (Eq. 12).
    Returns ({query_index: S_final row}, info).

    Queries with c >= tau_c keep S^(0) (Alg. 1 lines 3-4) and are not returned. A
    low-confidence query without views also keeps S^(0) and is counted in info['missing'].
    """
    if params.gating:
        margin = confidence_margin(S0) if margin is None else margin
        selected = np.flatnonzero(margin < params.tau_c)
    else:
        selected = np.arange(len(S0))
    rows, missing, views_used = {}, 0, 0
    for q in selected:
        view = views.get(int(q))
        K = 0 if view is None else min(params.top_k, len(view['topk_scores']))
        if K < 1:
            missing += 1
            continue
        w = view_weights(view['topk_scores'][:K], view['semantic_conf'][:K], params)
        rows[int(q)] = fuse_query(S0[q], view['view_scores'][:K], w, params.lam)
        views_used = max(views_used, K)
    info = {'num_queries': len(S0), 'low_confidence': len(selected), 'reranked': len(rows),
            'missing': missing, 'views_per_query': views_used}
    return rows, info


def crrm_rerank(S0, views, params, margin=None):
    """Algorithm 1 over a whole query set; returns (S_final, info)."""
    rows, info = rerank_rows(S0, views, params, margin)
    S_final = np.asarray(S0).astype(np.float32, copy=True)
    for q, row in rows.items():
        S_final[q] = row
    return S_final, info


def views_digest(mllm_entries):
    """Identifies the enhanced queries that cached view scores were computed from."""
    h = hashlib.sha1()
    for e in mllm_entries:
        h.update('\n'.join([str(e['q'])] + list(e['refined_queries'])).encode('utf-8') + b'\0')
    return h.hexdigest()
