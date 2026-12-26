"""R@K / mAP for text-to-image person retrieval (numpy only)."""
import numpy as np


def per_query_metrics(scores, query_ids, img2pid, txt2pid, chunk=512):
    """Rank (0-based) of the first relevant image and average precision of the given queries.

    scores: (len(query_ids), N_g) score rows of these queries; every gallery image that shares
    the identity of the query is relevant.
    """
    scores = np.asarray(scores)
    query_ids = np.asarray(query_ids)
    img2pid, txt2pid = np.asarray(img2pid), np.asarray(txt2pid)
    ranks = np.full(len(query_ids), np.inf)
    AP = np.zeros(len(query_ids))
    position = np.arange(1, scores.shape[1] + 1, dtype=np.float32)
    for s in range(0, len(query_ids), chunk):
        order = np.argsort(-scores[s:s + chunk], axis=1)
        matches = img2pid[order] == txt2pid[query_ids[s:s + chunk]][:, None]
        num_rel = matches.sum(1)
        found = num_rel > 0
        ranks[s:s + chunk][found] = matches.argmax(1)[found]
        precision = matches.cumsum(1, dtype=np.float32) / position
        AP[s:s + chunk] = (precision * matches).sum(1) / np.maximum(num_rel, 1)
    return ranks, AP


def summarize(ranks, AP):
    r1, r5, r10 = (100.0 * float(np.mean(ranks < k)) for k in (1, 5, 10))
    r_mean = (r1 + r5 + r10) / 3
    mAP = 100.0 * float(np.mean(AP))
    return {'img_r1': r1, 'img_r5': r5, 'img_r10': r10, 'img_r_mean': r_mean, 'mAP': mAP, 'r_mean': r_mean + mAP}


def evaluate_scores(scores, index):
    """R@1/5/10 and mAP of a full score matrix; index is a pccr.annotations.RetrievalIndex."""
    return summarize(*per_query_metrics(scores, np.arange(len(scores)), index.img2pid, index.txt2pid))


def format_result(r):
    return 'R@1 {img_r1:.2f}  R@5 {img_r5:.2f}  R@10 {img_r10:.2f}  mAP {mAP:.2f}'.format(**r)
