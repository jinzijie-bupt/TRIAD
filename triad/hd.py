"""Highlight scores from an interval map.

The score of a 2-s clip is its coverage: the sum over intervals of p(I) times the fraction of the clip inside I.
Rule "raw" submits the coverage itself (the paper); rule "rank" submits strict ranks, ties broken by clip index.
"""
import numpy as np

RULES = ("raw", "rank")


def clip_entries(entries, dur, ok=True):
    """Map entries -> [[s, min(e, dur), p]] for s < dur; empty if the row is not ok."""
    return [[float(x[0]), min(float(x[1]), dur), float(x[2])] for x in (entries or []) if ok and float(x[0]) < dur]


def coverage_vec(Ent, T):
    """Coverage of the T clips, vectorised over the entries (used by the raw rule)."""
    if len(Ent) == 0:
        return np.zeros(T)
    A = np.array(Ent, float)
    ed = 2.0 * np.arange(T)
    return A[:, 2] @ (np.clip(np.minimum(A[:, 1:2], ed + 2.0) - np.maximum(A[:, 0:1], ed), 0.0, None) / 2.0)


def coverage_overlap(E, dur):
    """Coverage of the clips, one entry at a time (used by the rank rule)."""
    nc = int(dur / 2)
    c = np.zeros(nc)
    for s, e, p in E:
        for i in range(max(0, int(s // 2)), min(nc, int(np.ceil(e / 2)) + 1)):
            ov = min(e, 2 * i + 2) - max(s, 2 * i)
            if ov > 0:
                c[i] += p * ov / 2.0
    return c


def order_scores(order):
    n = len(order)
    sc = np.zeros(n)
    for k, i in enumerate(order):
        sc[i] = (n - k) / n
    return sc


def raw_scores(c):
    """Round to 12 decimals so that clips with equal coverage tie exactly in the official evaluator."""
    return np.round(c, 12)


def saliency_scores(c):
    """Strictly decreasing ranks (n - k) / n, ties broken by clip index."""
    cr = np.round(c, 12)
    order = sorted(range(len(cr)), key=lambda i: (-cr[i], i))
    return order_scores(order)


def clip_scores(Ent, dur, rule="raw"):
    """Entries of one query -> (pred_saliency_scores, coverage)."""
    if rule == "raw":
        c = coverage_vec(Ent, int(dur / 2))
        return [float(x) for x in raw_scores(c)], c
    c = coverage_overlap(Ent, dur)
    return [round(float(v), 10) for v in saliency_scores(c)], c
