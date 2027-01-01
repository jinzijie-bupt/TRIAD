"""Ranked list of at most ten windows for moment-retrieval mAP.

The first window is the R@1 window of the recall map. The others are picked greedily from the set map: each step adds
the window with the largest expected number of new hits over the IoU thresholds 0.5:0.05:0.95. Scores are 1 / rank.
"""
import numpy as np

from .maps import iou_mat
from .mbr import TAUS

K_SUP = 300
SLOT1_RULES = ("r1", "tau")
# row-chunk size of the tau-rule slot-1 count matrix (memory bound only; the scores are computed row by row)
CH_ELEMS = 4000000


def cnt_mat(A, B):
    """(number of IoU thresholds passed, IoU) for every pair of windows."""
    M = iou_mat(A, B)
    c = np.zeros(M.shape, np.float64)
    for t in TAUS:
        c += (M >= t)
    return c, M


def greedy_from(x, CS, pS, beta=1.0):
    """Start the list with window x and add up to nine windows from the top K_SUP entries of the set map (CS, pS).

    The gain of I is sum_J p_J max(cnt(I, J) - h_J, 0), where h_J is the number of hits already credited to J.
    """
    sidx = np.argsort(-pS, kind="stable")[:K_SUP]
    Cs = CS[sidx]
    ws = pS[sidx]
    cntS, Ms = cnt_mat(Cs, Cs)
    del Ms
    x = np.asarray(x, dtype=np.float64)
    cx, mx = cnt_mat(x[None, :], Cs)
    hx = cx[0]
    w = ws ** beta
    same = (Cs[:, 0] == x[0]) & (Cs[:, 1] == x[1])
    used = same.copy()
    h = hx.copy()
    lst = [[float(x[0]), float(x[1])]]
    for k in range(9):
        gsc = np.maximum(cntS - h[None, :], 0.0) @ w
        gsc[used] = -1.0
        i = int(np.argmax(gsc))
        if used[i]:   # every candidate is listed already
            break
        # entries with the same numbers (e.g. "12 to 18" and "12.0 to 18") are one window: list it once
        used |= (Cs[:, 0] == Cs[i, 0]) & (Cs[:, 1] == Cs[i, 1])
        h = np.maximum(h, cntS[i])
        lst.append([float(Cs[i, 0]), float(Cs[i, 1])])
    return lst


def slot1_scores(C1, W, ch_elems=None):
    """cnt(C1, C1) @ W in row chunks; the full N x N matrix of a large map does not fit in memory."""
    n = len(C1)
    B = max(1, int(ch_elems or CH_ELEMS) // max(1, n))
    out = np.empty((n, W.shape[1]))
    for a in range(0, n, B):
        c, _ = cnt_mat(C1[a:a + B], C1)
        out[a:a + B] = c @ W
    return out


def tau_slot1(C1, p1, beta=1.0, ch_elems=None):
    """First window under slot1 = "tau": the entry of C1 with the largest sum_J p_J ** beta cnt(I, J)."""
    j = int(np.argmax(slot1_scores(C1, (p1 ** beta)[:, None], ch_elems)[:, 0]))
    return [float(C1[j, 0]), float(C1[j, 1])]


def joint_lists(ms, qids, slot1, beta=1.0, m1=None, slot1_rule="r1", ch_elems=None):
    """-> {qid: [[s, e], ...]} with at most ten windows per query.

    ms: qid -> (C, P) of the set map. slot1: qid -> first window. With slot1_rule "tau" the first window is computed
    from the recall map m1 instead.
    """
    if slot1_rule not in SLOT1_RULES:
        raise ValueError(f"slot1_rule {slot1_rule!r} not in {SLOT1_RULES}")
    out = {}
    for q in qids:
        x = slot1[q] if slot1_rule == "r1" else tau_slot1(*m1[q], beta=beta, ch_elems=ch_elems)
        CS, pS = ms[q]
        out[q] = greedy_from(x, CS, pS, beta)
    return out
