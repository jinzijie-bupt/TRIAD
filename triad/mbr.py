"""Best single window of a map under minimum Bayes risk (MBR).

mbr_grid is used on QVHighlights: the map is first rounded to whole seconds. mbr_pick works on the decimal entries
and is used on Charades-STA and ActivityNet Captions.
"""
import json
import numpy as np

TAUS = np.linspace(0.5, 0.95, 10)
CH_ELEMS = 4000000   # row-chunk size (elements of the IoU block) of mbr_pick


# ---- 1-s grid map
def to_grid(C, P, D, st=None):
    """Map on a (D + 1) x (D + 1) grid of whole seconds, rounded half up; intervals stay at least 1 s long."""
    s = np.floor(C[:, 0] + 0.5).astype(int)
    e = np.floor(C[:, 1] + 0.5).astype(int)
    s2 = np.clip(s, 0, D - 1)
    e2 = np.minimum(e, D)
    e2 = np.where(e2 <= s2, s2 + 1, e2)
    if st is not None:
        moved = (s2 != C[:, 0]) | (e2 != C[:, 1])
        st["moved_mass"] = st.get("moved_mass", 0.0) + float(P[moved].sum())
        st["n"] = st.get("n", 0) + 1
    M = np.zeros((D + 1, D + 1))
    np.add.at(M, (s2, e2), P)
    return M / M.sum()


def cells(M):
    """Non-zero cells of a grid map, most probable first."""
    s, e = np.nonzero(M > 0)
    p = M[s, e]
    o = np.argsort(-p, kind="stable")
    return s[o].astype(np.float64), e[o].astype(np.float64), p[o]


def iou_blk(s1, e1, s, e):
    inter = np.minimum(e1[:, None], e[None, :]) - np.maximum(s1[:, None], s[None, :])
    np.clip(inter, 0, None, out=inter)
    uni = np.maximum(e1[:, None], e[None, :]) - np.minimum(s1[:, None], s[None, :])
    return inter / uni


def mbr(s, e, p, utils, ch=384):
    """{utility: index of the window with the highest expected utility over all windows}.

    "pre" = 1[IoU >= .5] + 1[IoU >= .7] + IoU, "u4" adds 1[IoU >= .3], "tau" counts the thresholds 0.5:0.05:0.95.
    """
    N = len(p)
    EU = {u: np.empty(N) for u in utils}
    for a in range(0, N, ch):
        M = iou_blk(s[a:a + ch], e[a:a + ch], s, e)
        if "pre" in utils or "u4" in utils:
            base = (M >= 0.5) @ p + (M >= 0.7) @ p + M @ p
            if "pre" in utils:
                EU["pre"][a:a + ch] = base
            if "u4" in utils:
                EU["u4"][a:a + ch] = base + (M >= 0.3) @ p
        if "tau" in utils:
            c = np.zeros(M.shape)
            for t in TAUS:
                c += (M >= t)
            EU["tau"][a:a + ch] = c @ p
    return {u: int(np.argmax(v)) for u, v in EU.items()}


def mbr_grid(C, p, D, util="pre"):
    """-> ([s, e], number of grid cells with mass). D is the rounded video duration."""
    s, e, w = cells(to_grid(C, p, D))
    b = mbr(s, e, w, [util])[util]
    return [float(s[b]), float(e[b])], len(w)


def mbr_raw(C, p, util="pre"):
    """The same rule on the decimal entries, without the grid."""
    o = np.argsort(-p, kind="stable")
    s = C[o, 0].astype(np.float64)
    e = C[o, 1].astype(np.float64)
    b = mbr(s, e, p[o], [util])[util]
    return [float(s[b]), float(e[b])]


# ---- raw-entry readout (decimal boards)
def iou_mat0(A, B):
    """IoU matrix, 0 where the union is empty."""
    s = np.maximum(A[:, None, 0], B[None, :, 0])
    e = np.minimum(A[:, None, 1], B[None, :, 1])
    inter = np.clip(e - s, 0, None)
    uni = np.maximum(A[:, None, 1], B[None, :, 1]) - np.minimum(A[:, None, 0], B[None, :, 0])
    return np.where(uni > 0, inter / np.where(uni > 0, uni, 1), 0.0)


def mbr_pick(d, ch_elems=None):
    """One map row (dict or json string) -> (record, info).

    info holds the picks: the mode, the window with the best expected IoU, and "mbr_u4", the R@1 readout of the paper
    on these benchmarks. record holds their IoU with the ground truth, or is None if the row cannot be scored.
    """
    CH = int(ch_elems or CH_ELEMS)
    if isinstance(d, str):
        d = json.loads(d)
    info = {"uid": d.get("uid"), "idx": d.get("idx"), "qid": d.get("qid"), "vid": d.get("vid"),
            "duration": d.get("duration"), "gt": d.get("gt"), "status": d.get("status"), "n_entries": 0, "mass": 0.0,
            "mode": None, "mbr_iou": None, "mbr_u4": None, "iou": None}
    if d.get("status") != "ok" or not d.get("entries"):
        return None, info
    E = np.array([[x[0], x[1], x[2]] for x in d["entries"]], dtype=float)
    E = E[E[:, 1] > E[:, 0]]
    if len(E) == 0:
        return None, info
    P = E[:, 2] / E[:, 2].sum()
    C = E[:, :2]
    n = len(C)
    s1 = np.empty(n)
    s4 = np.empty(n)
    B = max(1, CH // n)
    for a in range(0, n, B):
        M = iou_mat0(C[a:a + B], C)
        s1[a:a + B] = M @ P
        u4 = (M >= .3).astype(float) + (M >= .5) + (M >= .7) + M
        s4[a:a + B] = u4 @ P
    picks = {"mode": C[int(np.argmax(P))], "mbr_iou": C[int(np.argmax(s1))], "mbr_u4": C[int(np.argmax(s4))]}
    info.update(n_entries=int(n), mass=float(E[:, 2].sum()))
    for name, c in picks.items():
        info[name] = [float(c[0]), float(c[1])]
    if not d.get("gt"):
        return None, info
    G = np.array(d["gt"], dtype=float)
    rec = {"k": len(G)}
    for name, c in picks.items():
        rec[name] = float(iou_mat0(c[None, :], G).max())
    info.update(iou={k: rec[k] for k in picks})
    return rec, info
