"""Read map files and compute interval IoU.

A map file has one json line per query with vid, query, status, duration and entries [[s, e, p, p_exact], ...].
"""
import glob
import json
import os
import numpy as np


def spec_of(x):
    """A directory stands for its preds.shard*.jsonl files; anything else is a file name or a glob."""
    return os.path.join(x, "preds.shard*.jsonl") if os.path.isdir(x) else x


def rows(spec):
    fs = sorted(glob.glob(spec)) if any(c in spec for c in "*?[") else [spec]
    for f in fs:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def load_rows(spec):
    """(vid, query) -> row. An ok row replaces an earlier row of the same query; a failed one does not."""
    rows = {}
    for f in sorted(glob.glob(spec)):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                k = (d["vid"], d["query"].strip())
                if d.get("status") == "ok" or k not in rows:
                    rows[k] = d
    return rows


def load_gt(path):
    G = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return G, {(g["vid"], g["query"].strip()): g for g in G}


def load_map(spec, gt_key):
    """qid -> (windows [n, 2], probabilities summing to 1) for the queries of gt_key that were read successfully."""
    out = {}
    for key, d in load_rows(spec).items():
        g = gt_key.get(key)
        if g is None or d.get("status") != "ok" or not d.get("entries"):
            continue
        Ee = np.array([[x[0], x[1], x[2]] for x in d["entries"]], float)
        Ee = Ee[Ee[:, 1] > Ee[:, 0]]
        if len(Ee) == 0:
            continue
        out[g["qid"]] = (Ee[:, :2].copy(), Ee[:, 2] / Ee[:, 2].sum())
    return out


# ---- geometry
def iou(a, b):
    i = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    u = max(a[1], b[1]) - min(a[0], b[0])
    return i / u if u > 0 else 0.0


iou1 = iou


def iou_mat(A, B):
    s = np.maximum(A[:, None, 0], B[None, :, 0])
    e = np.minimum(A[:, None, 1], B[None, :, 1])
    u = np.maximum(A[:, None, 1], B[None, :, 1]) - np.minimum(A[:, None, 0], B[None, :, 0])
    return np.clip(e - s, 0, None) / np.where(u > 0, u, 1)


def iou_max(w, gts):
    """IoU of a window with its best ground-truth window (the official R@1 rule)."""
    s, e = float(w[0]), float(w[1])
    best = 0.0
    for g in gts:
        inter = max(0.0, min(e, g[1]) - max(s, g[0]))
        uni = max(e, g[1]) - min(s, g[0])
        best = max(best, inter / uni if uni > 0 else 0.0)
    return best


def hit(wins, gts, tau):
    return float(any(iou1(x, g) >= tau for x in wins for g in gts))


def nms2d(entries, thr=0.7, topn=10, score="own"):
    """Greedy NMS on [[s, e, p], ...] -> [[s, e, score], ...].

    score "own" keeps the probability of the kept window; "sum" adds the mass of the windows it suppressed.
    """
    E = sorted(entries, key=lambda x: -x[2])
    kept = []
    for x in E:
        s, e, p = x[0], x[1], x[2]
        hit = None
        for k in kept:
            if iou((s, e), (k[0], k[1])) >= thr:
                hit = k
                break
        if hit is None:
            kept.append([s, e, p, p])
        else:
            hit[3] += p
    out = [[k[0], k[1], k[2] if score == "own" else k[3]] for k in kept]
    out.sort(key=lambda x: -x[2])
    return out[:topn]


def sub_row(g, wins):
    """Row in the official QVHighlights submission format; the score is 1 / rank."""
    return {"qid": g["qid"], "query": g["query"], "vid": g["vid"],
            "pred_relevant_windows": [[float(s), float(e), 1.0 / (r + 1)] for r, (s, e) in enumerate(wins)]}
