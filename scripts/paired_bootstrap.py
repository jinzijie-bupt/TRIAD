"""Paired bootstrap of the difference between two systems over the queries they share.

  python scripts/paired_bootstrap.py A.jsonl B.jsonl [--gt highlight_val_release.jsonl] [--split-windows]
Each file holds either {"qid", "AP"} rows or a QVHighlights submission with pred_saliency_scores (then HD and HIT@1 are
computed, and --gt is required).
"""
import argparse
import json

import numpy as np


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pr_curve(y_true, y_score):
    """sklearn's precision_recall_curve; tied scores form one threshold."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    o = np.argsort(y_score, kind="mergesort")[::-1]
    ys, yt = y_score[o], y_true[o]
    distinct = np.where(np.diff(ys))[0]
    thr = np.r_[distinct, yt.size - 1]
    tps = np.cumsum(yt)[thr]
    fps = 1 + thr - tps
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    return np.r_[precision[::-1], 1.0], np.r_[recall[::-1], 0.0]


def official_ap(y_true, y_score):
    """get_ap of the official QVHighlights evaluator (interpolated AP)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    if len(set(y_true.tolist())) == 1:
        return 0.0 if y_true[0] == 0 else 1.0
    precision, recall = pr_curve(y_true, y_score)
    recall = recall.astype(np.float32)
    for i in range(1, len(precision)):
        precision[i] = max(precision[i - 1], precision[i])
    return float(np.mean(precision[np.where(np.diff(recall))]))


def gt_scores(g):
    """Saliency scores [clips, 3 annotators] over the whole video; 0 outside the annotated clips."""
    T = int(g["duration"] / 2)
    s = np.zeros((T, 3))
    s[np.array(g["relevant_clip_ids"])] = np.array(g["saliency_scores"])
    return s


def hd_ap(pred, g, thr=4):
    """Highlight AP of one query, averaged over the three annotators; positives are scores >= thr."""
    s = gt_scores(g)
    p = np.asarray(pred, dtype=np.float64)
    if len(p) != len(s):
        raise ValueError(f"qid {g['qid']}: {len(p)} predicted scores for {len(s)} clips")
    b = (s >= thr).astype(np.float64)
    return float(np.mean([official_ap(b[:, w], p) for w in range(3)]))


def hit1(pred, g, thr=4):
    """1 if an annotator gives the top-scored clip at least thr."""
    s = gt_scores(g)
    i = int(np.argmax(pred))
    return float(np.max(s[i] >= thr)) if i < len(s) else 0.0


def per_query(path, G, metric):
    rows = read_jsonl(path)
    if rows and "pred_saliency_scores" in rows[0]:
        if G is None:
            raise SystemExit(f"{path}: submission file, --gt is required")
        fn = {"hd": hd_ap, "hit": hit1}[metric]
        return "submission", {str(d["qid"]): fn(d["pred_saliency_scores"], G[str(d["qid"])]) for d in rows}
    return "per_query", {str(d["qid"]): float(d["AP"]) for d in rows}


def boot(a, b, n_boot, seed, scale):
    """Mean difference and its 95% interval from resampled queries."""
    d = a - b
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    return {"n": int(len(d)), "mean_A": scale * float(a.mean()), "mean_B": scale * float(b.mean()),
            "diff": scale * float(d.mean()), "ci95": [scale * float(lo), scale * float(hi)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--gt",
                    help="QVHighlights annotation jsonl (qid, duration, relevant_clip_ids, saliency_scores, "
                         "relevant_windows)")
    ap.add_argument("--metric", default="both", choices=("hd", "hit", "both"), help="submission files only")
    ap.add_argument("--split-windows", action="store_true", help="also report single-window and multi-window queries")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=100.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    G = {str(g["qid"]): g for g in read_jsonl(a.gt)} if a.gt else None
    if a.split_windows and G is None:
        raise SystemExit("--split-windows needs --gt")
    metrics = ["hd", "hit"] if a.metric == "both" else [a.metric]
    res = {"a": a.a, "b": a.b, "n_boot": a.n_boot, "seed": a.seed, "scale": a.scale, "results": {}}
    for m in metrics:
        ka, A = per_query(a.a, G, m)
        kb, B = per_query(a.b, G, m)
        if ka != kb:
            raise SystemExit(f"input types differ: {ka} vs {kb}")
        name = {"hd": "HD", "hit": "HIT@1"}[m] if ka == "submission" else "AP"
        q = sorted(set(A) & set(B), key=lambda x: (len(x), x))
        res.setdefault("counts", {"A": len(A), "B": len(B), "paired": len(q)})
        if G is not None:
            miss = [x for x in q if x not in G]
            if miss:
                raise SystemExit(f"{len(miss)} paired qids not in --gt, e.g. {miss[:3]}")
        subsets = [("all", q)]
        if a.split_windows:
            subsets += [("single_window", [x for x in q if len(G[x]["relevant_windows"]) == 1]),
                        ("multi_window", [x for x in q if len(G[x]["relevant_windows"]) >= 2])]
        for sn, qs in subsets:
            if not qs:
                continue
            r = boot(np.array([A[x] for x in qs]), np.array([B[x] for x in qs]), a.n_boot, a.seed, a.scale)
            res["results"][f"{name}|{sn}"] = r
            print(f"{name:6s} {sn:14s} n {r['n']:5d}  A {r['mean_A']:.2f}  B {r['mean_B']:.2f}  A-B "
                  f"{r['diff']:+.2f}  95% CI [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]", flush=True)
        if ka == "per_query":
            break
    c = res["counts"]
    print(f"queries: A {c['A']}  B {c['B']}  paired {c['paired']}", flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
