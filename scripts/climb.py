"""Released mass, climb and margin of a map on single-window QVHighlights queries (Secs. 3.2 and 4.3).

  python scripts/climb.py highlight_val_release.jsonl "maps/phd/preds.shard*.jsonl" out.tsv
  python scripts/climb.py selftest highlight_val_release.jsonl
"""
import glob
import json
import sys

import numpy as np

EPS = 1e-12
TOL = 1e-9


def load_gt(path):
    """(vid, query) -> saliency curve of the usable single-window queries, and counts.

    Skipped: windows with gaps, windows that cover the whole video, and windows with constant saliency.
    """
    out, st = {}, dict(single=0, noncontig=0, whole=0, const=0, fallback=0, kept=0)
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if len(d["relevant_windows"]) != 1:
            continue
        st["single"] += 1
        dur = float(d["duration"])
        T = int(dur / 2)
        sc = {c: s for c, s in zip(d["relevant_clip_ids"], d["saliency_scores"]) if c < T}
        clips = sorted(sc)
        if not clips or clips != list(range(clips[0], clips[-1] + 1)):
            st["noncontig"] += 1
            continue
        if clips[0] == 0 and clips[-1] == T - 1:
            st["whole"] += 1
            continue
        if any(x == 4 for s in sc.values() for x in s):
            rw = np.array([np.mean([x == 4 for x in sc[c]]) for c in clips], float)
        else:
            rw = np.array([np.mean(sc[c]) / 4.0 for c in clips], float)
            st["fallback"] += 1
        if rw.max() - rw.min() <= EPS:
            st["const"] += 1
            continue
        r = np.zeros(T)
        r[clips[0]:clips[-1] + 1] = rw
        st["kept"] += 1
        out[(d["vid"], d["query"].strip())] = dict(r=r, T=T, dur=dur, w0=clips[0], w1=clips[-1])
    return out, st


def runs(v):
    """Runs of equal values as (first, last, value)."""
    o, i = [], 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and abs(v[j + 1] - v[i]) <= EPS:
            j += 1
        o.append((i, j, v[i]))
        i = j + 1
    return o


def chain(g):
    """Peaks y, dips x and a lowest clip m of h inside the window, with h_min and V+(h)."""
    r, w0, w1 = g["r"], g["w0"], g["w1"]
    rw = r[w0:w1 + 1]
    R = runs(rw)
    n = len(R)
    ys, xs = [], []
    for k, (a, b, v) in enumerate(R):
        left = R[k - 1][2] if k > 0 else 0.0
        right = R[k + 1][2] if k + 1 < n else None
        if v > left + EPS and (right is None or v > right + EPS):
            ys.append(k)
        elif k > 0 and right is not None and v < left - EPS and v < right - EPS:
            xs.append(k)
    rmin = float(rw.min())
    y = [w0 + R[k][0] for k in ys]
    x = [w0 + R[k][0] for k in xs]
    m = w0 + int(np.flatnonzero(np.abs(rw - rmin) <= EPS)[0])
    vplus = float(np.clip(np.diff(np.concatenate([[0.0], r])), 0, None).sum())
    rs = r[y[0]] - r[m] + sum(r[y[t + 1]] - r[x[t]] for t in range(len(x)))
    assert abs(rs - (vplus - rmin)) < 1e-9, (rs, vplus, rmin)
    return y, x, m, rmin, vplus


def cover_lam(E, g):
    """Coverage of every clip, and the mass of the intervals that contain the whole window."""
    T, dur = g["T"], g["dur"]
    c = np.zeros(T)
    lam = 0.0
    lo, hi = 2.0 * g["w0"], 2.0 * (g["w1"] + 1)
    edges = 2.0 * np.arange(T)
    for s, e, p in E:
        s = max(0.0, s)
        e = min(e, dur)
        if e > s:
            c += p * np.clip(np.minimum(e, edges + 2) - np.maximum(s, edges), 0, None) / 2.0
        if s <= lo + 1e-9 and e >= hi - 1e-9:
            lam += p
    return c, lam


def margin(c, r):
    """Smallest (c(i) - c(j)) / (h(i) - h(j)) over clip pairs with h(i) > h(j)."""
    dh = r[:, None] - r[None, :]
    dc = c[:, None] - c[None, :]
    sel = dh > EPS
    return float((dc[sel] / dh[sel]).min())


def score_query(E, g):
    """Theorem 1: margin * (V+ - h_min) <= climb S <= released mass 1 - lam; viol = 1 if a map breaks it."""
    y, x, m, rmin, vplus = chain(g)
    c, lam = cover_lam(E, g)
    S = float(c[y[0]] - c[m] + sum(c[y[t + 1]] - c[x[t]] for t in range(len(x))))
    gam = margin(c, g["r"])
    return dict(lam=lam, S=S, gamma=gam, rmin=rmin, vplus=vplus,
                viol=int(S > 1.0 - lam + TOL or gam * (vplus - rmin) > S + TOL))


def read_map(pat, gt):
    fs = sorted(glob.glob(pat))
    assert fs, pat
    out = {}
    for f in fs:
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            if d.get("status") != "ok" or not d.get("entries"):
                continue
            k = (d["vid"], d["query"].strip())
            if k not in gt or k in out:
                continue
            E = [(float(a[0]), float(a[1]), float(a[2])) for a in d["entries"] if float(a[1]) > float(a[0])]
            z = sum(e[2] for e in E)
            if z > 0:
                out[k] = [(s, e, p / z) for s, e, p in E]
    return out


def level_stack(g, beta=0.0):
    """Level stack of h as (s, e, p) in seconds, mixed with weight beta on the whole window."""
    r = g["r"]
    vp = float(np.clip(np.diff(np.concatenate([[0.0], r])), 0, None).sum())
    prev = 0.0
    E = []
    for t in sorted(set(float(v) for v in r if v > EPS)):
        on = r >= t - EPS
        i = 0
        while i < len(r):
            if on[i]:
                j = i
                while j + 1 < len(r) and on[j + 1]:
                    j += 1
                E.append((2.0 * i, 2.0 * (j + 1), (1 - beta) * (t - prev) / vp))
                i = j + 1
            else:
                i += 1
        prev = t
    E.append((2.0 * g["w0"], 2.0 * (g["w1"] + 1), beta))
    return E


def selftest(path):
    """The level stack and its mixture with the whole window must reach S = 1 - lam."""
    gt, st = load_gt(path)
    print("gt", st)
    ok = True
    for beta in (0.0, 0.5):
        worst = 0.0
        viol = 0
        for g in gt.values():
            s = score_query(level_stack(g, beta), g)
            viol += s["viol"]
            worst = max(worst, abs(s["S"] - (1 - s["lam"])))
        ok = ok and worst < 1e-6 and viol == 0
        print(f"beta {beta}: max |S - (1 - lam)| {worst:.2e}, violations {viol}, queries {len(gt)}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[1] == "selftest":
        sys.exit(0 if selftest(sys.argv[2]) else 1)
    gt, st = load_gt(sys.argv[1])
    print("gt selection", json.dumps(st))
    rows = {k: score_query(E, gt[k]) for k, E in read_map(sys.argv[2], gt).items()}
    with open(sys.argv[3], "w", encoding="utf-8") as f:
        f.write("vid\tquery\tlam\tS\tgamma\n")
        for k, s in rows.items():
            values = ["%.6g" % s[c] for c in ("lam", "S", "gamma")]
            f.write("\t".join([k[0], k[1].replace("\t", " ")] + values) + "\n")
    lam = np.array([s["lam"] for s in rows.values()])
    S = np.array([s["S"] for s in rows.values()])
    gam = np.array([s["gamma"] for s in rows.values()])
    print(f"queries {len(rows)}  median released mass {np.median(1 - lam):.4f}  median climb {np.median(S):.4f}  "
          f"margin > 0 on {np.mean(gam > EPS):.3f}  bound violations {sum(s['viol'] for s in rows.values())}")


if __name__ == "__main__":
    main()
