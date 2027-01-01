"""Training targets built from QVHighlights annotations (Fig. 6 and Table 3).

A target is a list of weighted intervals (s, e, w) in seconds whose weights sum to 1. Each interval becomes one
training row with the answer "<answer>s to e</answer>", and w multiplies its loss.
"""
import re

CLIP_S = 2


def seqsum(xs):
    """Left-to-right float sum. Python 3.12 changed sum(), which would alter the last bit of the weights."""
    tot = 0.0
    for x in xs:
        tot += x
    return tot


def runs(mask):
    """Maximal runs of True as inclusive index pairs."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def qvh_saliency(ann, rule="vg"):
    """Saliency of every 2-s clip -> (h, rule used).

    "vg": fraction of the three annotators who give the top score 4; if no clip has a 4, the mean score / 4.
    "mean": the mean score / 4.
    """
    T = int(ann["duration"] / CLIP_S)
    rv, rm = [0.0] * T, [0.0] * T
    for cid, sc in zip(ann["relevant_clip_ids"], ann["saliency_scores"]):
        if cid < T:
            rv[cid] = sum(1 for x in sc if x >= 4) / 3.0
            rm[cid] = (sum(sc) / 3.0) / 4.0
    if rule == "mean":
        return rm, "mean"
    if rule != "vg":
        raise ValueError(f"rule {rule!r}")
    if max(rv) > 0:
        return rv, "vg"
    return rm, "vg_fallback_mean"


def positive_variation(h):
    """V+(h), the total rise of h starting from 0."""
    prev, tot = 0.0, 0.0
    for v in h:
        if v > prev:
            tot += v - prev
        prev = v
    return tot


def level_stack(h, normalize=True):
    """Cut h at each of its levels -> ({(first clip, last clip): weight}, V+(h)).

    Every maximal run of {h >= level} is an interval that carries the step up from the previous level. The weights sum
    to V+(h), or to 1 if normalize is set, and the coverage of the intervals is proportional to h.
    """
    lv = sorted(set(v for v in h if v > 0))
    prev, items = 0.0, {}
    for lam in lv:
        for a, b in runs([v >= lam for v in h]):
            items[(a, b)] = items.get((a, b), 0.0) + (lam - prev)
        prev = lam
    Z = seqsum(items.values())
    if not normalize:
        return dict(items), Z
    return {k: w / Z for k, w in items.items()}, Z


def level_stack_target(ann, rule="vg"):
    """Level stack of a query in seconds, sorted by start; the highlight target of TRIAD."""
    h, _ = qvh_saliency(ann, rule)
    q, _ = level_stack(h)
    dur = float(ann["duration"])
    return [(float(CLIP_S * a), float(min(CLIP_S * b + CLIP_S, int(dur))), w) for (a, b), w in sorted(q.items())]


EPS_EVENT = 1e-12


def decompose(h, fifo):
    """Decompose h into intervals by pairing each fall with open starts -> {(first clip, last clip): weight}.

    fifo=False closes the newest start first and gives the level stack; fifo=True closes the oldest first. Both have
    total weight V+(h) and coverage h.
    """
    hh = [0.0] + [float(v) for v in h] + [0.0]
    items, open_ = {}, []                      # open_: [start clip, remaining weight]
    for j in range(1, len(h) + 2):             # hh[j] is clip j - 1
        d = hh[j] - hh[j - 1]
        if d > EPS_EVENT:
            open_.append([j - 1, d])
        elif d < -EPS_EVENT:
            need = -d
            while need > EPS_EVENT:
                k = 0 if fifo else len(open_) - 1
                s, w = open_[k]
                t = min(w, need)
                items[(s, j - 2)] = items.get((s, j - 2), 0.0) + t
                need -= t
                open_[k][1] -= t
                if open_[k][1] <= EPS_EVENT:
                    open_.pop(k)
    return items


def total_variation(a, b):
    """Total variation distance between two decompositions after normalisation."""
    za, zb = seqsum(a.values()), seqsum(b.values())
    return 0.5 * seqsum(abs(a.get(k, 0) / za - b.get(k, 0) / zb) for k in set(a) | set(b))


def fifo_target(ann, rule="vg", same_tol=1e-9):
    """The other minimal decomposition (oldest start first). Equal to the level stack for many queries."""
    h, _ = qvh_saliency(ann, rule)
    A, B = decompose(h, False), decompose(h, True)
    if total_variation(A, B) <= same_tol:
        return level_stack_target(ann, rule)
    Z = seqsum(B.values())
    dur = float(ann["duration"])
    return [(float(CLIP_S * a), float(min(CLIP_S * b + CLIP_S, int(dur))), w / Z) for (a, b), w in sorted(B.items())]


def clip_target(ann, rule="vg"):
    """One interval per salient clip, weighted by h(i) / sum h."""
    h, _ = qvh_saliency(ann, rule)
    dur = float(ann["duration"])
    T = int(dur / CLIP_S)
    S = seqsum(h)
    return [(float(CLIP_S * i), float(min(CLIP_S * i + CLIP_S, dur)), h[i] / S) for i in range(T) if h[i] > 0]


def flat_target(ann):
    """One interval per annotated window, weight 1 / k."""
    win = [[float(s), float(e)] for s, e in ann["relevant_windows"]]
    k = len(win)
    return [(s, e, 1.0 / k) for s, e in win]


def set_target(ann, min_windows=2):
    """Target of the set instruction: the annotated windows at weight 1 / k, only for queries with several."""
    if len(ann["relevant_windows"]) < min_windows:
        return []
    return flat_target(ann)


def resample_scores(clips, donor):
    """Scores of a donor query mapped onto the given clips by nearest position."""
    cd = sorted(zip(donor["relevant_clip_ids"], donor["saliency_scores"]))
    Ld, Lq = len(cd), len(clips)
    return [cd[min(Ld - 1, int((k + 0.5) * Ld / Lq))][1] for k in range(Lq)]


def shuf_target(ann, donor, rule="vg"):
    """Level stack on the query's own clips with the saliency of a donor query."""
    cq = sorted(ann["relevant_clip_ids"])
    return level_stack_target({"duration": ann["duration"], "relevant_clip_ids": cq,
                               "saliency_scores": resample_scores(cq, donor)}, rule)


def stratified_derangement(k, seed=0):
    """Random permutation without fixed points that keeps every item in its stratum.

    k[i] is the stratum of item i. A stratum with one item joins the nearest one.
    """
    import numpy as np
    strata = {}
    for i, v in enumerate(k):
        strata.setdefault(v, []).append(i)
    strata = dict(sorted(strata.items()))
    for v in [v for v, mem in strata.items() if len(mem) == 1]:
        if v not in strata or len(strata[v]) != 1:
            continue
        t = min((v2 for v2 in strata if v2 != v), key=lambda v2: (abs(v2 - v), v2))
        strata[t] = sorted(strata[t] + strata.pop(v))
    rng, perm = np.random.default_rng(seed), [None] * len(k)
    for mem in strata.values():
        m = len(mem)
        while True:
            p = rng.permutation(m)
            if not (p == np.arange(m)).any():
                break
        for a in range(m):
            perm[mem[a]] = mem[int(p[a])]
    return perm


def shuf_donors(anns, seed=0):
    """{qid: donor qid}, drawn within groups of queries that have equally many level-stack intervals."""
    qs = sorted(anns, key=lambda a: int(a["qid"]))
    perm = stratified_derangement([len(level_stack(qvh_saliency(a)[0])[0]) for a in qs], seed)
    return {qs[i]["qid"]: qs[perm[i]]["qid"] for i in range(len(qs))}


def shuf_targets(anns, seed=0):
    """shuf_target of every query. If a donor gives an empty target, the donor's own donor is used."""
    by = {a["qid"]: a for a in anns}
    don = shuf_donors(anns, seed)
    out = {}
    for q, a in by.items():
        d, tg = don[q], []
        while not tg and d != q:
            tg, d = shuf_target(a, by[d]), don[d]
        out[q] = tg
    return out


TIMECHAT_HD_PROMPT = (
    "You are given a video from the QVHighlights dataset. Please find the highlight contents in the video described "
    "by a sentence query, determining the highlight timestamps and its saliency score on a scale from 1 to 5. The "
    "output format should be like: 'The highlight timestamps are in the 82, 84, 86, 88, 90, 92, 94, 96, 98, 100 "
    "seconds. Their saliency scores are 1.3, 1.7, 1.7, 1.7, 1.7, 1.3, 1.7, 2.3, 2.3, 2.3'. Now I will give you the "
    "sentence query: <query_placeholder>. Please return the query-based highlight timestamps and salient scores.")


def clean_query(q):
    """Collapse whitespace and drop periods at both ends."""
    return re.sub(r"\s+", " ", str(q)).strip().strip(".").strip()


def text_score_prompt(query):
    """TimeChat's highlight instruction for a query."""
    return TIMECHAT_HD_PROMPT.replace("<query_placeholder>", "'" + clean_query(query) + "'").rstrip()


def text_score_target(ann):
    """Highlight target written as text: clip centres and mean scores in TimeChat's format."""
    T = int(float(ann["duration"]) / CLIP_S)
    it = sorted((int(c), sum(s) / len(s)) for c, s in zip(ann["relevant_clip_ids"], ann["saliency_scores"])
                if int(c) < T)
    times = ", ".join(str(CLIP_S * c + 1) for c, _ in it)
    scores = ", ".join(f"{v:.1f}" for _, v in it)
    return f"The highlight timestamps are in the {times} seconds. Their saliency scores are {scores}."


def timechat_parse(text):
    """(timestamps, scores) as read by parse_highlights in TimeChat's utils/format_vhd.py."""
    text = text.replace("th", " ")
    times, scores = [], []
    if text.count("second") == 0 or text.count("score") == 0:
        return times, scores
    if text.count("second") < 3 and text.count("score") < 3:      # timestamps and scores listed separately
        for para in [p for p in text.split("\n") if "second" in p or "score" in p]:
            m = re.search(r"There are (\d+) highlight moments", para)
            n = int(m.group(1)) if m else 100
            if m:
                para = para.replace(f"There are {n} highlight moments", "")
            parts = para.split("score")
            tn = re.findall(r"[-+]?\d*\.\d+|\d+", parts[0])
            sn = re.findall(r"\b\d\.\d\b", parts[1] if len(parts) > 1 else para)
            if n:
                times += [float(x) for x in tn[:min(n, len(tn))]]
                scores += [float(x) for x in sn[:min(n, len(sn))]]
    else:                                                          # one highlight per line
        for line in re.split(r"\n+", text):
            if "second" not in line and "score" not in line and ":" not in line:
                continue
            sc = re.findall(r"\b\d\.\d\b", line)
            if sc:
                scores.append(float(sc[-1]))
            # TimeChat keeps the last plain number above 10; its h:mm:ss branch never fires
            ts = [g[-1] for g in re.findall(r"\b((\d{1,2}:\d{2}:\d{2}))\b|\b(\d+\.\d+\b|\b\d+)\b", line)
                  if g[-1] != "" and float(g[-1]) > 10.0]
            if ts:
                times.append(float(ts[-1]))
    if len(times) > 1:
        scores = (scores + [0.0] * (len(times) - len(scores)))[:len(times)]
    return times, scores


def parse_text_scores(text, duration):
    """Generated text -> saliency of every clip, following TimeChat's format_vhd_output."""
    T = int(duration / CLIP_S)
    tot, num = [0.0] * T, [0] * T
    for t, s in zip(*timechat_parse(text)):
        c = max(0, int((t - 1) / 2))
        if t > duration or c >= T:
            continue
        tot[c] += s
        num[c] += 1
    return [tot[c] / num[c] if num[c] else 0.0 for c in range(T)]


def coverage(target, duration):
    """Summed weight of the intervals that contain each 2-s clip."""
    dur = float(duration)
    T = int(dur / CLIP_S)
    c = [0.0] * T
    for s, e, w in target:
        for i in range(T):
            if s <= CLIP_S * i and min(CLIP_S * i + CLIP_S, dur) <= e:
                c[i] += w
    return c


TARGETS = {"level_stack": level_stack_target, "fifo": fifo_target, "clip": clip_target, "flat": flat_target,
           "set": set_target}
