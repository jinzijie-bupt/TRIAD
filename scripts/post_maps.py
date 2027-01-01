"""Interval maps -> best window, ranked list, highlight scores and metrics (CPU). See docs/READOUT.md.

  python scripts/post_maps.py --board qvh --p1 maps/p1 --pset maps/pset --phd maps/phd --gt GT.jsonl --out DIR \\
      --official-dir DIR_WITH_standalone_eval
  python scripts/post_maps.py --board charades --p1 maps/p1 --out DIR
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
from triad import maps as MP, mbr as MB, joint_list as JL, hd as HD, official as OF  # noqa: E402

REPORT_TAUS = (0.3, 0.5, 0.7)


def wjson(path, obj, lines=False):
    with open(path + ".part", "w") as f:
        if lines:
            for x in obj:
                f.write(json.dumps(x) + "\n")
        else:
            json.dump(obj, f, indent=1)
    os.replace(path + ".part", path)


def readout_stats(W, qids, gtq):
    iou = np.array([MP.iou_max(W[q], gtq[q]) for q in qids])
    r = {f"R1@{t}": round(100 * float((iou >= t).mean()), 2) for t in REPORT_TAUS}
    r["mIoU"] = round(100 * float(iou.mean()), 2)
    return r, iou


def hd_rows(spec, gt, rule="raw"):
    """Highlight map -> {qid: (submission row, coverage)}, and counts.

    Rows are matched to the ground truth by (vid, query). Under the raw rule a query without a map gets all-zero
    scores.
    """
    key = {}
    for d in gt:
        key.setdefault((d["vid"], d["query"].strip()), []).append(d)
    out, st, seen = {}, Counter(), set()
    for d in MP.rows(spec):
        hits = key.get((d["vid"], d["query"].strip()), [])
        if len(hits) != 1:
            st["gt_match_not_1"] += 1
            continue
        g = hits[0]
        if g["qid"] in seen:
            st["dup"] += 1
            continue
        seen.add(g["qid"])
        dur = float(g["duration"])
        Ent = HD.clip_entries(d.get("entries"), dur, d.get("status") == "ok")
        if not Ent:
            st["no_entry"] += 1
        sc, c = HD.clip_scores(Ent, dur, rule)
        cl = MP.nms2d(Ent, 0.7, 10, "own") or [[0.0, dur, 0.0]]
        out[g["qid"]] = ({"qid": g["qid"], "query": g["query"], "vid": g["vid"],
                          "pred_relevant_windows": [[round(s, 4), round(e, 4), round(p, 10)] for s, e, p in cl],
                          "pred_saliency_scores": sc}, c)
        st["rows"] += 1
    if rule == "raw":
        for g in gt:
            if g["qid"] not in out:
                T = int(float(g["duration"]) / 2)
                st["zero_filled"] += 1
                out[g["qid"]] = ({"qid": g["qid"], "query": g["query"], "vid": g["vid"],
                                  "pred_relevant_windows": [[0.0, float(g["duration"]), 0.0]],
                                  "pred_saliency_scores": [0.0] * T}, np.zeros(T))
    return out, dict(st)


def run_qvh(a):
    res = {"board": "qvh", "args": vars(a)}
    has_off = bool(a.official_dir)
    if has_off:
        OF.load(a.official_dir)
    Gall, kk = MP.load_gt(a.gt)
    if not a.p1:   # HD only
        H, hst = hd_rows(MP.spec_of(a.phd), Gall, a.hd_rule)
        hsub = [H[g["qid"]][0] for g in Gall if g["qid"] in H]
        res.update(n_gt=len(Gall), hd_rule=a.hd_rule, hd_stats=hst)
        wjson(os.path.join(a.out, "hd_submission.jsonl"), hsub, lines=True)
        if has_off and Gall and "saliency_scores" in Gall[0]:
            b = OF.official_qvh(hsub, Gall)["brief"]
            res["hd_official"] = {"HD-VeryGood-mAP": b["HL-min-VeryGood-mAP"],
                                  "HD-VeryGood-HIT@1": b["HL-min-VeryGood-Hit1"],
                                  "HL": {k: v for k, v in b.items() if k.startswith("HL-")}}
        wjson(os.path.join(a.out, "metrics.json"), res)
        print("hd", json.dumps({k: res.get(k) for k in ("hd_rule", "hd_stats", "hd_official")}), flush=True)
        return
    m1 = MP.load_map(MP.spec_of(a.p1), kk)
    ms = MP.load_map(MP.spec_of(a.pset), kk) if a.pset else None
    qids = [g["qid"] for g in Gall if g["qid"] in m1 and (ms is None or g["qid"] in ms)]
    qs = set(qids)
    G = [g for g in Gall if g["qid"] in qs]
    has_gt = all(g.get("relevant_windows") for g in G) and len(G) > 0
    gtq = {g["qid"]: g["relevant_windows"] for g in G} if has_gt else None
    res.update(n_gt=len(Gall), n=len(G), n_p1_matched=len(m1), n_pset_matched=(len(ms) if ms is not None else None))
    print(f"GT {len(Gall)} | P_1 matched {len(m1)} | P_set matched {res['n_pset_matched']} | evaluated {len(G)}",
          flush=True)
    # ---- R@1: grid MBR (paper readout), raw MBR and mode (side)
    Wg, Wr, Wm, ncell = {}, {}, {}, []
    for g in G:
        q = g["qid"]
        C, p = m1[q]
        D = int(round(float(g["duration"])))
        Wg[q], nc = MB.mbr_grid(C, p, D)
        ncell.append(nc)
        if a.side_raw:
            Wr[q] = MB.mbr_raw(C, p)
        j = int(np.argmax(p))
        Wm[q] = [float(C[j, 0]), float(C[j, 1])]
    res["grid_cells_median"] = float(np.median(ncell)) if ncell else None
    IOU = {}
    READOUTS = [("mbr_grid", Wg)] + ([("mbr_raw", Wr)] if a.side_raw else []) + [("mode", Wm)]
    if has_gt:
        res["R1"] = {}
        for nm, W in READOUTS:
            r, IOU[nm] = readout_stats(W, qids, gtq)
            if has_off:
                o = OF.mr_metrics([MP.sub_row(g, [W[g["qid"]]]) for g in G], G)
                r["official_R1@0.5"] = o["MR-full-R1@0.5"]
                r["official_R1@0.7"] = o["MR-full-R1@0.7"]
            res["R1"][nm] = r
        res["R1_readout"] = "mbr_grid"
    for nm, W in READOUTS:
        wjson(os.path.join(a.out, f"r1_{nm}.jsonl"), [MP.sub_row(g, [W[g["qid"]]]) for g in G], lines=True)
    # ---- joint list (beta 1; slot 1 = the R@1 window unless --slot1 tau)
    J = None
    if ms is not None:
        J = JL.joint_lists(ms, qids, Wg, 1.0, m1=m1, slot1_rule=a.slot1)
        res["slot1_rule"] = a.slot1
        sub = [MP.sub_row(g, J[g["qid"]]) for g in G]
        wjson(os.path.join(a.out, "joint_list.jsonl"), sub, lines=True)
        if has_gt:
            res["joint_R@5"] = {f"R@5@{t}": round(100 * float(np.mean([MP.hit(J[q][:5], gtq[q], t) for q in qids])),
                                                  2)
                                for t in (0.5, 0.7)}
            if has_off:
                res["joint_official"] = OF.official(sub, G)
    # ---- HD
    H = None
    if a.phd:
        gt_hd = [g for g in Gall if g["qid"] in qs] if a.hd_same_queries else Gall
        H, hst = hd_rows(MP.spec_of(a.phd), gt_hd, a.hd_rule)
        res["hd_stats"] = hst
        res["hd_rule"] = a.hd_rule
        hsub = [H[g["qid"]][0] for g in gt_hd if g["qid"] in H]
        wjson(os.path.join(a.out, "hd_submission.jsonl"), hsub, lines=True)
        if has_off and gt_hd and "saliency_scores" in gt_hd[0]:
            met = OF.official_qvh(hsub, gt_hd)
            b = met["brief"]
            res["hd_official"] = {"HD-VeryGood-mAP": b["HL-min-VeryGood-mAP"],
                                  "HD-VeryGood-HIT@1": b["HL-min-VeryGood-Hit1"],
                                  "HL": {k: v for k, v in b.items() if k.startswith("HL-")}}
    # ---- combined submission (official format)
    comb = []
    for g in G:
        q = g["qid"]
        row = MP.sub_row(g, J[q] if J is not None else [Wg[q]])
        if H is not None and q in H:
            row["pred_saliency_scores"] = H[q][0]["pred_saliency_scores"]
        comb.append(row)
    wjson(os.path.join(a.out, "submission.jsonl"), comb, lines=True)
    pq = []
    for k, g in enumerate(G):
        q = g["qid"]
        r = {"qid": q}
        for nm, W in READOUTS:
            r[nm] = W[q]
            if has_gt:
                r["iou_" + nm] = float(IOU[nm][k])
        if J is not None:
            r["joint"] = J[q]
        pq.append(r)
    wjson(os.path.join(a.out, "per_query.jsonl"), pq, lines=True)
    wjson(os.path.join(a.out, "metrics.json"), res)
    for k in ("R1", "joint_R@5", "joint_official", "hd_official"):
        if k in res:
            print(k, json.dumps(res[k]), flush=True)


def _lines(spec):
    fs = sorted(glob.glob(spec)) if any(c in spec for c in "*?[") else [spec]
    for fn in fs:
        for row_text in open(fn, encoding="utf-8"):
            if row_text.strip():
                yield row_text


def run_dec(a):
    spec = MP.spec_of(a.p1)
    rows_, infos = [], []
    if a.procs > 1:
        from multiprocessing import Pool
        with Pool(a.procs) as pool:
            it = list(pool.imap(MB.mbr_pick, _lines(spec), chunksize=2))
    else:
        it = [MB.mbr_pick(row_text) for row_text in _lines(spec)]
    for r, info in it:
        infos.append(info)
        if r is not None:
            rows_.append(r)
    wjson(os.path.join(a.out, "picks.jsonl"), infos, lines=True)
    res = {"board": a.board, "args": vars(a), "rows": len(infos), "queries_scored": len(rows_),
           "R1_readout": "mbr_u4", "by_subset": {}}
    print(f"queries {len(rows_)}")
    for sel_name, sel in (("all", lambda r: True), ("k=1", lambda r: r["k"] == 1), ("k>=2", lambda r: r["k"] >= 2)):
        R = [r for r in rows_ if sel(r)]
        res["by_subset"][sel_name] = {}
        for name in ("mode", "mbr_iou", "mbr_u4"):
            v = np.array([r[name] for r in R])
            if len(v) == 0:
                continue
            line = {"n": int(len(v)), "R1@0.3": round(100 * float((v >= .3).mean()), 2),
                    "R1@0.5": round(100 * float((v >= .5).mean()), 2),
                    "R1@0.7": round(100 * float((v >= .7).mean()), 2), "mIoU": round(100 * float(v.mean()), 2)}
            res["by_subset"][sel_name][name] = line
            print(f"{sel_name:5s} {name:8s} n {len(v):5d}  R1@.3 {100*(v>=.3).mean():.2f}  R1@.5 "
                  f"{100*(v>=.5).mean():.2f}  R1@.7 {100*(v>=.7).mean():.2f}  mIoU {100*v.mean():.2f}")
    wjson(os.path.join(a.out, "metrics.json"), res)


def main():
    ap = argparse.ArgumentParser(description="interval maps -> R@1 (MBR), mAP (joint list), HD (coverage)")
    ap.add_argument("--board", choices=["qvh", "charades", "anet"], required=True)
    ap.add_argument("--p1", default=None,
                    help="P_1 map dir (preds.shard*.jsonl) or file / glob (qvh: optional, HD only without it)")
    ap.add_argument("--pset", default=None, help="qvh: P_set map (joint list for mAP)")
    ap.add_argument("--phd", default=None, help="qvh: P_hd map (highlight scores)")
    ap.add_argument("--gt", default=None, help="qvh: GT jsonl (highlight_{val,test}_release.jsonl format)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--official-dir", default=None,
                    help="directory that contains the official standalone_eval/ package")
    ap.add_argument("--side-raw", type=int, default=1, choices=[0, 1],
                    help="qvh: also compute the raw-entry MBR side readout r1_mbr_raw.jsonl (1; slow on wide maps) "
                         "or skip it (0)")
    ap.add_argument("--slot1", choices=list(JL.SLOT1_RULES), default="r1",
                    help="qvh joint list slot 1: r1 = the R@1 window (paper); tau = tau-count MBR over all P_1 "
                         "entries")
    ap.add_argument("--hd-rule", choices=list(HD.RULES), default="raw",
                    help="qvh, HD rule: raw = coverage (12 dp) submitted as is, official tie handling (paper); rank "
                         "= strict ranks, ties by clip index")
    ap.add_argument("--hd-same-queries", type=int, default=1,
                    help="qvh: score HD on the queries evaluated for R@1 / mAP (1) or on all GT rows (0)")
    ap.add_argument("--procs", type=int, default=1, help="charades / anet: worker processes")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "metrics.json")) and not a.force:
        raise SystemExit(f"{a.out}/metrics.json exists (use --force)")
    if a.board == "qvh":
        if not a.gt:
            raise SystemExit("--gt is required for --board qvh")
        if not a.p1 and not a.phd:
            raise SystemExit("--board qvh needs --p1 and / or --phd")
        run_qvh(a)
    else:
        if not a.p1:
            raise SystemExit("--p1 is required for --board charades / anet")
        run_dec(a)


if __name__ == "__main__":
    main()
