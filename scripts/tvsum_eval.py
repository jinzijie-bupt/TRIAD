"""Top-5 mAP on TVSum from interval maps, with a paired bootstrap over videos (Table S23, CPU).

  python scripts/tvsum_eval.py --board tvsum50.board.jsonl --labels tvsum50.labels.jsonl \\
      --maps triad_hd=maps/phd r_p1=maps/r --pairs triad_hd:r_p1
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from triad import hd as HD  # noqa: E402

NBOOT = 2000
TOPK = 5


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gt(board, labels):
    B = read_jsonl(board)
    L = {x["vid"]: np.asarray(x["label"], float) for x in read_jsonl(labels)}
    G = {}
    for b in B:
        lab = L[b["vid"]]
        assert lab.shape == (b["n_clips"], 20) and int(float(b["duration"]) / 2) == b["n_clips"], b["vid"]
        G[b["vid"]] = dict(label=lab, dur=float(b["duration"]), n=b["n_clips"], test=(b["split"] == "test"))
    return G


def lower_median(y):
    s = np.sort(np.asarray(y, float))
    return s[(len(s) - 1) // 2]


def ap_topk(score, y, k=TOPK):
    """AP over the labels of the k top-scored clips, for one annotator.

    The protocol of UMT, QD-DETR and UniVTG: a clip is positive if its score is above the annotator's median.
    """
    lab = (np.asarray(y, float) > lower_median(y)).astype(float)
    order = np.argsort(-np.asarray(score, float), kind="stable")
    lab = lab[order].tolist()[:k]
    num_gt = sum(lab)
    if num_gt == 0:
        return 0.0
    hits = ap = rec = 0.0
    prc = 1.0
    for j, g in enumerate(lab):
        hits += g
        _rec, _prc = hits / num_gt, hits / (j + 1)
        ap += (_rec - rec) * (prc + _prc) / 2
        rec, prc = _rec, _prc
    return ap


def map_rows(spec, vids):
    files = sorted(glob.glob(os.path.join(spec,
                                          "preds.shard*.jsonl"))) if os.path.isdir(spec) else sorted(glob.glob(spec))
    rows = {}
    for f in files:
        for x in read_jsonl(f):
            if x.get("status") == "ok" and x["vid"] in vids and x["vid"] not in rows:
                rows[x["vid"]] = x
    return rows


def per_video_ap(spec, G):
    """(AP of every video averaged over annotators, number of videos without a map)."""
    vids = sorted(G)
    rows = map_rows(spec, set(vids))
    out, missing = [], 0
    for v in vids:
        g = G[v]
        x = rows.get(v)
        missing += x is None
        E = HD.clip_entries((x or {}).get("entries"), g["dur"], ok=x is not None)
        c = HD.coverage_overlap(E, g["dur"])
        assert len(c) == g["n"]
        sc = HD.saliency_scores(c)
        out.append(np.mean([ap_topk(sc, g["label"][:, a]) for a in range(20)]))
    return np.asarray(out), missing


def boot(dv, idx):
    b = dv[idx].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(delta=round(100 * float(dv.mean()), 2), ci=[round(100 * float(lo), 2), round(100 * float(hi), 2)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--maps", nargs="+", required=True, help="name=<dir|file|glob>")
    ap.add_argument("--pairs", nargs="*", default=[], help="a:b -> paired bootstrap of a - b")
    ap.add_argument("--out", default=None, help="per-video AP table (tsv)")
    a = ap.parse_args()
    G = load_gt(a.board, a.labels)
    vids = sorted(G)
    t10 = np.array([G[v]["test"] for v in vids])
    maps = dict(m.split("=", 1) for m in a.maps)
    PV, res = {}, {}
    for name, spec in maps.items():
        PV[name], miss = per_video_ap(spec, G)
        res[name] = dict(all50=round(100 * float(PV[name].mean()), 2),
                         test10=round(100 * float(PV[name][t10].mean()), 2), videos_without_map=miss)
        print(json.dumps({name: res[name]}))
    idx = np.random.default_rng(0).integers(0, len(vids), size=(NBOOT, len(vids)))
    idx10 = np.random.default_rng(0).integers(0, int(t10.sum()), size=(NBOOT, int(t10.sum())))
    for p in a.pairs:
        x, y = p.split(":")
        dv = PV[x] - PV[y]
        print(json.dumps({"%s - %s" % (x, y): dict(all50=boot(dv, idx), test10=boot(dv[t10], idx10))}))
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write("vid\tsplit\tn_clips\t" + "\t".join("AP_" + n for n in PV) + "\n")
            for i, v in enumerate(vids):
                f.write("%s\t%s\t%d\t" % (v, "test" if G[v]["test"] else "train", G[v]["n"])
                        + "\t".join("%.4f" % (100 * PV[n][i]) for n in PV) + "\n")


if __name__ == "__main__":
    main()
