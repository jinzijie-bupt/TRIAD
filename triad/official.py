"""Wrappers around the official QVHighlights evaluator (standalone_eval, not included; needs scikit-learn)."""
import os
import sys
import numpy as np

from .mbr import TAUS

_E = None


def load(odir):
    """Import standalone_eval from odir, the directory that contains it. mAP then runs without a process pool."""
    global _E
    if _E is not None:
        return _E
    if not os.path.isfile(os.path.join(odir, "standalone_eval", "eval.py")):
        raise FileNotFoundError(f"{odir}/standalone_eval/eval.py not found (official QVHighlights evaluator)")
    sys.path.insert(0, odir)
    from standalone_eval import eval as E
    _mr = E.compute_mr_ap

    def _mr1(*a, **k):
        k["num_workers"] = 1
        return _mr(*a, **k)

    E.compute_mr_ap = _mr1
    _E = E
    return E


def official(sub, G):
    """Official moment-retrieval metrics, two decimals."""
    r = _E.eval_submission(sub, G, verbose=False, match_number=False)["brief"]
    return {k: round(float(v), 2) for k, v in r.items() if k.startswith("MR-")}


def mr_metrics(sub, G):
    o = official(sub, G)
    return {k: o[k] for k in ("MR-full-mAP", "MR-full-mAP@0.5", "MR-full-mAP@0.75", "MR-full-R1@0.5",
                              "MR-full-R1@0.7")}


def per_query_ap(sub, G):
    gq = {g["qid"]: [{"video-id": g["qid"], "t-start": w[0], "t-end": w[1]} for w in g["relevant_windows"]]
          for g in G}
    out = {}
    thd = [float(f"{e:.2f}") for e in TAUS]
    for d in sub:
        pr = [{"video-id": d["qid"], "t-start": w[0], "t-end": w[1], "score": w[2]}
              for w in d["pred_relevant_windows"][:10]]
        out[d["qid"]] = np.asarray(_E.compute_average_precision_detection_wrapper([d["qid"], gq[d["qid"]], pr],
                                                                                  tiou_thresholds=thd)[1])
    return out


def official_qvh(sub, gt):
    """Official moment-retrieval and highlight metrics; rows need pred_saliency_scores for the highlight part."""
    E = _E
    q = {d["qid"] for d in sub}
    gt = [d for d in gt if d["qid"] in q]
    met, brief = {}, {}
    for rng_, name in zip([[0, 10], [10, 30], [30, 150], [0, 150]], ["short", "middle", "long", "full"]):
        s_, g_ = E.get_data_by_range(sub, gt, rng_)
        met[name] = {"MR-mAP": E.compute_mr_ap(s_, g_, num_workers=1), "MR-R1": E.compute_mr_r1(s_, g_), "n": len(g_)}
    brief.update({"MR-full-mAP": met["full"]["MR-mAP"]["average"], "MR-full-mAP@0.5": met["full"]["MR-mAP"]["0.5"],
                  "MR-full-mAP@0.75": met["full"]["MR-mAP"]["0.75"],
                  "MR-short-mAP": met["short"]["MR-mAP"]["average"],
                  "MR-middle-mAP": met["middle"]["MR-mAP"]["average"],
                  "MR-long-mAP": met["long"]["MR-mAP"]["average"], "MR-full-R1@0.5": met["full"]["MR-R1"]["0.5"],
                  "MR-full-R1@0.7": met["full"]["MR-R1"]["0.7"]})
    qp = {d["qid"]: d for d in sub}
    full = {d["qid"]: E.mk_gt_scores(d) for d in gt}
    for mn, nm in zip([2, 3, 4], ["Fair", "Good", "VeryGood"]):
        b = {k: (v >= mn).astype(float) for k, v in full.items()}
        h = E.compute_hl_hit1(qp, b)
        m = E.compute_hl_ap(qp, b, num_workers=1)
        met[f"HL-min-{nm}"] = {"HL-mAP": m, "HL-Hit1": h}
        brief[f"HL-min-{nm}-mAP"] = m
        brief[f"HL-min-{nm}-Hit1"] = h
    met["brief"] = brief
    met["n_queries"] = len(sub)
    return met
