"""Is the greedy answer at the top of its map? A quick check before reading a new model in full (CPU).

  python scripts/check_greedy_top.py "maps/tl8/preds.shard*.jsonl" [--limit 60]
PASS needs the greedy answer in the map for 90% of the queries and at rank 1 for 80%. Exit code 0 = PASS, 1 = FAIL,
3 = no usable rows.
"""
import argparse
import glob
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-in", type=float, default=0.90)
    ap.add_argument("--min-rank1", type=float, default=0.80)
    a = ap.parse_args()
    rows = {}
    for fn in sorted(glob.glob(a.spec)):
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                if d.get("status") == "ok" or d["uid"] not in rows:
                    rows[d["uid"]] = d
    R = sorted((d for d in rows.values() if d.get("status") == "ok"),
               key=lambda d: (d.get("idx") is None, d.get("idx"), d["uid"]))
    if a.limit:
        R = R[: a.limit]
    n = len(R)
    if not n:
        print("no ok rows")
        return 3
    if not all("greedy_rank" in d for d in R):
        print("rows without a greedy decode (read with --greedy 1)")
        return 3
    f = lambda k: round(k / n, 4)
    tie = 0
    for d in R:
        E, rk = d.get("entries") or [], d.get("greedy_rank")
        if rk == 1 or (rk is not None and E and abs(E[rk - 1][2] - E[0][2]) <= 1e-12 * max(1.0, E[0][2])):
            tie += 1
    mean = lambda v: (round(sum(v) / len(v), 5) if v else None)
    S = dict(n_rows=len(rows), n=n, in_map=f(sum(1 for d in R if d.get("greedy_rank") is not None)),
             rank1=f(sum(1 for d in R if d.get("greedy_rank") == 1)), rank1_or_tie=f(tie),
             in_map_bin=f(sum(1 for d in R if d.get("greedy_rank_bin") is not None)),
             rank1_bin=f(sum(1 for d in R if d.get("greedy_rank_bin") == 1)),
             anchor_kinds={k: sum(1 for d in R if d.get("anchor_kind") == k)
                           for k in sorted({str(d.get("anchor_kind")) for d in R})},
             p_open_mean=mean([d["p_open"] for d in R if d.get("p_open") is not None]),
             mass_entries_mean=mean([d.get("mass_entries", 0.0) for d in R]),
             start_cover_mean=mean([d.get("start_cover", 0.0) for d in R]),
             n_start_at_cap=sum(1 for d in R if d.get("n_start_expanded", 0) >= (d.get("cfg") or {}).get("m_max",
                                                                                                         40)),
             n_requests_mean=mean([d.get("n_requests", 0) for d in R]),
             t_map_mean=mean([d.get("t_map", 0.0) for d in R]),
             verify_ids_all_equal=all(d["verify_ids"].get("equal") for d in R if d.get("verify_ids")))
    ok = S["in_map"] >= a.min_in and S["rank1"] >= a.min_rank1 and S["verify_ids_all_equal"]
    S["verdict"] = "PASS" if ok else "FAIL"
    print(json.dumps(S, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
