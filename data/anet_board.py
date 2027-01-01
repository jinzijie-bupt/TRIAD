"""ActivityNet Captions annotations (val_2.json) -> board for scripts/eval_greedy.py, one row per sentence.

  python data/anet_board.py --anno val_2.json --out anet_val2.board.jsonl
"""
import argparse
import json
import os


def build(anno):
    with open(anno, encoding="utf-8") as f:
        src = json.load(f)
    rows = []
    for vid, a in src.items():
        ts, ss = a["timestamps"], a["sentences"]
        assert len(ts) == len(ss), vid
        for (s, e), q in zip(ts, ss):
            rows.append(dict(qid=len(rows), vid=vid, query=str(q).strip(), relevant_windows=[[float(s), float(e)]],
                             duration=float(a["duration"]), video=vid + ".mp4"))
    return rows


def check_against(rows, path):
    """Count the rows that differ from an existing board."""
    with open(path, encoding="utf-8") as f:
        ref = [json.loads(line) for line in f if line.strip()]
    keys = ("qid", "vid", "query", "relevant_windows", "duration")
    bad = [r["qid"] for r, x in zip(rows, ref) if any(r[k] != x[k] for k in keys)]
    return dict(rows=len(rows), reference_rows=len(ref), mismatches=len(bad) + abs(len(rows) - len(ref)),
                first=bad[:5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anno", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-against", default=None)
    a = ap.parse_args()
    rows = build(a.anno)
    with open(a.out + ".part", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(a.out + ".part", a.out)
    print(json.dumps(dict(rows=len(rows), videos=len({r["vid"] for r in rows}))))
    if a.check_against:
        r = check_against(rows, a.check_against)
        print(json.dumps(r))
        if r["mismatches"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
