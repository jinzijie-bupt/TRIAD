#!/usr/bin/env python3
"""Add queries, durations and reference windows to the files of the TRIAD-data dataset.

For Charades-STA, QV-M2 and ActivityNet Captions the dataset has model outputs and an id per row.

  charades     "idx": 0-based line number in charades_sta_test.txt
  qvm2         "qid": qid in the QV-M2 test jsonl
  activitynet  "idx": 0-based sentence number in val_2.json (videos in file order,
               sentences in their order within each video)

  python data/add_annotations.py charades --sta charades_sta_test.txt --csv Charades_v1_test.csv --out DIR FILE...
  python data/add_annotations.py qvm2 --anno test.jsonl --out DIR FILE...
  python data/add_annotations.py activitynet --anno val_2.json --out DIR FILE...

FILE is a .jsonl or .jsonl.gz file from maps/ or predictions/. Outputs are plain .jsonl files.
The map files then work with scripts/post_maps.py.
For QV-M2, pass the official test jsonl as --gt.
"""
import argparse
import csv
import gzip
import json
import os


def read_lines(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line.rstrip("\n")


def load_charades(sta, csv_path):
    """idx -> annotation. Durations are the "length" column of Charades_v1_test.csv."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        length = {r["id"]: float(r["length"]) for r in csv.DictReader(f)}
    table = {}
    with open(sta, encoding="utf-8") as f:
        for i, line in enumerate(f):
            head, query = line.rstrip("\r\n").split("##", 1)
            vid, start, end = head.split()
            table[i] = dict(vid=vid, query=query, duration=length[vid], gt=[[float(start), float(end)]])
    return table


def load_qvm2(path):
    table = {}
    for d in map(json.loads, read_lines(path)):
        table[d["qid"]] = dict(vid=d["vid"], query=d["query"], duration=float(d["duration"]), gt=d["relevant_windows"])
    return table


def load_activitynet(path):
    with open(path, encoding="utf-8") as f:
        src = json.load(f)
    table = {}
    for vid, a in src.items():
        for (start, end), query in zip(a["timestamps"], a["sentences"]):
            table[len(table)] = dict(vid=vid, query=query.strip(), duration=float(a["duration"]),
                                     gt=[float(start), float(end)])
    return table


def restore(row, table, key):
    ann = table[row[key]]
    if "vid" in row and row["vid"] != ann["vid"]:
        raise ValueError(f"{key}={row[key]}: video id differs from the annotation file ({row['vid']} vs {ann['vid']})")
    out = dict(row, **ann)
    if key == "qid" and "entries" not in row:  # QV-M2 submissions carry no reference windows
        del out["gt"], out["duration"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["charades", "qvm2", "activitynet"])
    ap.add_argument("files", nargs="+", help="public map or prediction files")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--sta", help="charades_sta_test.txt")
    ap.add_argument("--csv", help="Charades_v1_test.csv")
    ap.add_argument("--anno", help="QV-M2 test jsonl or ActivityNet Captions val_2.json")
    a = ap.parse_args()
    if a.dataset == "charades":
        if not (a.sta and a.csv):
            ap.error("charades needs --sta and --csv")
        table, key = load_charades(a.sta, a.csv), "idx"
    else:
        if not a.anno:
            ap.error(a.dataset + " needs --anno")
        load = load_qvm2 if a.dataset == "qvm2" else load_activitynet
        table, key = load(a.anno), "qid" if a.dataset == "qvm2" else "idx"
    os.makedirs(a.out, exist_ok=True)
    for path in a.files:
        name = os.path.basename(path)
        name = name[:-3] if name.endswith(".gz") else name
        dst = os.path.join(a.out, name)
        if os.path.abspath(dst) == os.path.abspath(path):
            raise SystemExit("--out must differ from the input directory")
        n = 0
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            for line in read_lines(path):
                f.write(json.dumps(restore(json.loads(line), table, key), ensure_ascii=False) + "\n")
                n += 1
        print(f"{dst}: {n} rows")


if __name__ == "__main__":
    main()
