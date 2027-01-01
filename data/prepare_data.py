"""Training rows from the official annotations of ActivityNet Captions and Charades-STA. See docs/TRAINING.md.

  python data/prepare_data.py --anet train.json --out anet.jsonl
  python data/prepare_data.py --charades charades_sta_train.txt --charades-csv Charades_v1_train.csv --out sta.jsonl
  python data/prepare_data.py --in rows.jsonl --out rows.portable.jsonl   (only make the video paths relative)
"""
import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from triad.targets import clean_query  # noqa: E402

PROMPT = ('<video>To accurately pinpoint the event "{query}" in the video, determine the precise time period of the '
          'event. Provide the start and end times (in seconds) in the format "start time to end time" within <answer> '
          '</answer> tags. Example: <answer> 12 to 18 </answer>')
TOTAL_PIXELS = 14336 * 32 * 32   # 14336 visual tokens per video

# (regular expression on the directory of the original path, dataset folder)
DIR_MAP = [
    (r"(^|/)anet[^/]*(/|$)|(^|/)activitynet[^/]*(/|$)", "activitynet"),
    (r"(^|/)charades[^/]*(/|$)", "charades"),
    (r"(^|/)qvh[^/]*(/|$)|(^|/)qvhighlights[^/]*(/|$)", "qvhighlights"),
]
DROP = ("label", "convention_id")
_TAG = re.compile(r"^[a-z]+\d+_")      # version tag in front of "source"
_PID_TAG = re.compile(r"^[a-z]+\d+:")  # the same tag in front of "problem_id"


# ---- rows from official annotations
def grounding_row(source, folder, vid, index, query, window, duration, fps, max_frames):
    """One sentence with its annotated window, as read by the SFT and RL stages."""
    return dict(problem=PROMPT.replace("{query}", clean_query(query)), answer=json.dumps(window), images=[],
                videos=[dict(path=f"{folder}/{vid}.mp4", fps=fps, max_frames=max_frames, total_pixels=TOTAL_PIXELS)],
                problem_type="temporal_grounding", source=source, problem_id=f"{source}:{vid}:{index}",
                duration=duration)


def anet_rows(path):
    """ActivityNet Captions json. The index counts the sentences of the file, like qid in data/anet_board.py."""
    with open(path, encoding="utf-8") as f:
        anno = json.load(f)
    rows, index = [], 0
    for vid, a in anno.items():
        for window, sentence in zip(a["timestamps"], a["sentences"]):
            window = [float(t) for t in window]
            rows.append(grounding_row("anet", "activitynet", vid, index, sentence, window, float(a["duration"]), 2.0,
                                      768))
            index += 1
    return rows


def charades_rows(path, csv_path):
    """Charades-STA lines "VID start end##sentence"; the video lengths come from the Charades csv file."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        length = {r["id"]: float(r["length"]) for r in csv.DictReader(f)}
    rows = []
    with open(path, encoding="utf-8") as f:
        for index, line in enumerate(x for x in f if x.strip()):
            head, sentence = line.strip().split("##", 1)
            vid, start, end = head.split()
            window = [float(start), float(end)]
            rows.append(grounding_row("sta", "charades", vid, index, sentence, window, length[vid], 4.0, 160))
    return rows


def to_board(rows):
    """Board rows for scripts/eval_greedy.py; qid is the index in problem_id."""
    out = []
    for r in rows:
        source, vid, index = r["problem_id"].split(":")
        query = r["problem"].split('the event "', 1)[1].rsplit('" in the video', 1)[0]
        out.append(dict(qid=int(index), vid=vid, query=query, relevant_windows=[json.loads(r["answer"])],
                        duration=r["duration"], video=r["videos"][0]["path"]))
    return out


def with_greedy_answers(rows, preds):
    """Recall rows of the soft-target stage: the answer is the model's own greedy answer instead of the annotation."""
    pred = {int(p["qid"]): p["pred"] for p in preds if p.get("status", "ok") == "ok" and p.get("parse_ok", True)}
    out = []
    for r in rows:
        window = pred.get(int(r["problem_id"].rsplit(":", 1)[1]))
        if window is not None and window[1] > window[0]:
            out.append(dict(r, answer=json.dumps(window), mt_kind="p1", mt_k=1, mt_j=0, mt_w=1.0))
    return out


# ---- existing rows: relative video paths
def dataset_of(path, rules):
    d = os.path.dirname(path.replace("\\", "/"))
    for pat, name in rules:
        if re.search(pat, d, flags=re.IGNORECASE):
            return name
    return None


def relative(path, rules):
    ds = dataset_of(path, rules)
    return None if ds is None else ds + "/" + os.path.basename(path.replace("\\", "/"))


def convert(row, rules, drop, keep_tags):
    """-> (row with relative video paths, paths that match no dataset folder)."""
    out, bad = {}, []

    def rel(path):
        r = relative(path, rules)
        if r is None:
            bad.append(path)
        return r

    for k, v in row.items():
        if k in drop:
            continue
        if k == "videos" and isinstance(v, list):
            v = [dict(e, path=rel(e["path"])) if isinstance(e, dict) and "path" in e
                 else rel(e) if isinstance(e, str) else e for e in v]
        elif k == "path" and isinstance(v, str):
            v = rel(v)
        elif k == "source" and isinstance(v, str) and not keep_tags:
            v = _TAG.sub("", v)
        elif k in ("problem_id", "member_ids") and isinstance(v, str) and not keep_tags:
            if k == "member_ids" and v.startswith("["):
                try:
                    v = json.dumps([_PID_TAG.sub("", x) for x in json.loads(v)])
                except ValueError:
                    pass
            else:
                v = _PID_TAG.sub("", v)
        out[k] = v
    return out, bad


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path + ".part", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--anet", help="ActivityNet Captions train.json")
    src.add_argument("--charades", help="charades_sta_train.txt")
    src.add_argument("--in", dest="inp", help="existing training rows (jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--charades-csv", help="Charades_v1_train.csv, for the video lengths")
    ap.add_argument("--sample", type=int, default=0, help="keep this many random rows (seed 0)")
    ap.add_argument("--board", help="also write the rows as a board for scripts/eval_greedy.py")
    ap.add_argument("--greedy", nargs="+", help="preds.shard*.jsonl of scripts/eval_greedy.py: write soft-target rows")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows")
    conv = ap.add_argument_group("with --in")
    conv.add_argument("--drop", nargs="*", default=list(DROP), help="fields to remove")
    conv.add_argument("--dir-map", nargs="*", default=[], help="extra rules 'regex=dataset', tried before the defaults")
    conv.add_argument("--keep-source-tags", action="store_true")
    conv.add_argument("--allow-unmapped", action="store_true")
    a = ap.parse_args()
    if a.charades and not a.charades_csv:
        ap.error("--charades needs --charades-csv")
    if a.inp and (a.board or a.greedy):
        ap.error("--board and --greedy need --anet or --charades")
    summary = {}
    if a.inp:
        rules = [tuple(x.rsplit("=", 1)) for x in a.dir_map] + DIR_MAP
        rows, unmapped = [], []
        raw = read_jsonl(a.inp)
        for row in raw[:a.limit] if a.limit else raw:
            new, bad = convert(row, rules, set(a.drop), a.keep_source_tags)
            rows.append(new)
            unmapped += bad
        if unmapped and not a.allow_unmapped:
            dirs = sorted({os.path.dirname(p) for p in unmapped})[:5]
            sys.exit(f"{len(unmapped)} videos match no dataset folder, e.g. in {dirs}; add --dir-map rules")
        summary["unmapped"] = len(unmapped)
    else:
        rows = anet_rows(a.anet) if a.anet else charades_rows(a.charades, a.charades_csv)
        n = len(rows)
        rows = [r for r in rows if json.loads(r["answer"])[1] > json.loads(r["answer"])[0]]
        summary["skipped_empty_windows"] = n - len(rows)
        rows = rows[:a.limit] if a.limit else rows
        if a.sample and a.sample < len(rows):
            rows = [rows[i] for i in sorted(random.Random(0).sample(range(len(rows)), a.sample))]
        if a.board:
            write_jsonl(a.board, to_board(rows))
        if a.greedy:
            n = len(rows)
            rows = with_greedy_answers(rows, [p for path in a.greedy for p in read_jsonl(path)])
            summary["without_greedy_answer"] = n - len(rows)
    write_jsonl(a.out, rows)
    print(json.dumps(dict(rows=len(rows), sources=dict(Counter(r.get("source") for r in rows)), **summary)))


if __name__ == "__main__":
    main()
