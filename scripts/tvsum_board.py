"""TVSum highlight benchmark from the raw annotations (Table S23): one query per video, its title.

  python scripts/tvsum_board.py --anno-dir DIR --video-meta data/tvsum_video_meta.json \\
      --out-board tvsum50.board.jsonl --out-labels tvsum50.labels.jsonl
DIR holds ydata-tvsum50-info.tsv and ydata-tvsum50-anno.tsv.
"""
import argparse
import csv
import json
import os

TEST10 = ["Bhxk-O1Y7Ho", "E11zDS9XGzg", "J0nA4VgnoCo", "JKpqYvAdIsw", "JgHubY5Vw3Y",
          "Se3oxnaPsz0", "Yi4Ij2NM7U4", "cjibtmSLxQ4", "fWutDQy1nnY", "sTEELN-vY30"]
N_ANNOTATORS = 20
CLIP = 2.0


def read_info(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    head = rows[0]
    return {r[head.index("video_id")]: dict(category=r[head.index("category")], title=r[head.index("title")])
            for r in rows[1:] if r}


def read_anno(path):
    """{vid: 20 lists of per-frame scores}."""
    A = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 3:
                A.setdefault(c[0], []).append([int(t) for t in c[2].split(",")])
    return A


def clip_labels(per_frame, fps, n_clips):
    """Score of the middle frame of each 2-s clip, for each of the 20 annotators."""
    F = min(len(x) for x in per_frame)
    out = []
    for i in range(n_clips):
        a0, a1 = int(round(i * CLIP * fps)), int(round((i + 1) * CLIP * fps))
        k = min((a0 + a1) // 2, F - 1)
        out.append([float(x[k]) for x in per_frame])
    return out


def build(anno_dir, meta):
    info = read_info(os.path.join(anno_dir, "ydata-tvsum50-info.tsv"))
    anno = read_anno(os.path.join(anno_dir, "ydata-tvsum50-anno.tsv"))
    same_videos = set(info) == set(anno) == set(meta)
    assert len(info) == 50 and same_videos, "expected the 50 TVSum videos in info, anno and video meta"
    board, labels = [], []
    for q, vid in enumerate(sorted(info)):
        assert len(anno[vid]) == N_ANNOTATORS, vid
        fps, frames = float(meta[vid]["fps"]), int(meta[vid]["frames"])
        dur = frames / fps
        n = int(dur / CLIP)
        board.append(dict(qid=q, vid=vid, query=info[vid]["title"], duration=round(dur, 6), video=vid + ".mp4",
                          split=("test" if vid in TEST10 else "train"), category=info[vid]["category"], n_clips=n))
        labels.append(dict(vid=vid, label=clip_labels(anno[vid], fps, n)))
    assert sum(b["split"] == "test" for b in board) == 10
    return board, labels


def check_against(labels, board, files):
    """Compare with label files of QD-DETR or UniVTG (keys vid, query, label)."""
    ref = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    x = json.loads(line)
                    ref[x["vid"]] = x
    L = {x["vid"]: x["label"] for x in labels}
    Q = {b["vid"]: b["query"] for b in board}
    same_lab = sum(L[v] == [[float(t) for t in r] for r in ref[v]["label"]] for v in ref if v in L)
    same_q = sum(Q[v] == ref[v]["query"] for v in ref if v in Q)
    return dict(videos=len(ref), labels_identical=same_lab, queries_identical=same_q)


def write_jsonl(path, rows):
    with open(path + ".part", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anno-dir", required=True)
    ap.add_argument("--video-meta", required=True)
    ap.add_argument("--out-board", required=True)
    ap.add_argument("--out-labels", required=True)
    ap.add_argument("--check-against", nargs="*", default=[])
    a = ap.parse_args()
    with open(a.video_meta, encoding="utf-8") as f:
        meta = json.load(f)
    board, labels = build(a.anno_dir, meta)
    write_jsonl(a.out_board, board)
    write_jsonl(a.out_labels, labels)
    print(json.dumps(dict(videos=len(board), test=sum(b["split"] == "test" for b in board),
                          clips=sum(b["n_clips"] for b in board))))
    if a.check_against:
        r = check_against(labels, board, a.check_against)
        print(json.dumps(r))
        if r["labels_identical"] != r["videos"] or r["queries_identical"] != r["videos"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
