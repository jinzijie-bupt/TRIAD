#!/usr/bin/env python3
"""TRIAD on one video and one query: best interval, ranked intervals and a highlight score per 2-second clip.

  python demo.py video.mp4 "a woman chops vegetables" --json out.json --plot out.png
  python demo.py --maps DIR          # recompute the results from a --save-maps directory, on CPU
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

TAIL = ('Provide the start and end times (in seconds) in the format "start time to end time" within <answer> '
        '</answer> tags. Example: <answer> 12 to 18 </answer>')
P_SET = ('The event "{query}" may occur in several separate time periods of the video; determine the precise time '
         'period of any one of them. ' + TAIL)
P_HD = ('Find the highlight of the video for this query "{query}": give the time span where the video matches the '
        'query most strongly. ' + TAIL)
MAPS = ("p1", "pset", "phd")   # recall, set, highlight


def video_duration(path):
    from decord import VideoReader, cpu
    vr = VideoReader(path, ctx=cpu(0), num_threads=2)
    return len(vr) / float(vr.get_avg_fps())


def read_video(a, out_dir):
    """Write the recall, set and highlight maps of the query to out_dir/{p1,pset,phd}."""
    import read_maps
    video = os.path.abspath(a.video)
    row = dict(vid=os.path.splitext(os.path.basename(video))[0], video=video, query=a.query,
               duration=video_duration(video), uid="0", qid=0)
    board = os.path.join(out_dir, "board.jsonl")
    with open(board, "w", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")   # ASCII escapes: safe under any locale
    attn = a.attn
    if attn == "auto":
        attn = "flash" if a.device.startswith("cuda") and importlib.util.find_spec("vllm") else "torch"
    dirs = {m: os.path.join(out_dir, m) for m in MAPS}
    argv = ["read_maps.py", "--reader", "tree", "--model", a.model, "--board", board,
            "--instruction", read_maps.DEFAULT_INSTRUCTION, "--out", dirs["p1"],
            "--extra-map", dirs["pset"], P_SET, "--extra-map", dirs["phd"], P_HD,
            "--fps", str(a.fps), "--max-frames", str(a.max_frames), "--device", a.device,
            "--dtype", "bfloat16" if a.device.startswith("cuda") else "float32", "--attn", attn,
            "--gpu-mem-util", "0.95", "--videos-in-flight", "1", "--num-workers", "0"]
    old, sys.argv = sys.argv, argv
    try:
        read_maps.main()
    finally:
        sys.argv = old


def map_row(map_dir):
    """The single row of a map directory."""
    from triad import maps as MP
    rows = list(MP.load_rows(MP.spec_of(map_dir)).values())
    if len(rows) != 1:
        raise SystemExit(f"{map_dir}: expected the map of one query, found {len(rows)}")
    d = rows[0]
    if d.get("status") != "ok":
        raise SystemExit(f"{map_dir}: reading failed: {d.get('error')}\n{d.get('traceback') or ''}")
    return d


def readouts(maps_dir, top=5):
    """Maps of one query -> best interval, ranked intervals and clip scores."""
    import post_maps
    from triad import maps as MP, mbr as MB, joint_list as JL
    dirs = {m: os.path.join(maps_dir, m) for m in MAPS}
    rows = {m: map_row(d) for m, d in dirs.items()}
    d = rows["p1"]
    duration = float(d["duration"])
    gt = [dict(qid=0, vid=d["vid"], query=d["query"], duration=duration)]
    key = {(d["vid"], d["query"].strip()): gt[0]}
    p1, pset = (MP.load_map(MP.spec_of(dirs[m]), key) for m in ("p1", "pset"))
    if 0 not in p1 or 0 not in pset:
        raise SystemExit("the model gave no valid interval for this query")
    best, _ = MB.mbr_grid(*p1[0], int(round(duration)))
    ranked = JL.joint_lists(pset, [0], {0: best}, 1.0)[0][:top]
    highlight, _ = post_maps.hd_rows(MP.spec_of(dirs["phd"]), gt, "raw")
    scores = highlight[0][0]["pred_saliency_scores"]
    return dict(video=d["vid"], query=d["query"], duration=duration, best=best, ranked=ranked,
                clips=[dict(start=2.0 * i, end=2.0 * i + 2.0, score=s) for i, s in enumerate(scores)])


def show(res):
    print(f"\nquery:    {res['query']}")
    print(f"duration: {res['duration']:.1f} s")
    print(f"best:     {res['best'][0]:g} - {res['best'][1]:g} s")
    print("ranked:")
    for k, (s, e) in enumerate(res["ranked"]):
        print(f"  {k + 1}. {s:g} - {e:g} s")
    print("highlight score per 2 s clip (expected share of the clip covered by the answer):")
    for c in res["clips"]:
        print(f"  {c['start']:6.0f} - {c['end']:<6.0f} {c['score']:.3f}  "
              f"{'#' * int(round(30 * min(1.0, c['score'])))}")


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(res["ranked"])
    fig, (top, low) = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
    if res["clips"]:
        top.bar([c["start"] for c in res["clips"]], [c["score"] for c in res["clips"]], width=1.9, align="edge")
    top.set_ylabel("highlight score")
    top.set_title(res["query"])
    for k, (s, e) in enumerate(res["ranked"]):
        low.barh(k, e - s, left=s, height=0.6, color="C1" if k == 0 else "C7")
    low.set_yticks(range(n), [str(k + 1) for k in range(n)])
    low.invert_yaxis()
    low.set_ylabel("rank")
    low.set_xlabel("time (s)")
    low.set_xlim(0, max([res["duration"]] + [e for _, e in res["ranked"]]))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="TRIAD demo: one video and one query.")
    ap.add_argument("video", nargs="?", help="video file")
    ap.add_argument("query", nargs="?", help="one sentence describing the moment")
    ap.add_argument("--model", default="jinzijie-bupt/TRIAD-8B", help="Hugging Face id or local directory (Qwen3-VL)")
    ap.add_argument("--fps", type=float, default=2.0, help="frames sampled per second")
    ap.add_argument("--max-frames", type=int, default=320,
                    help="frame cap; longer videos are sampled more sparsely (320 = QVHighlights setting)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--attn", choices=["auto", "flash", "torch"], default="auto",
                    help="flash needs vLLM installed; torch is exact softmax in plain PyTorch")
    ap.add_argument("--top", type=int, default=5, help="length of the ranked list (at most 10)")
    ap.add_argument("--json", default=None, help="write the result to this file")
    ap.add_argument("--plot", default=None, help="write a figure to this file (needs matplotlib)")
    ap.add_argument("--save-maps", default=None, help="keep the three interval maps in this new or empty directory")
    ap.add_argument("--maps", default=None, help="skip the model: redo the readouts from a --save-maps directory")
    a = ap.parse_args()
    if a.maps:
        res = readouts(a.maps, a.top)
    else:
        if not a.video or a.query is None or not a.query.strip():
            ap.error("give a video and a query (or --maps DIR)")
        if not os.path.isfile(a.video):
            ap.error(f"no such video: {a.video}")
        if a.save_maps:
            if os.path.isdir(a.save_maps) and os.listdir(a.save_maps):
                ap.error(f"--save-maps {a.save_maps}: directory is not empty")
            os.makedirs(a.save_maps, exist_ok=True)
            read_video(a, a.save_maps)
            res = readouts(a.save_maps, a.top)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                read_video(a, tmp)
                res = readouts(tmp, a.top)
    show(res)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    if a.plot:
        try:
            plot(res, a.plot)
        except ImportError:
            print("matplotlib is not installed; no figure written", file=sys.stderr)


if __name__ == "__main__":
    main()
