"""Greedy decoding and Recall@1 (ActivityNet Captions in Table 2, and Table S22).

  python scripts/eval_greedy.py run   --model DIR --board B.jsonl --video-root DIR --out DIR
  python scripts/eval_greedy.py score --preds "DIR/preds.shard*.jsonl" --board B.jsonl
  python scripts/eval_greedy.py check --preds "DIR/preds.shard*.jsonl"   (frame plan from the logged video sizes)
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

# ---- settings
PRESETS = {
    "anet": dict(fps=2.0, max_frames=768, total_tokens=14336, min_tokens=4, max_new_tokens=512),
    "charades": dict(fps=4.0, max_frames=160, total_tokens=14336, min_tokens=4, max_new_tokens=512),
}
MAX_PIXELS_PER_FRAME = 786432   # as in OraRL's evaluation
FACTOR = 32   # Qwen3-VL: patch 16 x spatial merge 2
FRAME_FACTOR = 2
VIDEO_MAX_TOKEN_NUM = 768
FPS_MIN_FRAMES = 4
FPS_MAX_FRAMES = 768
MAX_RATIO = 200
THRESHOLDS = (0.3, 0.5, 0.7)

PROMPT = ('To accurately pinpoint the event "{query}" in the video, determine the precise time period of the event. '
          'Provide the start and end times (in seconds) in the format "start time to end time" within <answer> '
          '</answer> tags. Example: <answer> 12 to 18 </answer>')


# ---- prompt
def clean_query(q):
    return re.sub(r"\s+", " ", str(q)).strip().strip(".").strip()


def build_prompt(query):
    return PROMPT.replace("{query}", clean_query(query))


# ---- frame arithmetic
def round_by_factor(n, f):
    return round(n / f) * f


def ceil_by_factor(n, f):
    return math.ceil(n / f) * f


def floor_by_factor(n, f):
    return math.floor(n / f) * f


def smart_resize(height, width, factor, min_pixels, max_pixels):
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError("aspect ratio > %d" % MAX_RATIO)
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def smart_nframes(total_frames, video_fps, fps, max_frames=None):
    min_frames = ceil_by_factor(FPS_MIN_FRAMES, FRAME_FACTOR)
    max_frames = floor_by_factor(max_frames if max_frames is not None else min(FPS_MAX_FRAMES, total_frames),
                                 FRAME_FACTOR)
    n = total_frames / video_fps * fps
    n = min(min(max(n, min_frames), max_frames), total_frames)
    n = floor_by_factor(n, FRAME_FACTOR)
    if not (FRAME_FACTOR <= n <= total_frames):
        raise ValueError("nframes %s outside [%d, %d]" % (n, FRAME_FACTOR, total_frames))
    return int(n)


def frame_max_pixels(nframes, min_pixels, total_pixels):
    mp = max(min(VIDEO_MAX_TOKEN_NUM * FACTOR * FACTOR, total_pixels / nframes * FRAME_FACTOR),
             int(min_pixels * 1.05))
    return min(MAX_PIXELS_PER_FRAME, mp)


def frame_plan(total_frames, video_fps, height, width, cfg):
    """(number of frames, resized (h, w), pixel cap per frame, sampled fps) of one video."""
    min_pixels = int(cfg["min_tokens"] * FACTOR * FACTOR)
    total_pixels = int(cfg["total_tokens"] * FACTOR * FACTOR)
    n = smart_nframes(total_frames, video_fps, cfg["fps"], cfg["max_frames"])
    mp = frame_max_pixels(n, min_pixels, total_pixels)
    hw = smart_resize(height, width, FACTOR, min_pixels, mp)
    return n, hw, mp, n / max(total_frames, 1e-6) * video_fps


# ---- video
def _open_decord(path):
    import decord
    vr = decord.VideoReader(path)
    return len(vr), float(vr.get_avg_fps()), (lambda idx: vr.get_batch(idx).asnumpy()), "decord"


def _open_pyav(path):
    import av
    import numpy as np
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else float(s.guessed_rate or 25)
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return len(frames), fps, (lambda idx: np.stack([frames[i] for i in idx], 0)), "pyav"


def load_video(path, cfg, decoder="decord"):
    """-> (float frames [T, 3, H, W] in 0..255, metadata for the processor, log record)."""
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
    total, vfps, get, backend = (_open_decord if decoder == "decord" else _open_pyav)(path)
    n = smart_nframes(total, vfps, cfg["fps"], cfg["max_frames"])
    idx = torch.linspace(0, total - 1, n).round().long().tolist()
    video = torch.from_numpy(get(idx)).permute(0, 3, 1, 2)
    _, _, h, w = video.shape
    n2, (rh, rw), mp, sfps = frame_plan(total, vfps, h, w, cfg)
    assert n2 == n
    video = TF.resize(video, [rh, rw], interpolation=InterpolationMode.BICUBIC, antialias=True)
    meta = dict(fps=vfps, frames_indices=list(idx), total_num_frames=total, video_backend=backend)
    info = dict(decoder=backend, src_total_frames=total, src_fps=vfps, src_hw=[h, w], nframes=n, resized_hw=[rh, rw],
                sample_fps=sfps, frame_max_pixels=mp)
    return video.float(), meta, info


# ---- parsing and scoring
_ANSWER_BLOCK = re.compile(r"<answer>\s*(.*?)\s*</answer>")
_CLOCK = re.compile(r"\b(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?|\d{1,2}:\d{2}(?:\.\d+)?)\b")
_RANGES = (r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)", r"(\d+\.?\d*)\s+to\s+(\d+\.?\d*)")
_NUM = re.compile(r"\b(\d+\.\d+|\d+)\b")


def truncate_after_first_answer(text):
    end = text.find("</answer>")
    return text if end < 0 else text[: end + len("</answer>")]


def extract_time(paragraph):
    """All (start, end) pairs of an answer. Clock times first, then "a - b", "a to b", then any two numbers."""
    p = paragraph.lower()
    blocks = _ANSWER_BLOCK.findall(p)
    if blocks:
        p = blocks[-1]
    else:
        k = p.rfind("<answer>")
        if k >= 0:
            p = p[k + len("<answer>"):]
    out = []
    clocks = re.findall(_CLOCK, p)
    clocks = clocks[: len(clocks) // 2 * 2]
    if clocks:
        sec = []
        for t in clocks:
            parts = t.split(":")
            if len(parts) == 3:
                sec.append(float(int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])))
            else:
                sec.append(float(int(parts[0]) * 60 + float(parts[1])))
        out = [(sec[i], sec[i + 1]) for i in range(0, len(sec), 2)]
    if not out:
        for pat in _RANGES:
            m = re.findall(pat, p)
            if m:
                out = [(float(s), float(e)) for s, e in m]
                break
    if not out:
        nums = re.findall(_NUM, p)
        nums = nums[: len(nums) // 2 * 2]
        out = [(float(nums[i]), float(nums[i + 1])) for i in range(0, len(nums), 2)]
    return out


def iou(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    span = max(a[1], b[1]) - min(a[0], b[0])
    return max(hi - lo, 0) / span if span > 0 else 0.0


def score_answer(text, gt_windows, duration):
    """Score the first pair, rounded to whole seconds, against the first annotated window.

    An answer without a time scores 0. The IoU is rounded to 4 decimals as in OraRL's evaluation.
    """
    ts = extract_time(truncate_after_first_answer(text))
    parsed = bool(ts)
    n_spans = len(ts)
    if not ts:
        ts = [(duration + 10, duration + 20)]
    ts = [(round(s), round(e)) for s, e in ts]
    pred = ts[0]
    raw = iou(gt_windows[0], pred)
    off = round(raw, 4)
    return dict(pred=[pred[0], pred[1]], parse_ok=parsed, iou=(off if parsed else 0.0), iou_raw=raw,
                n_pred_spans=(n_spans if parsed else 0))


def metrics(ious, n_total):
    out = {"R1@%s" % t: 100.0 * sum(v >= t for v in ious) / n_total for t in THRESHOLDS}
    out["mIoU"] = 100.0 * sum(ious) / n_total
    out["n"] = n_total
    return out


# ---- io
def read_jsonl(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f, encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def load_board(path):
    with open(path, encoding="utf-8") as f:
        B = [json.loads(line) for line in f if line.strip()]
    for b in B:
        b["qid"] = int(b["qid"])
        b["gt"] = [[float(s), float(e)] for s, e in b["relevant_windows"]]
        b["duration"] = float(b["duration"])
    return B


def evaluate(board, preds):
    """Metrics over the whole board; queries without an answer score 0."""
    P = {}
    for r in preds:
        P.setdefault(int(r["qid"] if "qid" in r else r["idx"]), r)
    ious, per_q = [], []
    for b in board:
        r = P.get(b["qid"])
        if r is None or r.get("status", "ok") != "ok":
            ious.append(0.0)
            per_q.append(dict(qid=b["qid"], status="missing"))
            continue
        s = score_answer(r["text"], b["gt"], b["duration"])
        ious.append(s["iou"])
        per_q.append(dict(qid=b["qid"], **s))
    return metrics(ious, len(board)), per_q


# ---- run (GPU)
def run(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    cfg = dict(PRESETS[args.preset])
    board = load_board(args.board)
    board = [b for i, b in enumerate(board) if i % args.num_shards == args.shard_index]
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "preds.shard%dof%d.jsonl" % (args.shard_index, args.num_shards))
    done = {int(r["qid"]) for r in read_jsonl(out_path)} if os.path.exists(out_path) else set()
    processor = AutoProcessor.from_pretrained(args.processor or args.model)
    tok = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
                                                        attn_implementation=args.attn, device_map=args.device).eval()
    eos = set()
    e = getattr(model.generation_config, "eos_token_id", None)
    for x in (e if isinstance(e, (list, tuple)) else [e]):
        if x is not None:
            eos.add(int(x))
    if tok.eos_token_id is not None:
        eos.add(int(tok.eos_token_id))
    eos.add(tok.convert_tokens_to_ids("<|im_end|>"))
    gen = dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
               max_new_tokens=cfg["max_new_tokens"], eos_token_id=sorted(eos),
               pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else sorted(eos)[0])
    with open(out_path, "a", encoding="utf-8") as fo:
        for b in board:
            if b["qid"] in done:
                continue
            path = os.path.join(args.video_root, b.get("video") or (b["vid"] + ".mp4"))
            rec = dict(qid=b["qid"], vid=b["vid"], query=b["query"], gt=b["gt"], duration=b["duration"])
            t0 = time.time()
            try:
                try:
                    video, meta, info = load_video(path, cfg, "decord")
                except Exception:
                    video, meta, info = load_video(path, cfg, "pyav")
                prompt = build_prompt(b["query"])
                msgs = [{"role": "user", "content": [{"type": "video", "video": path},
                                                     {"type": "text", "text": prompt}]}]
                text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
                text = text.replace("<|vision_start|><|video_pad|><|vision_end|>", "<|video_pad|>")
                inputs = processor(text=[text], videos=[video], video_metadata=[meta], do_resize=False,
                                   do_sample_frames=False, return_tensors="pt")
                inputs = {k: v for k, v in inputs.items() if torch.is_tensor(v)}
                if "pixel_values_videos" in inputs:
                    inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(torch.bfloat16)
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                n_in = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    out = model.generate(**inputs, **gen)
                ids = out[0, n_in:].tolist()
                answer = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                rec.update(status="ok", prompt=prompt, text=answer, video_info=info, n_out_tokens=len(ids),
                           truncated=len(ids) >= cfg["max_new_tokens"] and ids[-1] not in eos)
                rec.update(score_answer(answer, b["gt"], b["duration"]))
            except Exception as ex:  # one failed video does not stop the run; it scores 0
                rec.update(status="error", error="%s: %s" % (type(ex).__name__, ex))
            rec["t"] = time.time() - t0
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()


# ---- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--processor", default=None)
    r.add_argument("--board", required=True)
    r.add_argument("--video-root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--preset", default="anet", choices=sorted(PRESETS))
    r.add_argument("--shard-index", type=int, default=0)
    r.add_argument("--num-shards", type=int, default=1)
    r.add_argument("--attn", default="flash_attention_2")
    r.add_argument("--device", default="cuda:0")
    s = sp.add_parser("score")
    s.add_argument("--preds", required=True)
    s.add_argument("--board", required=True)
    s.add_argument("--per-query", default=None)
    c = sp.add_parser("check")
    c.add_argument("--preds", required=True)
    c.add_argument("--preset", default="anet", choices=sorted(PRESETS))
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "score":
        m, per_q = evaluate(load_board(a.board), read_jsonl(a.preds))
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()}))
        if a.per_query:
            with open(a.per_query, "w", encoding="utf-8") as f:
                for x in per_q:
                    f.write(json.dumps(x) + "\n")
    else:
        cfg = PRESETS[a.preset]
        bad = 0
        rows = read_jsonl(a.preds)
        for x in rows:
            v = x["video_info"]
            n, hw, mp, sf = frame_plan(v["src_total_frames"], v["src_fps"], v["src_hw"][0], v["src_hw"][1], cfg)
            if n != v["nframes"] or list(hw) != list(v["resized_hw"]) or abs(mp - v["frame_max_pixels"]) > 1e-6:
                bad += 1
        print(json.dumps(dict(rows=len(rows), mismatches=bad)))
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
