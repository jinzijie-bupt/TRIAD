"""Read one interval map per query of a board (GPU). See docs/READOUT.md.

  python scripts/read_maps.py --model DIR --board B.jsonl --instruction "... {query} ..." --out maps/p1
  python scripts/read_maps.py --reader tree --model DIR --board B.jsonl --instruction "$P1" --out maps/p1 \\
      --extra-map maps/pset "$PSET" --extra-map maps/phd "$PHD"
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from triad.targets import clean_query  # noqa: E402

DEFAULT_INSTRUCTION = ('To accurately pinpoint the event "{query}" in the video, determine the precise time period '
                       'of the event. Provide the start and end times (in seconds) in the format "start time to end '
                       'time" within <answer> </answer> tags. Example: <answer> 12 to 18 </answer>')

# the engine core must be spawned (a forked child cannot re-init CUDA)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def load_board(path):
    items = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        if not line.strip():
            continue
        d = json.loads(line)
        gt = d.get("gt", d.get("relevant_windows"))
        items.append(dict(uid=str(d.get("uid", d.get("qid", i))), idx=i, qid=d.get("qid"), vid=d["vid"],
                          video=d.get("video", d["vid"]), query=d["query"], duration=float(d["duration"]), gt=gt))
    return items


def read_done(path):
    """uids that an earlier run has already read successfully."""
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add(r["uid"])
            except Exception:   # a line cut off by an interrupted run
                pass
    return done


def load_video(path, fps, max_frames):
    """Uniform frames at fps, at most max_frames -> (uint8 array [T, H, W, 3], metadata)."""
    import numpy as np
    from decord import VideoReader, cpu
    vr = VideoReader(path, ctx=cpu(0), num_threads=2)
    total = len(vr)
    vfps = float(vr.get_avg_fps())
    n = max(2, min(int(max_frames), int(round(total / vfps * fps))))
    n -= n % 2   # an even number of frames (temporal patch of 2)
    idx = np.linspace(0, total - 1, n).round().astype(int).tolist()
    frames = vr.get_batch(idx).asnumpy()
    return frames, dict(fps=vfps, frames_indices=idx, total_num_frames=total, video_backend="decord")


def load_frames(processor, path, a):
    """Frames and metadata within the visual-token budget (--min-tokens, --total-tokens)."""
    from triad.video import load_video_qvu, vision_factor
    return load_video_qvu(path, a.fps, vision_factor(processor), a.min_tokens, a.total_tokens, a.max_frames)


def build_request(processor, it, instruction, a):
    frames, meta = load_frames(processor, it["video"], a)
    text = chat_text(processor, instruction, clean_query(it["query"]), a)
    mmk = json.loads(a.mm_kwargs)
    return dict(prompt=text, multi_modal_data={"video": [(frames, meta)]}, mm_processor_kwargs=mmk), frames, meta


def chat_text(processor, instruction, query, a):
    content = [{"type": "video"}, {"type": "text", "text": instruction.replace("{query}", query)}]
    msgs = [{"role": "user", "content": content}]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         **json.loads(a.chat_template_kwargs))


VISION_END = "<|vision_end|>"


class TreeInputs:
    """Dataset over groups of queries on one video: decodes the video once and builds every prompt.

    The prompts of a video differ only after the vision-end token, so the ids before it are reused. This is checked on
    the first prompt; if it fails, every prompt goes through the processor.
    """

    def __init__(self, groups, need, maps, processor, a):
        self.groups, self.need, self.maps, self.processor, self.a = groups, need, maps, processor, a

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        grp = self.groups[i]
        out = dict(status="ok", items=grp)
        try:
            t0 = time.time()
            frames, meta = load_frames(self.processor, grp[0]["video"], self.a)
            out["ids"] = self.build(grp, frames, meta)
            out.update(pix=self._pix, grid=self._grid, t_prep=time.time() - t0)
        except Exception as e:
            out.update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=6))
        return out

    def build(self, grp, frames, meta):
        """Prompt ids of every (uid, map) of the group; also sets self._pix and self._grid."""
        mmk = json.loads(self.a.mm_kwargs)
        tk = self.processor.tokenizer
        ids, pix, grid, cut0, text0, ids0 = {}, None, None, None, None, None
        for it in grp:
            for m in self.need[it["uid"]]:
                text = chat_text(self.processor, self.maps[m][0], clean_query(it["query"]), self.a)
                if (pix is not None and cut0 is not None and text.count(VISION_END) == 1
                        and text.split(VISION_END)[0] == text0.split(VISION_END)[0]):
                    ids[(it["uid"], m)] = ids0[:cut0] + tk(text.split(VISION_END)[1],
                                                           add_special_tokens=False)["input_ids"]
                    continue
                hp = self.processor(text=[text], videos=[frames], video_metadata=[meta], return_tensors="pt", **mmk)
                ids[(it["uid"], m)] = hp["input_ids"][0].tolist()
                if pix is None:
                    pix, grid = hp["pixel_values_videos"], hp["video_grid_thw"]
                    text0, ids0 = text, ids[(it["uid"], m)]
                    ve = tk.convert_tokens_to_ids(VISION_END)
                    if ve in ids0 and text.count(VISION_END) == 1:
                        cut0 = max(j for j, x in enumerate(ids0) if x == ve) + 1
                    if cut0 is not None and ids0[:cut0] + tk(text.split(VISION_END)[1],
                                                             add_special_tokens=False)["input_ids"] != ids0:
                        cut0 = None
                elif hp["video_grid_thw"].tolist() != grid.tolist():
                    raise RuntimeError(f"video grid differs between texts ({grid.tolist()} vs "
                                       f"{hp['video_grid_thw'].tolist()})")
        self._pix, self._grid = pix, grid
        return ids


def _first(batch):
    return batch[0]


def tree_main(a):
    """--reader tree: several maps per query on one encoding of the video."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoProcessor
    from triad.grammar import Grammar
    from triad.enumeration import exact_map, VER
    from triad.batching import BatchCoord
    from triad.tree import read_group, run_groups, VER as TVER
    from triad.tree_engine import TreeEngine
    maps = {"map0": (a.instruction, a.out)}
    for j, (od, ins) in enumerate(a.extra_map or []):
        maps[f"map{j + 1}"] = (ins, od)
    if len({os.path.abspath(v[1]) for v in maps.values()}) != len(maps):
        raise SystemExit("two maps share an output directory")
    items = load_board(a.board)
    # shard by video (longest videos first), so that the queries of one video stay in one process
    if a.group_by_video:
        vg = {}
        for it in items:
            vg.setdefault(it["video"], []).append(it)
        vids = sorted(vg.values(), key=lambda L: (-max(x["duration"] for x in L),
                                                  min(x["idx"] for x in L)))[a.shard_index::a.num_shards]
        if a.limit:
            vids = vids[: a.limit]
        my = [it for L in vids for it in sorted(L, key=lambda x: x["idx"])]
    else:
        my = items[a.shard_index::a.num_shards]
        if a.limit:
            my = my[: a.limit]
    shard = f"{a.shard_index}of{a.num_shards}"
    preds, done = {}, {}
    for m, (_, od) in maps.items():
        os.makedirs(od, exist_ok=True)
        preds[m] = os.path.join(od, f"preds.shard{shard}.jsonl")
        done[m] = read_done(preds[m])
    need = {it["uid"]: [m for m in maps if it["uid"] not in done[m]] for it in my}
    todo = [it for it in my if need[it["uid"]]]
    groups = []
    for it in todo:
        if a.group_by_video and groups and groups[-1][-1]["video"] == it["video"] and len(groups[-1]) < a.max_group:
            groups[-1].append(it)
        else:
            groups.append([it])
    processor = AutoProcessor.from_pretrained(a.processor or a.model)
    tok = processor.tokenizer
    g = Grammar(tok)
    PREF = tok.encode(a.answer_prefix, add_special_tokens=False)
    cfg = dict(eps=a.eps, cover=a.cover, m_max=a.m_max, max_dec=a.max_dec, grid="auto", long_s=a.long_s,
               bin_from=a.bin_from, end_rep1=bool(a.end_rep1), eps_cond=a.eps_cond)
    mem = 0.45 if a.gpu_mem_util is None else a.gpu_mem_util
    tinfo = dict(reader="tree", tree=TVER, attn=a.attn, dtype=a.dtype, videos_in_flight=a.videos_in_flight,
                 group_by_video=a.group_by_video, max_group=a.max_group, max_tokens_fwd=a.max_tokens_fwd,
                 max_reqs_fwd=a.max_reqs_fwd, gpu_mem_util=mem, maps={m: v[1] for m, v in maps.items()})
    for m, (ins, od) in maps.items():
        json.dump(dict(version=VER, argv=sys.argv, grammar=g.describe(), cfg=cfg, topk=a.topk, shard=shard,
                       n_items=len(my), todo=sum(1 for it in my if m in need[it["uid"]]), instruction=ins, map=m,
                       tree=tinfo), open(os.path.join(od, f"meta.shard{shard}.json"), "w"), indent=1, default=str)
    print(f"[{VER} | {TVER}] shard {shard}: {len(my)} items, todo {len(todo)} in {len(groups)} groups, maps "
          f"{list(maps)}", flush=True)
    dtype = getattr(torch, a.dtype)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(min(1.0, mem))
        torch.backends.cuda.matmul.allow_tf32 = False
    eng = TreeEngine(a.model, device=a.device, dtype=dtype, attn=a.attn, topk=a.topk, eos=sorted(g.EOS),
                     max_tokens_fwd=a.max_tokens_fwd, max_reqs_fwd=a.max_reqs_fwd, n_open=len(PREF))
    print(f"model loaded in {eng.t_load:.1f} s (attn {a.attn})", flush=True)
    ds = TreeInputs(groups, need, maps, processor, a)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=a.num_workers, collate_fn=_first,
                    prefetch_factor=(2 if a.num_workers > 0 else None))
    coord = BatchCoord(eng)
    fouts = {m: open(preds[m], "a", encoding="utf-8") for m in maps}
    S = dict(groups=0, started=0, ok={m: 0 for m in maps}, err={m: 0 for m in maps}, selfcheck=None)
    t_start = time.time()

    def base(it, m):
        return dict(uid=it["uid"], idx=it["idx"], qid=it["qid"], vid=it["vid"], query=it["query"], gt=it["gt"],
                    duration=it["duration"], shard=shard, status="ok", map=m)

    def start_group(gx, done_cb):
        gx["_t0"] = time.time()
        S["started"] += 1
        if gx["status"] != "ok":
            done_cb({})
            return
        gid = f"g{S['started']}"
        gx["_gid"] = gid
        anchors = {key: v + PREF for key, v in gx["ids"].items()}
        dur = {it["uid"]: it["duration"] for it in gx["items"]}
        durs = {key: dur[key[0]] for key in anchors}
        pix = gx.pop("pix").to(dtype)
        t0 = time.time()
        eng.prefill(gid, anchors, pix, gx["grid"])
        gx["_t_prefill"] = time.time() - t0
        if S["selfcheck"] is None and a.selfcheck > 0:
            key0 = next(iter(anchors))
            nodes = [()] + [(d,) for d in g.DIG[1:4]] + [(g.DIG[1], g.DIG[0]), (g.DIG[1], g.DIG[0], g.TO)]
            worst, bad = eng.self_check(gid, key0, nodes[: a.selfcheck], pix, gx["grid"], tol=a.selfcheck_tol)
            S["selfcheck"] = dict(worst_top1_diff=worst, bad=bad)
            print(f"self-check vs the plain HF forward: {json.dumps(S['selfcheck'])}", flush=True)
            if bad:
                # emit() stops the reader (an error inside start_group only fails this group)
                S["selfcheck_failed"] = True
                raise RuntimeError(f"self-check failed: {bad[:3]}")
        del pix
        read_group(coord, eng, gid, anchors, None, cfg, exact_map, g, PREF, durations=durs, on_done=done_cb,
                   prefill=False)

    def emit(gx, res):
        if S.get("selfcheck_failed"):
            raise SystemExit(f"self-check against the plain HF forward failed: {S['selfcheck']['bad'][:3]}")
        if gx.get("_gid"):
            eng.release(gx["_gid"])
        S["groups"] += 1
        if isinstance(res, tuple):   # the group could not start
            res = {key: ("error", res[1], res[2]) for key in (gx.get("ids") or {})}
        t_group = time.time() - gx.get("_t0", time.time())
        for it in gx["items"]:
            for m in need[it["uid"]]:
                rec = base(it, m)
                st = res.get((it["uid"], m))
                if gx["status"] != "ok":
                    rec.update(status="error", error=gx.get("error"), traceback=gx.get("traceback"))
                elif st is None or st[0] != "ok":
                    e = st[1] if st else RuntimeError("no result")
                    rec.update(status="error", error=f"{type(e).__name__}: {e}", traceback=(st[2] if st else None))
                else:
                    rec.update(st[1])
                rec["tree"] = dict(t_group=round(t_group, 3), t_prep=gx.get("t_prep"),
                                   t_prefill=round(gx.get("_t_prefill") or 0.0, 3), group_queries=len(gx["items"]),
                                   group_maps=len(gx.get("ids") or {}))
                S["ok" if rec["status"] == "ok" else "err"][m] += 1
                fouts[m].write(json.dumps(rec, ensure_ascii=False) + "\n")
                fouts[m].flush()
        if S["groups"] % 20 == 0:
            print(f"shard {shard}: {S['groups']}/{len(groups)} groups {(time.time() - t_start) / S['groups']:.2f} "
                  f"s/group ok {S['ok']} error {S['err']} ({json.dumps(coord.stats())}; "
                  f"{json.dumps(eng.stats())})", flush=True)

    stop = (lambda: bool(a.stopfile) and os.path.exists(a.stopfile))
    run_groups(dl, a.videos_in_flight, coord, start_group, emit, stop)
    for f in fouts.values():
        f.close()
    st = dict(shard=shard, groups=S["groups"], ok=S["ok"], error=S["err"], wall_s=time.time() - t_start,
              engine=coord.stats(), tree=eng.stats(), selfcheck=S["selfcheck"],
              max_mem_gib=(torch.cuda.max_memory_allocated() / 2 ** 30 if a.device.startswith("cuda") else None))
    print(f"stats {json.dumps(st)}", flush=True)
    for m, (_, od) in maps.items():
        json.dump(st, open(os.path.join(od, f"tree.shard{shard}.json"), "w"), indent=1)
        open(os.path.join(od, f"done.shard{shard}"), "w").write(f"ok {S['ok'][m]} error {S['err'][m]}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--processor", default=None, help="default: --model")
    ap.add_argument("--board", required=True)
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=320)
    ap.add_argument("--min-tokens", type=int, default=4, help="visual tokens per frame, at least")
    ap.add_argument("--total-tokens", type=int, default=14336, help="visual tokens per video, at most")
    ap.add_argument("--mm-kwargs", default='{"do_sample_frames": false, "do_resize": false}',
                    help="JSON forwarded as mm_processor_kwargs")
    ap.add_argument("--chat-template-kwargs", default="{}", help='JSON, e.g. {"enable_thinking": false}')
    ap.add_argument("--answer-prefix", default="<answer>")
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--cover", type=float, default=0.99)
    ap.add_argument("--m-max", type=int, default=40)
    ap.add_argument("--long-s", type=float, default=300.0)
    ap.add_argument("--max-dec", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--bin-from", type=int, default=2, choices=[0, 2],
                    help="2 = below the first decimal the representative's continuation stands in for its siblings; "
                         "0 = fully exact (with --end-rep1 0)")
    ap.add_argument("--end-rep1", type=int, default=1, choices=[0, 1],
                    help="1 = ends: each first-decimal digit keeps its own mass, its continuation is the "
                         "representative's; 0 = branched")
    ap.add_argument("--eps-cond", type=float, default=0.0,
                    help="also prune end nodes with mass conditional on the start < this (0 = off)")
    ap.add_argument("--gpu-mem-util", type=float, default=None,
                    help="vllm: gpu_memory_utilization (default 0.80); tree: CUDA memory fraction of this process "
                         "(default 0.45, two processes per GPU)")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-num-seqs", type=int, default=512)
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0,
                    help="> 0: queries in flight with cross-query batching of engine calls")
    ap.add_argument("--stopfile", default=None)
    ap.add_argument("--reader", choices=["vllm", "tree"], default="vllm",
                    help="vllm: one request per node; tree: Qwen3-VL suffix decoder")
    tg = ap.add_argument_group("tree reader (--reader tree; engineering settings, the maps do not depend on them)")
    tg.add_argument("--extra-map", nargs=2, action="append", metavar=("OUT", "INSTRUCTION"), default=[],
                    help="another instruction read in the same pass (same prefill), written to OUT; repeatable")
    tg.add_argument("--group-by-video", type=int, default=0, choices=[0, 1],
                    help="1: the queries of one video share one prefill")
    tg.add_argument("--max-group", type=int, default=8, help="at most this many queries per video group")
    tg.add_argument("--videos-in-flight", type=int, default=2, help="groups enumerated in lock-step per process")
    tg.add_argument("--num-workers", type=int, default=4, help="DataLoader workers decoding videos ahead")
    tg.add_argument("--attn", choices=["flash", "torch"], default="flash",
                    help="flash: vLLM's flash-attention varlen kernel; torch: exact softmax")
    tg.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    tg.add_argument("--device", default="cuda")
    tg.add_argument("--max-tokens-fwd", type=int, default=16384)
    tg.add_argument("--max-reqs-fwd", type=int, default=2048)
    tg.add_argument("--selfcheck", type=int, default=0,
                    help="N > 0: compare N nodes of the first group with the plain HF forward")
    tg.add_argument("--selfcheck-tol", type=float, default=0.25,
                    help="|logprob diff| allowed in bfloat16 (argmax must agree)")
    a = ap.parse_args()
    if a.reader == "tree":
        return tree_main(a)
    if a.gpu_mem_util is None:
        a.gpu_mem_util = 0.80

    from triad.grammar import Grammar
    from triad.enumeration import exact_map, VER
    from triad.oracles import VLLMOracle
    items = load_board(a.board)
    my = items[a.shard_index::a.num_shards]
    if a.limit:
        my = my[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    shard = f"{a.shard_index}of{a.num_shards}"
    pred = os.path.join(a.out, f"preds.shard{shard}.jsonl")
    done = read_done(pred)
    todo = [it for it in my if it["uid"] not in done]
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.processor or a.model)
    tok = processor.tokenizer
    g = Grammar(tok)
    PREF = tok.encode(a.answer_prefix, add_special_tokens=False)   # the map is conditional on these tokens
    cfg = dict(eps=a.eps, cover=a.cover, m_max=a.m_max, max_dec=a.max_dec, grid="auto", long_s=a.long_s,
               bin_from=a.bin_from, end_rep1=bool(a.end_rep1), eps_cond=a.eps_cond)
    json.dump(dict(version=VER, argv=sys.argv, grammar=g.describe(), cfg=cfg, topk=a.topk, shard=shard,
                   n_items=len(my), todo=len(todo), instruction=a.instruction),
              open(os.path.join(a.out, f"meta.shard{shard}.json"), "w"), indent=1, default=str)
    print(f"[{VER}] shard {shard}: {len(my)} items, todo {len(todo)}", flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, tokenizer=a.processor or a.model, dtype="bfloat16", seed=a.seed,
              gpu_memory_utilization=a.gpu_mem_util, max_model_len=a.max_model_len,
              limit_mm_per_prompt={"image": 0, "video": 1}, enable_prefix_caching=True, max_num_seqs=a.max_num_seqs,
              max_num_batched_tokens=a.max_num_batched_tokens, max_logprobs=a.topk, logprobs_mode="raw_logprobs")
    sp_open = SamplingParams(max_tokens=len(PREF), temperature=0.0, logprobs=a.topk, detokenize=False,
                             skip_special_tokens=False)

    def open_prob(oo):
        """P(answer prefix | prompt) from a greedy output, or None if a token is outside the top-k."""
        lp_open, cur_ok = 0.0, True
        for j, want in enumerate(PREF):
            d = oo.logprobs[j] if j < len(oo.logprobs) else {}
            if want in d and cur_ok:
                lp_open += float(d[want].logprob)
            else:
                return None
            cur_ok = j < len(oo.token_ids) and int(oo.token_ids[j]) == want
        return float(math.exp(lp_open))

    def prepare(it):
        rec = dict(uid=it["uid"], idx=it["idx"], qid=it["qid"], vid=it["vid"], query=it["query"], gt=it["gt"],
                   duration=it["duration"], shard=shard, status="ok")
        t0 = time.time()
        r, frames, meta = build_request(processor, it, a.instruction, a)
        rec["t_prep"] = time.time() - t0
        uid_mm = "tr1:" + hashlib.sha256(json.dumps([it["vid"], list(frames.shape), meta.get("frames_indices"),
                                                       meta.get("fps")]).encode()).hexdigest()[:24]
        return rec, r, uid_mm

    def finish(rec, orc, mp, t0, oo):
        rec.update(mp)
        rec.update(anchor_len=len(orc.anchor_ids), n_requests=orc.n_req, t_map=time.time() - t0,
                   argmax=(mp["entries"][0] if mp["entries"] else None), p_open=open_prob(oo))
        return rec

    n_ok = n_err = 0
    t_start = time.time()
    with open(pred, "a", encoding="utf-8") as fout:
        def emit(rec):
            nonlocal n_ok, n_err
            if rec.get("status") == "ok":
                n_ok += 1
            else:
                n_err += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            nd = n_ok + n_err
            if nd % 20 == 0:
                print(f"shard {shard}: {nd}/{len(todo)} {(time.time() - t_start) / nd:.2f} s/query error {n_err}",
                      flush=True)

        stop = (lambda: bool(a.stopfile) and os.path.exists(a.stopfile))
        if a.batch <= 0:
            for it in todo:
                if stop():
                    print("stop file seen; stopping between queries", flush=True)
                    break
                rec = dict(uid=it["uid"], idx=it["idx"], qid=it["qid"], vid=it["vid"], query=it["query"], gt=it["gt"],
                           duration=it["duration"])
                try:
                    rec, r, uid_mm = prepare(it)
                    orc = VLLMOracle(llm, r["prompt"] + a.answer_prefix, tok, mm_data=r["multi_modal_data"],
                                     mm_uuid=uid_mm, mm_kwargs=r["mm_processor_kwargs"], topk=a.topk, check_ids=True)
                    t0 = time.time()
                    mp = exact_map(orc, g, it["duration"], cfg)
                    ro = dict(orc._req(()))
                    ro["prompt"] = r["prompt"]
                    oo = llm.generate([ro], sampling_params=sp_open, use_tqdm=False)[0].outputs[0]
                    emit(finish(rec, orc, mp, t0, oo))
                except Exception as e:
                    rec.update(status="error", error=f"{type(e).__name__}: {e}",
                               traceback=traceback.format_exc(limit=6))
                    emit(rec)
        else:
            from triad.batching import BatchCoord, BatchedOracle, run_batched
            coord = BatchCoord(llm)

            def process(it):
                rec, r, uid_mm = prepare(it)
                orc = BatchedOracle(coord, r["prompt"] + a.answer_prefix, tok, mm_data=r["multi_modal_data"],
                                    mm_uuid=uid_mm, mm_kwargs=r["mm_processor_kwargs"], topk=a.topk, check_ids=True)
                t0 = time.time()
                mp = exact_map(orc, g, it["duration"], cfg)
                ro = dict(orc._req(()))
                ro["prompt"] = r["prompt"]
                oo = coord.submit(lambda: [ro], sp_open)[0].outputs[0]
                return finish(rec, orc, mp, t0, oo)

            def on_done(ok, it, res, tb):
                if ok:
                    emit(res)
                else:
                    emit(dict(uid=it["uid"], idx=it["idx"], qid=it["qid"], vid=it["vid"], query=it["query"],
                              gt=it["gt"], duration=it["duration"], status="error",
                              error=f"{type(res).__name__}: {res}", traceback=tb))
            run_batched(todo, a.batch, coord, process, on_done, stop=stop)
    open(os.path.join(a.out, f"done.shard{shard}"), "w").write(f"ok {n_ok} error {n_err}\n")


if __name__ == "__main__":
    main()
