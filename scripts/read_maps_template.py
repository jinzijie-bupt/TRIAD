"""Read maps of a model with another answer format, such as TimeLens-8B (GPU, vLLM). See docs/READOUT.md.

  python scripts/read_maps_template.py --preset timelens8b --model TencentARC/TimeLens-8B --board B.jsonl --out maps/tl8
  python scripts/read_maps_template.py --model DIR --board B.jsonl --instruction "... {query} ..." --anchor greedy \\
      --parser last_to_and --default-prefix $'<answer>\\n' --out DIR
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
sys.path.insert(0, HERE)
import read_maps as RM  # noqa: E402
from triad.video import load_video_qvu, vision_factor  # noqa: E402

PRESETS = {
    "timelens8b": dict(instruction="TIMELENS", clean_query="timelens", anchor="fixed", prefix="The event happens in ",
                       sep=" - ", end=" seconds", free_end=0, parser="template", frames="qwen_vl_utils", fps=2.0,
                       max_frames=None, min_tokens=64, total_tokens=14336, end_rep1=0, greedy=1, greedy_max_new=512),
    }


# ---- main
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--processor", default=None, help="default: --model")
    ap.add_argument("--board", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--instruction", default=None,
                    help='text with {query}; "TIMELENS" = the TimeLens grounding prompt')
    ap.add_argument("--clean-query", choices=["none", "timelens"], default=None)
    ap.add_argument("--anchor", choices=["fixed", "greedy"], default=None)
    ap.add_argument("--prefix", default=None, help="fixed anchor: answer text before S")
    ap.add_argument("--sep", default=None, help='fixed anchor: separator, one token + " " (default " to ")')
    ap.add_argument("--end", default=None, help="fixed anchor: end text after E (fixed end)")
    ap.add_argument("--free-end", type=int, choices=[0, 1], default=None,
                    help="1: E ends at any non-number token (greedy anchor: always)")
    ap.add_argument("--parser", choices=["template", "pair", "last_to_and", "timelens_official"], default=None,
                    help="parser of the greedy answer (default: template for --anchor fixed, last_to_and for "
                         "--anchor greedy)")
    ap.add_argument("--default-prefix", default=None,
                    help="greedy anchor: prefix when no pair is located (default: --prefix or '')")
    ap.add_argument("--default-sep", default=" to ")
    ap.add_argument("--greedy", type=int, choices=[0, 1], default=None,
                    help="fixed anchor: also store one greedy decode per query")
    ap.add_argument("--greedy-max-new", type=int, default=None)
    ap.add_argument("--greedy-skip-special", type=int, choices=[0, 1], default=1)
    ap.add_argument("--frames", choices=["uniform", "qwen_vl_utils"], default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="0 = no cap")
    ap.add_argument("--min-tokens", type=float, default=None)
    ap.add_argument("--total-tokens", type=float, default=None)
    ap.add_argument("--mm-kwargs", default=None,
                    help="JSON mm_processor_kwargs (default: do_sample_frames false, + do_resize false with "
                         "--frames qwen_vl_utils)")
    ap.add_argument("--chat-template-kwargs", default="{}")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--cover", type=float, default=0.99)
    ap.add_argument("--m-max", type=int, default=40)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--long-s", type=float, default=300.0)
    ap.add_argument("--max-dec", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--bin-from", type=int, default=2, choices=[0, 2])
    ap.add_argument("--end-rep1", type=int, default=None, choices=[0, 1])
    ap.add_argument("--eps-cond", type=float, default=0.0)
    ap.add_argument("--gpu-mem-util", type=float, default=0.80)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-num-seqs", type=int, default=512)
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify-ids", type=int, default=3)
    ap.add_argument("--stopfile", default=None)
    a = ap.parse_args()
    base = dict(instruction=RM.DEFAULT_INSTRUCTION, clean_query="none", anchor="fixed", prefix="", sep=" to ",
                end=None, free_end=0, parser=None, frames="uniform", fps=2.0, max_frames=320, min_tokens=None,
                total_tokens=None, end_rep1=0, greedy=1, greedy_max_new=512)
    base.update(PRESETS.get(a.preset) or {})
    for k, v in base.items():
        if getattr(a, k) is None and not (k == "max_frames" and a.preset and "max_frames" in PRESETS[a.preset]):
            setattr(a, k, v)
    if a.max_frames == 0:
        a.max_frames = None   # no cap (qwen_vl_utils: min(768, total frames))
    if a.instruction == "TIMELENS":
        from triad.template import TIMELENS_PROMPT
        a.instruction = TIMELENS_PROMPT
    if a.anchor == "greedy":
        a.free_end, a.greedy = 1, 1
    if a.parser is None:
        a.parser = "template" if a.anchor == "fixed" else "last_to_and"
    if a.anchor == "greedy" and a.parser == "template":
        raise SystemExit("--parser template needs the fixed prefix of --anchor fixed; use pair or last_to_and with "
                         "--anchor greedy")
    if a.anchor == "fixed" and not a.free_end and a.end is None:
        raise SystemExit("fixed anchor: give --end (fixed end) or --free-end 1")
    if a.frames == "qwen_vl_utils" and (a.min_tokens is None or a.total_tokens is None):
        raise SystemExit("--frames qwen_vl_utils needs --min-tokens and --total-tokens")
    if a.mm_kwargs is None:
        a.mm_kwargs = json.dumps(dict(do_sample_frames=False,
                                      **({"do_resize": False} if a.frames == "qwen_vl_utils" else {})))
    return a


def main():
    a = parse_args()
    from triad.template import (TemplateGrammar, template_map, greedy_anchor, rank_in_map, make_locator, SEPS,
                                clean_query_timelens, VER as TVER)
    from triad.enumeration import VER
    from triad.oracles import VLLMOracle
    items = RM.load_board(a.board)
    my = items[a.shard_index::a.num_shards]
    if a.limit:
        my = my[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    shard = f"{a.shard_index}of{a.num_shards}"
    pred = os.path.join(a.out, f"preds.shard{shard}.jsonl")
    done = RM.read_done(pred)
    todo = [it for it in my if it["uid"] not in done]
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.processor or a.model)
    tok = processor.tokenizer
    locate = make_locator(a.parser, a.prefix or "", a.sep, None if a.free_end else a.end)
    if a.anchor == "greedy":
        dpre = a.default_prefix if a.default_prefix is not None else (a.prefix or "")
        checks = ["<answer>\n", "<answer>\nThe event happens in ", "The event happens in ", "x ", dpre]
        G = {sep: TemplateGrammar(tok, "", sep, None, check_prefixes=checks)
             for sep in dict.fromkeys(list(SEPS) + [a.default_sep])}
        gdesc = {k: v.describe() for k, v in G.items()}
    else:
        g_fixed = TemplateGrammar(tok, a.prefix, a.sep, None if a.free_end else a.end)
        gdesc = g_fixed.describe()
    factor = vision_factor(processor) if a.frames == "qwen_vl_utils" else None
    cfg = dict(eps=a.eps, cover=a.cover, m_max=a.m_max, max_dec=a.max_dec, grid="auto", long_s=a.long_s,
               bin_from=a.bin_from, end_rep1=bool(a.end_rep1), eps_cond=a.eps_cond)
    meta = dict(version=VER, template=TVER, argv=sys.argv, grammar=gdesc, cfg=cfg, topk=a.topk, shard=shard,
                n_items=len(my), todo=len(todo), instruction=a.instruction, clean_query=a.clean_query,
                anchor=a.anchor, parser=a.parser, frames=a.frames, fps=a.fps, max_frames=a.max_frames,
                min_tokens=a.min_tokens, total_tokens=a.total_tokens, factor=factor,
                mm_kwargs=json.loads(a.mm_kwargs), greedy=dict(on=bool(a.greedy), temperature=0.0,
                                                               max_tokens=a.greedy_max_new,
                                                               skip_special_tokens=bool(a.greedy_skip_special)))
    json.dump(meta, open(os.path.join(a.out, f"meta.shard{shard}.json"), "w"), indent=1, default=str)
    print(f"[{VER} | {TVER}] shard {shard}: {len(my)} items, todo {len(todo)}; anchor {a.anchor}, frames {a.frames}",
          flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, tokenizer=a.processor or a.model, dtype="bfloat16", seed=a.seed,
              gpu_memory_utilization=a.gpu_mem_util, max_model_len=a.max_model_len,
              limit_mm_per_prompt={"image": 0, "video": 1}, enable_prefix_caching=True, max_num_seqs=a.max_num_seqs,
              max_num_batched_tokens=a.max_num_batched_tokens, max_logprobs=a.topk, logprobs_mode="raw_logprobs")
    sp_greedy = SamplingParams(max_tokens=a.greedy_max_new, temperature=0.0, detokenize=True,
                               skip_special_tokens=bool(a.greedy_skip_special))
    mmk = json.loads(a.mm_kwargs)

    def request(it):
        q = clean_query_timelens(it["query"]) if a.clean_query == "timelens" else it["query"]
        if a.frames == "qwen_vl_utils":
            frames, vmeta = load_video_qvu(it["video"], a.fps, factor, a.min_tokens, a.total_tokens, a.max_frames)
            shape = list(frames.shape)
        else:
            frames, vmeta = RM.load_video(it["video"], a.fps, a.max_frames)
            shape = list(frames.shape)
        text = RM.chat_text(processor, a.instruction, q, a)
        uid_mm = "tpl:" + hashlib.sha256(json.dumps([it["vid"], shape, vmeta.get("frames_indices"),
                                                     vmeta.get("fps")]).encode()).hexdigest()[:24]
        return text, frames, vmeta, uid_mm

    def p_open_of(ro, pids, anchor_ids):
        at = anchor_ids[len(pids):] if anchor_ids[:len(pids)] == pids else None
        if at is None:
            return None
        if not at:
            return 1.0
        so = SamplingParams(max_tokens=len(at), temperature=0.0, logprobs=a.topk, detokenize=False,
                            skip_special_tokens=False)
        oo = llm.generate([ro], sampling_params=so, use_tqdm=False)[0].outputs[0]
        lp, cur_ok = 0.0, True
        for j, want in enumerate(at):
            d = oo.logprobs[j] if j < len(oo.logprobs) else {}
            if want in d and cur_ok:
                lp += float(d[want].logprob)
            else:
                return None
            cur_ok = j < len(oo.token_ids) and int(oo.token_ids[j]) == want
        return float(math.exp(lp))

    n_ok = n_err = n_ver = 0
    t_start = time.time()
    with open(pred, "a", encoding="utf-8") as fout:
        for it in todo:
            if a.stopfile and os.path.exists(a.stopfile):
                print("stop file seen; stopping between queries", flush=True)
                break
            rec = dict(uid=it["uid"], idx=it["idx"], qid=it["qid"], vid=it["vid"], query=it["query"], gt=it["gt"],
                       duration=it["duration"], shard=shard, status="ok")
            try:
                t0 = time.time()
                text, frames, vmeta, uid_mm = request(it)
                rec["t_prep"] = time.time() - t0
                mm = {"video": [(frames, vmeta)]}
                ro = {"prompt": text, "multi_modal_data": mm, "multi_modal_uuids": {"video": [uid_mm]},
                      "mm_processor_kwargs": mmk}
                go = pids = None
                # The first request computes the KV cache of the prompt and later ones reuse it, so the order changes
                # the map within bf16 rounding. With a fixed anchor the order is map, prefix probability, greedy answer,
                # as in the paper; the greedy anchor has to decode first.
                if a.greedy and a.anchor == "greedy":
                    t0 = time.time()
                    gout = llm.generate([ro], sampling_params=sp_greedy, use_tqdm=False)[0]
                    go, pids = gout.outputs[0], list(gout.prompt_token_ids)
                    rec.update(greedy_text=go.text, greedy_n_tok=len(go.token_ids), t_greedy=time.time() - t0)
                if a.anchor == "greedy":
                    an = greedy_anchor(tok, G, go.text, list(go.token_ids), locate, dpre, a.default_sep)
                    g = G[an["sep"]]
                    atext = an["prefix"]
                    rec.update(anchor_kind=an["kind"], anchor_text=atext, anchor_sep=an["sep"],
                               anchor_n_greedy_tok=an["n_greedy_tok"], greedy_ans_in_grammar=an["ans_in_grammar"],
                               greedy_pred=an["greedy_pred"])
                else:
                    g, atext = g_fixed, a.prefix
                    rec.update(anchor_kind="fixed", anchor_text=atext, anchor_sep=a.sep)
                orc = VLLMOracle(llm, text + atext, tok, mm_data=mm, mm_uuid=uid_mm, mm_kwargs=mmk, topk=a.topk,
                                 check_ids=True)
                t0 = time.time()
                mp = template_map(orc, g, it["duration"], cfg)
                rec.update(mp)
                rec.update(anchor_len=len(orc.anchor_ids), n_requests=orc.n_req, t_map=time.time() - t0,
                           argmax=(mp["entries"][0] if mp["entries"] else None), template=g.describe())
                if pids is None:
                    o1 = llm.generate([ro], sampling_params=SamplingParams(max_tokens=1, temperature=0.0,
                                                                           detokenize=False), use_tqdm=False)[0]
                    pids = list(o1.prompt_token_ids)
                if a.anchor == "greedy":
                    j = rec["anchor_n_greedy_tok"]
                    rec["anchor_eq_greedy_ids"] = None if j is None else (orc.anchor_ids == pids
                                                                          + list(go.token_ids[:j]))
                rec["p_open"] = p_open_of(ro, pids, orc.anchor_ids)
                # see the note on the request order above
                if a.greedy and a.anchor == "fixed":
                    t0 = time.time()
                    go = llm.generate([ro], sampling_params=sp_greedy, use_tqdm=False)[0].outputs[0]
                    gp, _ = locate(go.text)
                    rec.update(greedy_text=go.text, greedy_n_tok=len(go.token_ids), t_greedy=time.time() - t0,
                               greedy_pred=gp, greedy_prefix_ok=go.text.startswith(atext))
                gpd = rec.get("greedy_pred")
                if gpd:
                    rec["greedy_rank"] = rank_in_map(mp["entries"], gpd[0], gpd[1])
                    rec["greedy_rank_bin"] = rank_in_map(mp["entries"], gpd[0], gpd[1], binned=True)
                elif a.greedy:
                    rec["greedy_rank"] = rec["greedy_rank_bin"] = None
                if n_ver < a.verify_ids:   # vLLM anchor ids == HF processor ids of the same text and frames
                    hid = processor(text=[text + atext], videos=[frames], video_metadata=[vmeta], return_tensors="pt",
                                    **mmk)["input_ids"][0].tolist()
                    rec["verify_ids"] = dict(equal=(hid == orc.anchor_ids), n_hf=len(hid), n_vllm=len(orc.anchor_ids))
                    n_ver += 1
                    if hid != orc.anchor_ids:
                        raise SystemExit(f"vLLM anchor ids differ from the HF processor ids on {it['uid']}: "
                                         "refusing to continue")
                n_ok += 1
            except SystemExit:
                raise
            except Exception as e:
                rec.update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=6))
                n_err += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            nd = n_ok + n_err
            if nd % 20 == 0:
                print(f"shard {shard}: {nd}/{len(todo)} {(time.time() - t_start) / nd:.2f} s/query error {n_err}",
                      flush=True)
            if nd == 20 and n_err == 20:
                raise SystemExit("first 20 queries all error")
    open(os.path.join(a.out, f"done.shard{shard}"), "w").write(f"ok {n_ok} error {n_err}\n")


if __name__ == "__main__":
    main()
