"""Pure functions of the SFT stages (CPU-testable): configuration, schedule, targets, tensors, row weights, metrics.

The SFT stages reuse the RL actor of OraRL. For each row the target text is the oracle answer that the RL stage
injects (orarl.rewards:build_oracle_response_from_ground_truth) followed by <|im_end|>. The training tensors are
prompt (left padded, as RLHFDataset builds it) + target (right padded); response_mask covers the target tokens;
advantages = w_row * response_mask; meta_info.skip_old_log_probs = True makes old_log_probs = log_probs.detach(), so the
probability ratio is 1. The actor's policy loss -A * ratio then has the gradient -w_row * grad log p, and the token-mode
loss weight of the actor divides by the number of target tokens in the global batch:
    loss = sum_rows w_row * sum_tokens(-log p) / (target tokens in the global batch)
This is token-averaged cross entropy for w_row = 1 (first SFT stage) and the soft-target loss of the paper with the
per-row weights of the soft-target data (second SFT stage). With ratio 1 and A >= 0 no PPO clipping branch is active.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from typing import Any, Callable, Mapping, Optional, Sequence

# non-text side columns that never go into the reward input
EXCLUDE_EXTRA_KEYS = frozenset(
    {"ground_truth", "multi_modal_data", "raw_prompt_ids", "input_ids", "attention_mask", "position_ids", "uid"}
)
# keys of the reward input besides response / ground truth (as verl/workers/reward/function.py builds it)
_REWARD_SIDE_KEYS = ("segmentation_output", "fps", "video_second", "resolution", "path", "data_source", "meta")


# ---- configuration
@dataclasses.dataclass
class SFTConfig:
    out_dir: str = ""                 # output directory; must not hold a run unless resume=true
    run_name: str = ""
    epochs: float = 1.0
    max_steps: int = -1               # > 0 overrides the step count computed from epochs (smoke tests)
    global_batch: int = 128           # rows per optimizer step
    loader_batch: int = 16            # rows per DataLoader batch; global_batch / loader_batch batches per step
    lr: float = 1e-5
    warmup_ratio: float = 0.03
    min_lr_ratio: float = 0.0
    save_every_epoch: float = 0.0     # extra exports every this many epochs (0 = only the last step)
    resume_every: int = 100           # full checkpoint (model, optimizer, data position) every N steps; 0 = none
    eos_token: str = "<|im_end|>"
    eos_token_id: int = 151645        # expected id; the run stops if the tokenizer disagrees
    check_targets: bool = True        # score every target with the reward; format must be 1 and IoU >= min_iou
    min_iou: float = 0.999999
    resp_pad_multiple: int = 16
    max_response_length: int = 1024
    uid_by_video: bool = True         # rows of the same decoded video share a uid
    seed: int = 1001
    resume: bool = False
    nan_patience: int = 2             # stop after N consecutive steps with a non-finite loss or gradient norm
    row_weights: bool = False         # soft-target SFT: per-row loss weights from the mt_w column of the data
    dry_run: bool = False             # CPU check of targets, weights and schedule; no Ray, no GPU, no output dir

    def validate(self) -> "SFTConfig":
        if not self.out_dir:
            raise ValueError("sft.out_dir is required")
        if self.global_batch <= 0 or self.loader_batch <= 0 or self.global_batch % self.loader_batch:
            raise ValueError(f"sft.global_batch={self.global_batch} must be a multiple of "
                             f"sft.loader_batch={self.loader_batch}")
        if not (self.epochs > 0 or self.max_steps > 0):
            raise ValueError("sft.epochs or sft.max_steps must be > 0")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("sft.warmup_ratio must be in [0, 1)")
        if self.save_every_epoch < 0:
            raise ValueError("sft.save_every_epoch must be >= 0")
        return self


def _coerce(field: dataclasses.Field, value: Any) -> Any:
    t = field.type if isinstance(field.type, str) else getattr(field.type, "__name__", str(field.type))
    if t == "bool":
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("1", "true", "yes", "on"):
                return True
            if v in ("0", "false", "no", "off", ""):
                return False
            raise ValueError(f"sft.{field.name}: not a boolean: {value!r}")
        return bool(value)
    if t == "int":
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"sft.{field.name}: must be an integer, got {value!r}")
        return int(value)
    if t == "float":
        return float(value)
    return "" if value is None else str(value)


def parse_sft_config(raw: Optional[Mapping[str, Any]]) -> SFTConfig:
    """sft.* overrides -> SFTConfig; unknown keys raise."""
    raw = dict(raw or {})
    fields = {f.name: f for f in dataclasses.fields(SFTConfig)}
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ValueError(f"unknown sft.* keys: {unknown}; known: {sorted(fields)}")
    return SFTConfig(**{k: _coerce(fields[k], v) for k, v in raw.items()}).validate()


@dataclasses.dataclass
class Schedule:
    n_rows: int
    steps_per_epoch: int
    total_steps: int
    warmup_steps: int
    export_steps: list
    resume_steps: list


def plan_schedule(n_rows: int, cfg: SFTConfig) -> Schedule:
    """steps = floor(epochs * rows / global_batch); warmup = int(warmup_ratio * steps), as in the trainer."""
    spe = n_rows // cfg.global_batch
    if spe <= 0:
        raise ValueError(f"{n_rows} training rows < global batch {cfg.global_batch}")
    total = cfg.max_steps if cfg.max_steps > 0 else int(math.floor(cfg.epochs * n_rows / cfg.global_batch))
    if total <= 0:
        raise ValueError("zero training steps")
    exp = set()
    if cfg.save_every_epoch > 0:
        k = 1
        while True:
            s = int(round(k * cfg.save_every_epoch * spe))
            if s > total:
                break
            if s >= 1:
                exp.add(s)
            k += 1
    exp.add(total)
    res = [s for s in range(cfg.resume_every, total, cfg.resume_every)] if cfg.resume_every > 0 else []
    return Schedule(n_rows=n_rows, steps_per_epoch=spe, total_steps=total,
                    warmup_steps=int(cfg.warmup_ratio * total), export_steps=sorted(exp), resume_steps=res)


# ---- targets
def row_extra(non_tensor: Mapping[str, Any], i: int) -> dict:
    return {k: non_tensor[k][i] for k in non_tensor if k not in EXCLUDE_EXTRA_KEYS}


def render_target(ground_truth: Any, extra: Mapping[str, Any], builder: Optional[Callable] = None) -> str:
    """ground truth -> target text without EOS (the RL oracle builder: "<answer>s to e</answer>", or numbered lines
    "<answer>\\n1: s to e\\n...\\n</answer>" for multi-query rows)."""
    if builder is None:
        from orarl.rewards import build_oracle_response_from_ground_truth as builder  # noqa: N813
    text = builder(str(ground_truth) if not isinstance(ground_truth, str) else ground_truth, dict(extra))
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"empty target: gt={ground_truth!r} problem_type={extra.get('problem_type')!r}")
    return text


def reward_item(text: str, ground_truth: Any, extra: Mapping[str, Any], n_tokens: int) -> dict:
    item = {
        "prompt": None,
        "response": text,
        "response_length": n_tokens,
        "ground_truth": ground_truth,
        "data_type": extra.get("data_type"),
        "problem_type": extra.get("problem_type"),
        "problem": extra.get("problem_reserved_text"),
        "problem_id": extra.get("problem_id"),
    }
    for k in _REWARD_SIDE_KEYS:
        if k in extra:
            item[k] = extra[k]
    return item


def _get(r: Any, k: str) -> Any:
    return r.get(k) if isinstance(r, Mapping) else getattr(r, k, None)


def score_targets(items: Sequence[dict], scorer: Optional[Callable] = None) -> list:
    """[(format, iou)] with the training reward (orarl.rewards:compute_score)"""
    if scorer is None:
        from orarl.rewards import compute_score as scorer
    out = []
    for r in scorer(list(items)):
        fmt, iou = _get(r, "format"), _get(r, "iou")
        if iou is None:
            iou = _get(r, "overall")
        out.append((float(fmt) if fmt is not None else float("nan"), float(iou) if iou is not None else float("nan")))
    return out


def check_scores(scores: Sequence, min_iou: float, ids: Optional[Sequence] = None) -> list:
    """rows whose target does not score format 1 and IoU >= min_iou: [(index, id, format, iou)]"""
    return [(i, None if ids is None else ids[i], f, iou) for i, (f, iou) in enumerate(scores)
            if not (f == 1.0 and iou >= min_iou)]


def video_uid(multi_modal_data: Any) -> Optional[str]:
    """same video and same decoded shape -> same uid; None when the path is unknown (the caller uses a random uid)"""
    try:
        v = multi_modal_data["video"]
        paths = list(v["paths"])
        frames = v.get("frames") or []
        shapes = [tuple(getattr(f, "shape", ()) or ()) for f in frames]
    except Exception:  # noqa: BLE001
        return None
    if not paths:
        return None
    return "vid:" + hashlib.sha1(json.dumps([paths, [list(s) for s in shapes]]).encode("utf-8")).hexdigest()[:16]


# ---- tensors
def build_sft_tensors(prompt_ids, prompt_attn, prompt_pos, target_ids: Sequence[Sequence[int]], pad_id: int,
                      pad_multiple: int = 16, max_response_length: int = 1024) -> dict:
    """prompt (left padded) + target (right padded) -> training tensors, laid out like the injected oracle rows of RL.
    position_ids of the target continue from the last prompt position (+1..+R; text and mrope layouts)."""
    import torch

    B = prompt_ids.shape[0]
    if len(target_ids) != B:
        raise ValueError(f"{len(target_ids)} targets for {B} prompts")
    lens = [len(t) for t in target_ids]
    if min(lens) <= 0:
        raise ValueError("empty target")
    L = max(lens)
    if L > max_response_length:
        raise ValueError(f"longest target {L} tokens > max_response_length {max_response_length}")
    R = int(math.ceil(L / pad_multiple) * pad_multiple) if pad_multiple > 1 else L
    R = min(R, max_response_length)
    responses = torch.full((B, R), int(pad_id), dtype=prompt_ids.dtype)
    resp_mask = torch.zeros((B, R), dtype=prompt_attn.dtype)
    for i, t in enumerate(target_ids):
        responses[i, : len(t)] = torch.as_tensor(list(t), dtype=prompt_ids.dtype)
        resp_mask[i, : len(t)] = 1
    delta = torch.arange(1, R + 1, dtype=prompt_pos.dtype)
    if prompt_pos.dim() == 3:  # (B, C, P) mrope
        delta = delta.view(1, 1, -1).expand(B, prompt_pos.size(1), -1)
    else:
        delta = delta.view(1, -1).expand(B, -1)
    resp_pos = prompt_pos[..., -1:] + delta
    return {
        "prompts": prompt_ids,
        "responses": responses,
        "input_ids": torch.cat([prompt_ids, responses], dim=-1),
        "attention_mask": torch.cat([prompt_attn, resp_mask], dim=-1),
        "position_ids": torch.cat([prompt_pos, resp_pos], dim=-1),
        "response_mask": resp_mask,
        "advantages": resp_mask.to(torch.float32),
    }


def wrap_policy_loss_with_nll(orig: Callable) -> Callable:
    """wraps compute_policy_loss: the loss is returned unchanged (same gradient); the metrics get sft_nll_sum / sft_ntok
    (sum of -log p and number of target tokens of the micro-batch, unweighted) so the driver can log the cross
    entropy."""
    if getattr(orig, "_sft_wrapped", False):
        return orig

    def wrapped(*args, **kwargs):
        loss, metrics = orig(*args, **kwargs)
        lp, mk = kwargs.get("log_probs"), kwargs.get("response_mask")
        if lp is not None and mk is not None:
            m = mk.to(lp.dtype)
            metrics = dict(metrics)
            metrics["sft_nll_sum"] = float((-(lp.detach() * m)).sum().item())
            metrics["sft_ntok"] = float(m.sum().item())
        return loss, metrics

    wrapped._sft_wrapped = True  # type: ignore[attr-defined]
    wrapped.__wrapped__ = orig  # type: ignore[attr-defined]
    return wrapped


# ---- soft-target row weights
ROW_KINDS = ("p1", "hd", "set")


def load_row_weights(path: str) -> dict:
    """problem_id -> weight, from the mt_kind / mt_k / mt_w columns of the soft-target data.
    p1 rows (single-window recall targets): w = 1. hd rows (one row per level of a query's highlight map): 0 < w <= 1
    and the weights of one query sum to 1. set rows (one row per ground-truth window of a query with k >= 2 windows):
    w = 1/k, summing to 1 per query. Rows of one query share the problem_id up to the last ":"."""
    out, groups = {}, {}
    with open(path, encoding="utf-8") as f:
        for n, ln in enumerate(f, 1):
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid = str(r.get("problem_id"))
            kind, k, w = r.get("mt_kind"), r.get("mt_k"), r.get("mt_w")
            if kind is None or k is None or w is None:
                raise ValueError(f"{path} line {n} ({pid}): no mt_kind / mt_k / mt_w")
            w, k = float(w), int(k)
            if not (math.isfinite(w) and w > 0):
                raise ValueError(f"line {n} ({pid}): weight {w}")
            if kind == "p1":
                if w != 1.0:
                    raise ValueError(f"line {n} ({pid}): p1 row with w={w} (want 1)")
            elif kind == "set":
                if k < 2 or abs(w - 1.0 / k) > 1e-12:
                    raise ValueError(f"line {n} ({pid}): set row with k={k} w={w} (want k >= 2, w = 1/k)")
                g = "set|" + pid.rsplit(":", 1)[0]
                groups[g] = groups.get(g, 0.0) + w
            elif kind == "hd":
                if not 0.0 < w <= 1.0:
                    raise ValueError(f"line {n} ({pid}): hd row with w={w} (want 0 < w <= 1)")
                g = pid.rsplit(":", 1)[0]
                groups[g] = groups.get(g, 0.0) + w
            else:
                raise ValueError(f"line {n} ({pid}): unknown mt_kind {kind!r} (expected one of {ROW_KINDS})")
            if pid in out:
                raise ValueError(f"duplicate problem_id {pid} (line {n})")
            out[pid] = w
    bad = [(g, v) for g, v in groups.items() if abs(v - 1.0) > 1e-9]
    if bad:
        raise ValueError(f"{len(bad)} hd / set queries whose weights do not sum to 1, e.g. {bad[:3]}")
    return out


def weight_table(path: str) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    tab: dict = {}
    for r in rows:
        t = tab.setdefault(f"{r.get('source')}|{r.get('mt_kind')}", {"rows": 0, "w_sum": 0.0})
        t["rows"] += 1
        t["w_sum"] += float(r["mt_w"])
    for t in tab.values():
        t["w_sum"] = round(t["w_sum"], 6)
    return {"rows": len(rows), "w_sum": round(sum(float(r["mt_w"]) for r in rows), 6), "by_class": tab}


def apply_row_weights(batch, wmap: Mapping[str, float]) -> dict:
    """in place on a DataProto: advantages *= w (looked up by problem_id); rows with w = 1 are left bit-identical"""
    import torch

    pids = batch.non_tensor_batch.get("problem_id")
    if pids is None:
        raise KeyError("batch has no problem_id column")
    ws = []
    for p in list(pids):
        p = str(p)
        if p not in wmap:
            raise KeyError(f"problem_id {p} not in the weight table")
        ws.append(float(wmap[p]))
    adv = batch.batch["advantages"]
    if adv.dim() != 2 or adv.shape[0] != len(ws):
        raise ValueError(f"advantages shape {tuple(adv.shape)} vs {len(ws)} rows")
    n_lt1 = sum(1 for w in ws if w != 1.0)
    if n_lt1:
        batch.batch["advantages"] = adv * torch.tensor(ws, dtype=adv.dtype, device=adv.device).unsqueeze(-1)
    tok = batch.batch["response_mask"].to(torch.float64).sum(-1)
    wt = torch.tensor(ws, dtype=torch.float64)
    return {"w_sum": float(sum(ws)), "w_min": float(min(ws)), "rows_w_lt1": int(n_lt1),
            "target_tokens": float(tok.sum().item()), "target_tokens_weighted": float((tok * wt).sum().item())}


# ---- step metrics
def _arr(nt: Mapping[str, Any], k: str) -> list:
    v = nt.get(k)
    if v is None:
        return []
    try:
        return [float(x) for x in list(v)]
    except TypeError:
        return [float(v)]


def reduce_step_metrics(nt: Mapping[str, Any]) -> dict:
    """non_tensor_batch returned by update_actor (all ranks) -> step log fields"""
    nll_s, ntok = _arr(nt, "actor/sft_nll_sum"), _arr(nt, "actor/sft_ntok")
    tok = sum(ntok)
    return {
        "loss": (sum(nll_s) / tok) if tok > 0 else float("nan"),   # unweighted token-mean cross entropy
        "target_tokens": tok,
        "grad_norm": (_arr(nt, "actor/grad_norm") or [float("nan")])[0],
        "lr": (_arr(nt, "actor/lr") or [float("nan")])[0],
        "max_mem_alloc_gb": max(_arr(nt, "perf/max_memory_allocated_gb") or [float("nan")]),
    }
