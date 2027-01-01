"""SFT stages of TRIAD on the OraRL actor (first SFT stage and soft-target SFT); see sft_utils.py for the loss.

Only the FSDP actor workers are started (no vLLM, reference or reward workers). Data go through OraRL's RLHFDataset and
create_dataloader (same prompts, video decoding and frame timestamps as RL); targets are rendered from the ground truth
and checked with the reward before every step; the actor update is OraRL's update_actor.

usage (train/sft.sh and train/soft_target_sft.sh set everything):
  python train/sft/sft_trainer.py config=train/configs/sft.yaml data.train_files=... worker.actor.model.model_path=... \
      sft.out_dir=<out> [sft.row_weights=true] [sft.dry_run=true] [sft.max_steps=5 ...]
outputs: <out>/sft_log.jsonl (one line per step), <out>/global_step_N/actor/ (FSDP shards; scripts/model_merger.py turns
the exported step into a Hugging Face checkpoint), <out>/checkpoint_tracker.json, <out>/sft_config.json,
<out>/target_audit.jsonl (targets of the first two steps).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
import uuid

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

TAG = "[sft]"


def _ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg: str) -> None:
    print(f"{TAG} {_ts()} {msg}", flush=True)


# ---- worker
def _make_worker_cls():
    """imported lazily (the CPU dry run needs no torch.distributed / FSDP)"""
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.workers.fsdp_workers import FSDPWorker

    class SFTWorker(FSDPWorker):
        """FSDPWorker(role='actor') with no rollout engine, and compute_policy_loss wrapped to report the NLL."""

        def __init__(self, config, role):
            super().__init__(config, role)
            self.rollout_sharding_manager = None

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def init_model(self):
            FSDPWorker.init_model.__wrapped__(self)
            import verl.workers.actor.dp_actor as dpa
            from sft_utils import wrap_policy_loss_with_nll

            dpa.compute_policy_loss = wrap_policy_loss_with_nll(dpa.compute_policy_loss)
            n_tr = sum(p.numel() for p in self.fsdp_module.parameters() if p.requires_grad)
            return {"rank": self.rank, "trainable_local_numel": int(n_tr)}

    return SFTWorker


# ---- driver
class SFTRunner:
    def __init__(self, ppo, sft):
        self.ppo, self.sft = ppo, sft
        self.out = sft.out_dir
        self.wmap = None

    def setup(self):
        import ray
        from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
        from verl.trainer.data_loader import create_dataloader
        from verl.utils.tokenizer import get_processor, get_tokenizer
        from sft_utils import load_row_weights, plan_schedule

        cfg = self.ppo
        mp = cfg.worker.actor.model
        self.tokenizer = get_tokenizer(mp.tokenizer_path, override_chat_template=cfg.data.override_chat_template,
                                       trust_remote_code=mp.trust_remote_code, use_fast=True)
        self.processor = get_processor(mp.tokenizer_path, override_chat_template=cfg.data.override_chat_template,
                                       trust_remote_code=mp.trust_remote_code, use_fast=True)
        eos = self.tokenizer.convert_tokens_to_ids(self.sft.eos_token)
        if eos != self.sft.eos_token_id:
            raise RuntimeError(f"EOS {self.sft.eos_token!r} -> {eos}, expected {self.sft.eos_token_id}")
        self.eos_id = int(eos)
        self.pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos)
        if self.sft.row_weights:
            self.wmap = load_row_weights(cfg.data.train_files)
        self.train_dl, _ = create_dataloader(cfg.data, self.tokenizer, self.processor, model_path=mp.model_path)
        self.n_rows = len(self.train_dl.dataset)
        self.chunks_per_step = self.sft.global_batch // self.sft.loader_batch
        self.sched = plan_schedule(self.n_rows, self.sft)
        cfg.worker.actor.optim.training_steps = self.sched.total_steps
        log(f"{self.n_rows} rows; {self.sched.steps_per_epoch} steps per epoch; {self.sched.total_steps} steps; "
            f"warmup {self.sched.warmup_steps}; exports {self.sched.export_steps}; "
            f"{self.chunks_per_step} loader batches x {self.sft.loader_batch} rows per step; "
            f"row weights {self.sft.row_weights}")

        n_gpu = cfg.trainer.n_gpus_per_node
        pool = RayResourcePool(process_on_nodes=[n_gpu] * cfg.trainer.nnodes, use_gpu=True,
                               max_colocate_count=1, name_prefix="sft_pool")
        cls = RayClassWithInitArgs(cls=ray.remote(_make_worker_cls()), config=cfg.worker, role="actor")
        t0 = time.time()
        self.wg = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=cls)
        self.world = self.wg.world_size
        infos = self.wg.init_model()
        log(f"actor workers ready on {self.world} GPUs in {time.time() - t0:.0f}s; {infos}")
        self.meta_base = {
            "image_min_pixels": cfg.data.image_min_pixels, "image_max_pixels": cfg.data.image_max_pixels,
            "video_min_pixels": cfg.data.video_min_pixels, "video_max_pixels": cfg.data.video_max_pixels,
            "video_total_pixels": cfg.data.video_total_pixels, "video_fps": cfg.data.video_fps,
            "video_max_frames": cfg.data.video_max_frames,
        }

    # ---- data
    def _next_chunk(self) -> dict:
        try:
            return next(self.it)
        except StopIteration:
            self.epoch_pass += 1
            self.it = iter(self.train_dl)
            return next(self.it)

    def make_batch(self, step: int, audit_fh=None):
        import torch
        from verl.protocol import DataProto
        from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
        from sft_utils import (apply_row_weights, build_sft_tensors, check_scores, render_target, reward_item,
                               row_extra, score_targets, video_uid)

        parts = [DataProto.from_single_dict(self._next_chunk()) for _ in range(self.chunks_per_step)]
        data = DataProto.concat(parts) if len(parts) > 1 else parts[0]
        nt = data.non_tensor_batch
        B = len(data)
        texts, tids, items = [], [], []
        for i in range(B):
            ex = row_extra(nt, i)
            txt = render_target(nt["ground_truth"][i], ex)
            ids = self.tokenizer.encode(txt, add_special_tokens=False)
            if not ids or ids[-1] != self.eos_id:
                ids = ids + [self.eos_id]
            texts.append(txt)
            tids.append(ids)
            items.append(reward_item(txt, nt["ground_truth"][i], ex, len(ids)))
        if self.sft.check_targets:
            pid = nt.get("problem_id")
            bad = check_scores(score_targets(items), self.sft.min_iou, None if pid is None else list(pid))
            if bad:
                raise RuntimeError(f"step {step}: {len(bad)}/{B} targets fail the format / IoU check, e.g. {bad[:5]}; "
                                   f"text {texts[bad[0][0]]!r}")
        if audit_fh is not None:
            for i in range(B):
                audit_fh.write(json.dumps({"step": step, "problem_id": str(nt.get("problem_id", [None] * B)[i]),
                                           "problem_type": str(nt.get("problem_type", [None] * B)[i]),
                                           "gt": str(nt["ground_truth"][i]), "target": texts[i],
                                           "n_tok": len(tids[i])}, ensure_ascii=False) + "\n")
        tens = build_sft_tensors(data.batch["input_ids"], data.batch["attention_mask"], data.batch["position_ids"],
                                 tids, self.pad_id, self.sft.resp_pad_multiple, self.sft.max_response_length)
        uids = []
        for i in range(B):
            u = video_uid(nt["multi_modal_data"][i]) if self.sft.uid_by_video else None
            uids.append(u or str(uuid.uuid4()))
        keep_nt = {k: v for k, v in nt.items() if k in ("multi_modal_data", "problem_id", "problem_type", "source")}
        keep_nt["uid"] = np.array(uids, dtype=object)
        batch = DataProto.from_dict(tensors=tens, non_tensors=keep_nt, meta_info=dict(self.meta_base))
        # balance the total tokens per GPU (rows only move between GPUs; the loss is normalised over the global batch)
        seqlens = batch.batch["attention_mask"].sum(-1).tolist()
        parts_idx = get_seqlen_balanced_partitions(seqlens, k_partitions=self.world, equal_size=True)
        batch.reorder(torch.tensor([j for p in parts_idx for j in p]))
        bal = log_seqlen_unbalance(seqlen_list=seqlens, partitions=parts_idx, prefix="seqlen")
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
        batch.meta_info["temperature"] = 1.0  # cross entropy at T = 1
        batch.meta_info["skip_old_log_probs"] = True
        info = {"rows": B, "resp_len": int(tens["responses"].shape[1]), "seq_tokens": int(sum(seqlens)),
                "uniq_uid": len(set(uids)), "seqlen_balance": {k: float(v) for k, v in bal.items()}}
        if self.wmap is not None:
            info.update({f"row_weights/{k}": v for k, v in apply_row_weights(batch, self.wmap).items()})
        return batch, info

    # ---- checkpoints
    def _save(self, step: int, kind: str) -> float:
        import torch

        t0 = time.time()
        d = os.path.join(self.out, f"global_step_{step}")
        self.wg.save_checkpoint(os.path.join(d, "actor"), save_model_only=False)
        torch.save({"loader": self.train_dl.state_dict(), "step": step, "epoch_pass": self.epoch_pass,
                    "chunks_per_step": self.chunks_per_step}, os.path.join(d, "dataloader.pt"))
        with open(os.path.join(self.out, "checkpoint_tracker.json"), "w", encoding="utf-8") as f:
            json.dump({"last_global_step": step, "last_actor_path": os.path.join(d, "actor"), "kind": kind,
                       "export_steps": self.sched.export_steps, "utc": _ts()}, f, indent=1)
        exports = set(self.sched.export_steps)
        for name in os.listdir(self.out):  # older checkpoints: exports keep only the model shards, the rest is removed
            if not name.startswith("global_step_"):
                continue
            try:
                s = int(name.split("_")[-1])
            except ValueError:
                continue
            if s == step:
                continue
            p = os.path.join(self.out, name)
            if s in exports:
                sd = os.path.join(p, "actor")
                for fn in (os.listdir(sd) if os.path.isdir(sd) else []):
                    if fn.startswith(("optim_", "extra_state_")):
                        os.remove(os.path.join(sd, fn))
                if os.path.isfile(os.path.join(p, "dataloader.pt")):
                    os.remove(os.path.join(p, "dataloader.pt"))
            else:
                shutil.rmtree(p, ignore_errors=True)
        dt = time.time() - t0
        log(f"saved step {step} ({kind}) to {d} in {dt:.0f}s")
        return dt

    def _resume(self) -> int:
        import torch

        tr = os.path.join(self.out, "checkpoint_tracker.json")
        if not os.path.isfile(tr):
            raise RuntimeError(f"sft.resume=true but {tr} does not exist")
        step = int(json.load(open(tr, encoding="utf-8"))["last_global_step"])
        d = os.path.join(self.out, f"global_step_{step}")
        self.wg.load_checkpoint(os.path.join(d, "actor"))
        st = torch.load(os.path.join(d, "dataloader.pt"), weights_only=False)
        if st.get("chunks_per_step") != self.chunks_per_step:
            raise RuntimeError(f"resume: chunks_per_step {st.get('chunks_per_step')} != {self.chunks_per_step}")
        self.train_dl.load_state_dict(st["loader"])
        self.epoch_pass = int(st.get("epoch_pass", 0))
        log(f"resuming after step {step} ({d})")
        return step

    # ---- main loop
    def fit(self):
        from sft_utils import reduce_step_metrics

        self.epoch_pass = 0
        step = self._resume() if self.sft.resume else 0
        self.it = iter(self.train_dl)
        logp = os.path.join(self.out, "sft_log.jsonl")
        audit = open(os.path.join(self.out, "target_audit.jsonl"), "a", encoding="utf-8")
        bad_streak = 0
        t_start = time.time()
        while step < self.sched.total_steps:
            step += 1
            t0 = time.time()
            batch, info = self.make_batch(step, audit_fh=audit if (step <= 2 and not self.sft.resume) else None)
            if step == 2:
                audit.close()
                audit = None
            t1 = time.time()
            out = self.wg.update_actor(batch)
            t2 = time.time()
            m = reduce_step_metrics(out.non_tensor_batch)
            rec = {"step": step, "utc": _ts(), "epoch": step / self.sched.steps_per_epoch, **m, **info,
                   "t_data_s": t1 - t0, "t_update_s": t2 - t1}
            fin = math.isfinite(m["loss"]) and math.isfinite(m["grad_norm"])
            bad_streak = 0 if fin else bad_streak + 1
            if fin and (step in self.sched.export_steps or step in self.sched.resume_steps):
                self._save(step, "export" if step in self.sched.export_steps else "resume")
            with open(logp, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
            log(f"step {step}/{self.sched.total_steps} loss {m['loss']:.4f} target tokens {m['target_tokens']:.0f} "
                f"grad norm {m['grad_norm']:.3f} lr {m['lr']:.2e} step time {t2 - t0:.1f}s "
                f"(data {t1 - t0:.1f}, update {t2 - t1:.1f}); elapsed {(time.time() - t_start) / 60:.1f} min")
            if bad_streak >= self.sft.nan_patience:
                raise RuntimeError(f"stopping: {bad_streak} consecutive steps with a non-finite loss "
                                   f"or grad norm (step {step})")
        if audit is not None:
            audit.close()
        log(f"done: {step} steps in {(time.time() - t_start) / 60:.1f} min")


# ---- configuration
def apply_sft_to_ppo(ppo, sft) -> None:
    """Settings both SFT stages use: one sample per prompt, batch sizes, cosine schedule, no KL, no task grouping."""
    a = ppo.worker.actor
    ppo.worker.rollout.n = 1
    ppo.data.rollout_batch_size = sft.loader_batch
    ppo.data.mini_rollout_batch_size = None
    ppo.data.group_by_task = False
    ppo.data.seed = sft.seed
    a.global_batch_size = sft.global_batch
    a.ppo_epochs = 1
    a.loss_avg_mode = "token"
    a.loss_type = "default"
    a.optim.lr = sft.lr
    a.optim.lr_warmup_ratio = sft.warmup_ratio
    a.optim.lr_warmup_steps = None
    a.optim.lr_scheduler_type = "cosine"
    a.optim.min_lr_ratio = sft.min_lr_ratio
    ppo.algorithm.disable_kl = True
    ppo.algorithm.use_kl_loss = False
    ppo.trainer.save_checkpoint_path = sft.out_dir
    ppo.trainer.experiment_name = sft.run_name or os.path.basename(sft.out_dir.rstrip("/"))


def build_configs(argv):
    from omegaconf import OmegaConf
    from verl.trainer.config import PPOConfig
    from sft_utils import parse_sft_config

    cli = OmegaConf.from_cli(list(argv))
    sft = parse_sft_config(OmegaConf.to_container(cli.pop("sft")) if "sft" in cli else {})
    default = OmegaConf.structured(PPOConfig())
    if "config" in cli:
        default = OmegaConf.merge(default, OmegaConf.load(cli.pop("config")))
    cli = OmegaConf.merge(OmegaConf.create({"trainer": {"save_checkpoint_path": sft.out_dir}}), cli)
    ppo = OmegaConf.to_object(OmegaConf.merge(default, cli))
    apply_sft_to_ppo(ppo, sft)
    ppo.deep_post_init()
    return ppo, sft


def dry_run(ppo, sft) -> int:
    """CPU only: renders and scores every target, token lengths, row weights, a sample of video paths, the schedule"""
    import random

    from verl.utils.tokenizer import get_tokenizer
    from sft_utils import (check_scores, load_row_weights, plan_schedule, render_target, reward_item, score_targets,
                           weight_table)

    t0 = time.time()
    rows = [json.loads(l) for l in open(ppo.data.train_files, encoding="utf-8") if l.strip()]
    if sft.row_weights:
        load_row_weights(ppo.data.train_files)
        print(f"{TAG} DRY_RUN row weights {json.dumps(weight_table(ppo.data.train_files))}", flush=True)
    tok = get_tokenizer(ppo.worker.actor.model.tokenizer_path, trust_remote_code=False, use_fast=True)
    eos = tok.convert_tokens_to_ids(sft.eos_token)
    items, lens, texts = [], [], []
    drop = {ppo.data.prompt_key, ppo.data.answer_key, ppo.data.video_key, ppo.data.image_key}
    for r in rows:
        ex = {k: v for k, v in r.items() if k not in drop}
        t = render_target(r[ppo.data.answer_key], ex)
        texts.append(t)
        lens.append(len(tok.encode(t, add_special_tokens=False)) + 1)
        items.append(reward_item(t, r[ppo.data.answer_key], ex, lens[-1]))
    bad = check_scores(score_targets(items), sft.min_iou, [r.get("problem_id") for r in rows])
    root = ppo.data.image_dir or ""
    vp = lambda v: v if isinstance(v, str) else (v.get("path") or v.get("video"))  # noqa: E731
    sample = random.Random(0).sample(rows, min(256, len(rows)))
    miss = [vp(r[ppo.data.video_key][0]) for r in sample
            if not os.path.isfile(os.path.join(root, vp(r[ppo.data.video_key][0])))]
    sch = plan_schedule(len(rows), sft)
    rep = {"rows": len(rows), "eos_id": eos, "eos_ok": eos == sft.eos_token_id, "targets_bad": len(bad),
           "bad_examples": bad[:5], "target_tok_max": max(lens), "target_tok_mean": sum(lens) / len(lens),
           "target_over_max_resp": sum(l > sft.max_response_length for l in lens),
           "video_missing_in_256": len(miss), "video_missing_examples": miss[:3],
           "schedule": {**sch.__dict__, "resume_steps": len(sch.resume_steps)}, "example_target": texts[:2],
           "secs": time.time() - t0}
    print(f"{TAG} DRY_RUN " + json.dumps(rep, ensure_ascii=False, default=str), flush=True)
    ok = rep["eos_ok"] and not bad and not miss and rep["target_over_max_resp"] == 0
    print(f"{TAG} DRY_RUN {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 4


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ppo, sft = build_configs(argv)
    if sft.dry_run:
        return dry_run(ppo, sft)
    out = sft.out_dir
    if os.path.exists(os.path.join(out, "sft_log.jsonl")) and not sft.resume:
        print(f"{TAG} STOP: {out} already holds a run (use another sft.out_dir or sft.resume=true)", flush=True)
        return 2
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "sft_config.json"), "w", encoding="utf-8") as f:
        json.dump({"sft": sft.__dict__, "ppo": ppo.to_dict(), "argv": list(argv), "utc": _ts(),
                   "env": {k: v for k, v in os.environ.items() if k.startswith("VERL_")}},
                  f, ensure_ascii=False, indent=1, default=str)
    import ray

    if not ray.is_initialized():
        runtime_env = {"env_vars": {
            "TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False", "CUDA_DEVICE_MAX_CONNECTIONS": "1"}}
        for k, v in os.environ.items():
            if k.startswith("VERL_"):
                runtime_env["env_vars"].setdefault(k, v)
        ray.init(runtime_env=runtime_env)
    runner = SFTRunner(ppo, sft)
    runner.setup()
    runner.fit()
    return 0


if __name__ == "__main__":
    import sft_trainer as _m  # so that Ray pickles SFTWorker by module name, not as __main__

    sys.exit(_m.main())
