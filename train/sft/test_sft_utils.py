# -*- coding: utf-8 -*-
"""CPU tests of the SFT stages. Run inside the patched trainer (train/setup_orarl.sh):
    cd train/_build/orarl && PYTHONPATH=.:../../sft python -m pytest -q ../../sft/test_sft_utils.py
The loss path is the trainer's own: compute_policy_loss with ratio 1 and
dp_actor._micro_batch_loss_weight in token mode,
one micro-batch per row, loss * weight, backward.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sft_utils as U  # noqa: E402

EOS = 151645


def _fake_prompts(lens, P=12, mrope=True, pad=0):
    B = len(lens)
    ids = torch.full((B, P), pad, dtype=torch.long)
    att = torch.zeros((B, P), dtype=torch.long)
    pos = torch.zeros((B, 4, P) if mrope else (B, P), dtype=torch.long)
    for i, n in enumerate(lens):
        ids[i, P - n:] = torch.arange(100, 100 + n)
        att[i, P - n:] = 1
        if mrope:
            pos[i, :, P - n:] = torch.arange(n) + 5 * i
        else:
            pos[i, P - n:] = torch.arange(n)
    return ids, att, pos


# ------------------------------------------------------------------ targets
GT_ROWS = [
    ("[0.0, 12.5]", {"problem_type": "temporal_grounding", "problem_id": "sq0"}),
    ("[3.37, 25.0]", {"problem_type": "temporal_grounding", "problem_id": "sq1"}),
    ("[[89.37, 178.74], [27.8, 65.54]]", {"problem_type": "temporal_grounding_mq", "problem_id": "mq0"}),
    ("[[1.0, 2.5], [0.0, 30.0], [7.25, 9.75]]", {"problem_type": "temporal_grounding_mq", "problem_id": "mq1"}),
]


def test_targets_score_format1_iou1():
    items, texts = [], []
    for gt, ex in GT_ROWS:
        t = U.render_target(gt, ex)
        texts.append(t)
        items.append(U.reward_item(t, gt, ex, 10))
    assert not U.check_scores(U.score_targets(items), U.SFTConfig.min_iou)
    assert texts[0] == "<answer>0 to 12.5</answer>"
    assert texts[2] == "<answer>\n1: 89.37 to 178.74\n2: 27.8 to 65.54\n</answer>"


def test_score_check_rejects_wrong_target():
    gt, ex = GT_ROWS[0]
    items = [U.reward_item("<answer>0 to 6</answer>", gt, ex, 5),
             U.reward_item("<answer>0 to 12.5</answer>", gt, ex, 5)]
    assert [b[0] for b in U.check_scores(U.score_targets(items), U.SFTConfig.min_iou)] == [0]


# ------------------------------------------------------------------ tensors
@pytest.mark.parametrize("mrope", [True, False])
def test_response_mask_covers_only_target(mrope):
    ids, att, pos = _fake_prompts([5, 12, 3], mrope=mrope)
    tg = [[7, 8, 9, EOS], [11, EOS], [1, 2, 3, 4, 5, 6, EOS]]
    t = U.build_sft_tensors(ids, att, pos, tg, pad_id=0, pad_multiple=16)
    assert t["responses"].shape[1] == 16 and t["input_ids"].shape == (3, 28)
    for i, g in enumerate(tg):
        m = t["response_mask"][i]
        assert int(m.sum()) == len(g) and m[: len(g)].all() and not m[len(g):].any()
        assert t["responses"][i, : len(g)].tolist() == g
        assert torch.equal(t["input_ids"][i, :12], ids[i])
        assert torch.equal(t["attention_mask"][i], torch.cat([att[i], m]))
        assert torch.equal(t["position_ids"][i, ..., 12:12 + len(g)], pos[i, ..., -1:] + torch.arange(1, len(g) + 1))
    assert torch.equal(t["advantages"], t["response_mask"].float())


def test_too_long_target_raises():
    ids, att, pos = _fake_prompts([3])
    with pytest.raises(ValueError):
        U.build_sft_tensors(ids, att, pos, [[1] * 40], pad_id=0, max_response_length=32)


# ------------------------------------------------------------------ loss = (weighted) token-mean cross entropy
TG = [[7, 8, 9, EOS], [11, EOS], [1, 2, 3, 4, 5, 6, EOS], [3, 3, EOS]]
PIDS = ["q1:0", "q1:1", "q2:0", "q3:0"]


def _batch():
    from verl.protocol import DataProto

    ids, att, pos = _fake_prompts([5, 12, 3, 7])
    t = U.build_sft_tensors(ids, att, pos, TG, pad_id=0, pad_multiple=16)
    return DataProto.from_dict(tensors=t, non_tensors={"problem_id": np.array(PIDS, dtype=object)})


def _loss_and_grad(adv, mask, dtype=torch.float32):
    from verl.trainer.core_algos import compute_policy_loss
    from verl.workers.actor.dp_actor import _micro_batch_loss_weight

    g = torch.Generator().manual_seed(0)
    B, R = mask.shape
    logits = torch.randn(B, R, 13, generator=g, dtype=dtype).requires_grad_(True)
    labels = torch.randint(0, 13, (B, R), generator=g)
    glob = mask.sum().to(torch.float32)
    wrapped = U.wrap_policy_loss_with_nll(compute_policy_loss)
    nll = ntok = 0.0
    for i in range(B):
        lp = torch.log_softmax(logits[i:i + 1], -1).gather(-1, labels[i:i + 1, :, None]).squeeze(-1)
        loss, met = wrapped(old_log_probs=lp.detach(), log_probs=lp, advantages=adv[i:i + 1].to(lp.dtype),
                            response_mask=mask[i:i + 1], clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_dual=3.0,
                            loss_type="default", loss_avg_mode="token")
        w = _micro_batch_loss_weight(mask[i:i + 1], global_loss_units=glob, world_size=1, loss_avg_mode="token")
        (loss * w).backward()
        nll += met["sft_nll_sum"]
        ntok += met["sft_ntok"]
    return logits.grad.clone(), logits.detach(), labels, nll / ntok


def test_unweighted_loss_is_token_mean_ce():
    b = _batch()
    mask = b.batch["response_mask"]
    g1, logits, labels, logged = _loss_and_grad(b.batch["advantages"], mask, dtype=torch.float64)
    lg = logits.clone().requires_grad_(True)
    lp = torch.log_softmax(lg, -1).gather(-1, labels[..., None]).squeeze(-1)
    m = mask.to(lp.dtype)
    ce = -(lp * m).sum() / m.sum()
    ce.backward()
    assert torch.allclose(g1, lg.grad, atol=1e-12, rtol=0)
    assert math.isclose(logged, float(ce), rel_tol=1e-12)


def test_unit_weights_leave_the_batch_untouched():
    b = _batch()
    obj = b.batch["advantages"]
    st = U.apply_row_weights(b, {p: 1.0 for p in PIDS})
    assert b.batch["advantages"] is obj and st["rows_w_lt1"] == 0


def test_row_weights_give_weighted_ce():
    w = {"q1:0": 0.5, "q1:1": 0.5, "q2:0": 1.0, "q3:0": 1.0 / 3}
    b = _batch()
    st = U.apply_row_weights(b, w)
    mask = b.batch["response_mask"]
    g1, logits, labels, _ = _loss_and_grad(b.batch["advantages"], mask, dtype=torch.float64)
    lg = logits.clone().requires_grad_(True)
    lp = torch.log_softmax(lg, -1).gather(-1, labels[..., None]).squeeze(-1)
    m = mask.to(lp.dtype)
    wr = torch.tensor([w[p] for p in PIDS], dtype=torch.float32).to(lp.dtype)[:, None]  # advantages are float32
    (-(lp * m * wr).sum() / m.sum()).backward()
    assert torch.allclose(g1, lg.grad, atol=1e-12, rtol=0)
    assert st["rows_w_lt1"] == 3
    for i, t in enumerate(TG):
        assert g1[i, len(t):].abs().max() == 0


# ------------------------------------------------------------------ weight table, schedule, configuration
def _wfile(tmp_path, rows, name="t.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(p)


def test_weight_table_rules(tmp_path):
    ok = [{"problem_id": "a:0", "mt_kind": "hd", "mt_k": 3, "mt_w": 0.5},
          {"problem_id": "a:1", "mt_kind": "hd", "mt_k": 3, "mt_w": 0.25},
          {"problem_id": "a:2", "mt_kind": "hd", "mt_k": 3, "mt_w": 0.25},
          {"problem_id": "b:0", "mt_kind": "set", "mt_k": 2, "mt_w": 0.5},
          {"problem_id": "b:1", "mt_kind": "set", "mt_k": 2, "mt_w": 0.5},
          {"problem_id": "c", "mt_kind": "p1", "mt_k": 1, "mt_w": 1.0}]
    want = {"a:0": 0.5, "a:1": 0.25, "a:2": 0.25, "b:0": 0.5, "b:1": 0.5, "c": 1.0}
    assert U.load_row_weights(_wfile(tmp_path, ok)) == want
    for bad in (ok[:2], [ok[3]], [dict(ok[5], mt_w=0.5)], [ok[5], ok[5]], [{"problem_id": "q"}],
                [dict(ok[5], mt_kind="kx")]):
        with pytest.raises(ValueError):
            U.load_row_weights(_wfile(tmp_path, bad, "b.jsonl"))
    with pytest.raises(KeyError):
        U.apply_row_weights(_batch(), {"q1:0": 0.5})


def test_schedule_of_both_stages():
    cfg = U.parse_sft_config({"out_dir": "/x", "epochs": 1, "global_batch": 128, "loader_batch": 16,
                              "warmup_ratio": 0.03})
    s = U.plan_schedule(77206, cfg)
    assert (s.total_steps, s.warmup_steps, s.export_steps) == (603, 18, [603])
    s = U.plan_schedule(45249, cfg)
    assert (s.total_steps, s.warmup_steps, s.export_steps) == (353, 10, [353])
    with pytest.raises(ValueError):
        U.parse_sft_config({"out_dir": "/x", "no_such_key": 1})
    with pytest.raises(ValueError):
        U.parse_sft_config({"out_dir": "/x", "global_batch": 100, "loader_batch": 16})


def test_reduce_step_metrics():
    nt = {"actor/sft_nll_sum": np.array([2.0, 4.0]), "actor/sft_ntok": np.array([1.0, 3.0]),
          "actor/grad_norm": np.array([0.5]), "actor/lr": np.array([1e-5])}
    m = U.reduce_step_metrics(nt)
    assert m["loss"] == pytest.approx(1.5) and m["target_tokens"] == 4 and m["grad_norm"] == 0.5
