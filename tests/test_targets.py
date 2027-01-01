"""Training targets on hand-worked curves, and on 20 QVHighlights queries against our training rows.

Optional: TRIAD_TARGET_SAMPLES=<jsonl> compares the functions with more training rows, one query per line:
{"annotation": ..., "rows": {"level" | "fifo" | "clip" | "flat" | "set": [{"answer": "[s, e]", "mt_w": w}, ...]}}.
"""
import json
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from triad import targets as TG  # noqa: E402

TOL = 1e-12
FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def fixture(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cover_idx(q, T):
    c = [0.0] * T
    for (a, b), w in q.items():
        for i in range(a, b + 1):
            c[i] += w
    return c


def synth_curves(n=400, seed=0):
    rng = random.Random(seed)
    out = []
    for t in range(n):
        T = rng.randint(1, 75)
        if t % 3 == 0:     # annotator fractions, as in QVHighlights
            h = [rng.choice([0.0, 0.0, 1 / 3.0, 2 / 3.0, 1.0]) for _ in range(T)]
        elif t % 3 == 1:   # arbitrary positive levels
            h = [rng.random() if rng.random() < 0.7 else 0.0 for _ in range(T)]
        else:              # few levels, long runs
            h, v = [], 0.0
            for _ in range(T):
                if rng.random() < 0.2:
                    v = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0])
                h.append(v)
        if max(h) <= 0:
            h[rng.randrange(T)] = 0.5
        out.append(h)
    return out


def ann_from_scores(scores, duration, windows=None):
    """scores: {clip index: [s1, s2, s3]} -> QVHighlights-style annotation."""
    ids = sorted(scores)
    return {"duration": duration, "relevant_clip_ids": ids, "saliency_scores": [scores[i] for i in ids],
            "relevant_windows": windows or [[2 * ids[0], 2 * ids[-1] + 2]]}


class TestLevelStack(unittest.TestCase):
    def test_total_weight_is_positive_variation(self):
        for h in synth_curves():
            raw, Z = TG.level_stack(h, normalize=False)
            V = TG.positive_variation(h)
            self.assertAlmostEqual(sum(raw.values()), V, delta=TOL)
            self.assertAlmostEqual(Z, V, delta=TOL)
            q, Z2 = TG.level_stack(h)
            self.assertEqual(Z, Z2)
            self.assertAlmostEqual(sum(q.values()), 1.0, delta=TOL)
            self.assertTrue(all(w > 0 for w in q.values()))

    def test_coverage_is_h_over_vplus(self):
        for h in synth_curves(seed=1):
            q, _ = TG.level_stack(h)
            V = TG.positive_variation(h)
            c = cover_idx(q, len(h))
            for i in range(len(h)):
                self.assertAlmostEqual(c[i], h[i] / V, delta=TOL)

    def test_hand_example(self):
        h = [0.0, 1 / 3, 1.0, 1 / 3, 0.0, 2 / 3]
        raw, Z = TG.level_stack(h, normalize=False)
        # level 1/3: runs [1, 3] and [5, 5]; level 2/3: [2, 2] and [5, 5]; level 1: [2, 2]
        self.assertEqual(sorted(raw), [(1, 3), (2, 2), (5, 5)])
        self.assertAlmostEqual(raw[(1, 3)], 1 / 3, delta=TOL)
        self.assertAlmostEqual(raw[(2, 2)], 2 / 3, delta=TOL)
        self.assertAlmostEqual(raw[(5, 5)], 2 / 3, delta=TOL)
        self.assertAlmostEqual(Z, 1 / 3 + 2 / 3 + 2 / 3, delta=TOL)     # V+(h): rises 1/3, 2/3, 2/3
        self.assertAlmostEqual(TG.positive_variation(h), Z, delta=TOL)

    def test_target_in_seconds(self):
        rng = random.Random(2)
        for t in range(200):
            dur = rng.choice([150, 150, 148, 120, 151, 30])
            T = int(dur / 2)
            ids = sorted(rng.sample(range(T), rng.randint(1, min(T, 40))))
            sc = {i: [rng.randint(1, 4) for _ in range(3)] for i in ids}
            ann = ann_from_scores(sc, dur)
            h, used = TG.qvh_saliency(ann)
            tg = TG.level_stack_target(ann)
            V = TG.positive_variation(h)
            self.assertAlmostEqual(sum(w for _, _, w in tg), 1.0, delta=TOL)
            for s, e, w in tg:
                self.assertTrue(0 <= s < e <= dur and float(s).is_integer() and float(e).is_integer())
            c = TG.coverage(tg, dur)
            for i in range(T):
                self.assertAlmostEqual(c[i], h[i] / V, delta=TOL)
            self.assertEqual([(s, e) for s, e, _ in tg], sorted((s, e) for s, e, _ in tg))


class TestFifo(unittest.TestCase):
    def test_total_weight_and_coverage(self):
        for h in synth_curves(seed=4):
            V = TG.positive_variation(h)
            B = TG.decompose(h, True)
            self.assertAlmostEqual(sum(B.values()), V, delta=TOL)
            self.assertTrue(all(w > 0 for w in B.values()))
            Z = TG.seqsum(B.values())
            c = cover_idx({k: w / Z for k, w in B.items()}, len(h))
            for i in range(len(h)):
                self.assertAlmostEqual(c[i], h[i] / V, delta=TOL)

    def test_lifo_is_level_stack(self):
        for h in synth_curves(seed=5):
            A = TG.decompose(h, False)
            raw, _ = TG.level_stack(h, normalize=False)
            self.assertEqual(sorted(A), sorted(raw))
            for k in A:
                self.assertAlmostEqual(A[k], raw[k], delta=TOL)

    def test_hand_example(self):
        h = [0.5, 1.0, 0.5, 1.0, 0.5]
        A, B = TG.decompose(h, False), TG.decompose(h, True)
        self.assertEqual(A, {(0, 4): 0.5, (1, 1): 0.5, (3, 3): 0.5})
        self.assertEqual(B, {(0, 1): 0.5, (1, 3): 0.5, (3, 4): 0.5})     # each fall closes the oldest open rise
        self.assertAlmostEqual(TG.total_variation(A, B), 1.0, delta=TOL)
        ann = ann_from_scores({0: [4, 0, 0], 1: [4, 4, 4]}, 10)   # rises only, then one fall: FIFO = LIFO
        B = TG.decompose([1 / 3.0, 1.0], True)
        self.assertEqual(sorted(B), [(0, 1), (1, 1)])
        self.assertAlmostEqual(B[(0, 1)], 1 / 3.0, delta=TOL)
        self.assertAlmostEqual(B[(1, 1)], 2 / 3.0, delta=TOL)
        self.assertEqual(TG.fifo_target(ann), TG.level_stack_target(ann))

    def test_target_in_seconds(self):
        rng = random.Random(6)
        n_diff = 0
        for t in range(200):
            dur = rng.choice([150, 148, 120, 151, 30])
            T = int(dur / 2)
            ids = sorted(rng.sample(range(T), rng.randint(1, min(T, 40))))
            ann = ann_from_scores({i: [rng.randint(1, 4) for _ in range(3)] for i in ids}, dur)
            h, _ = TG.qvh_saliency(ann)
            V = TG.positive_variation(h)
            tg = TG.fifo_target(ann)
            n_diff += tg != TG.level_stack_target(ann)
            self.assertAlmostEqual(sum(w for _, _, w in tg), 1.0, delta=TOL)
            for s, e, w in tg:
                self.assertTrue(0 <= s < e <= dur and w > 0)
            c = TG.coverage(tg, dur)
            for i in range(T):
                self.assertAlmostEqual(c[i], h[i] / V, delta=TOL)
        self.assertGreater(n_diff, 0)


class TestOtherTargets(unittest.TestCase):
    def test_clip(self):
        rng = random.Random(3)
        for t in range(200):
            dur = rng.choice([150, 126, 151])
            T = int(dur / 2)
            ids = sorted(rng.sample(range(T), rng.randint(1, 30)))
            ann = ann_from_scores({i: [rng.randint(1, 4) for _ in range(3)] for i in ids}, dur)
            h, _ = TG.qvh_saliency(ann)
            tg = TG.clip_target(ann)
            S = sum(h)
            self.assertEqual(len(tg), sum(1 for v in h if v > 0))
            self.assertAlmostEqual(sum(w for _, _, w in tg), 1.0, delta=TOL)
            self.assertTrue(all(e - s == 2.0 for s, e, _ in tg))
            c = TG.coverage(tg, dur)
            for i in range(T):
                self.assertAlmostEqual(c[i], h[i] / S, delta=TOL)

    def test_flat_and_set(self):
        ann = {"duration": 150, "relevant_clip_ids": [1, 2, 3, 10, 11], "saliency_scores": [[4, 4, 4]] * 5,
               "relevant_windows": [[2, 8], [20, 24]]}
        fl = TG.flat_target(ann)
        self.assertEqual(fl, [(2.0, 8.0, 0.5), (20.0, 24.0, 0.5)])
        self.assertEqual(TG.set_target(ann), fl)
        c = TG.coverage(fl, 150)
        self.assertEqual([i for i, v in enumerate(c) if v > 0], [1, 2, 3, 10, 11])
        self.assertTrue(all(c[i] == 0.5 for i in (1, 2, 3, 10, 11)))
        one = dict(ann, relevant_windows=[[2, 8]])
        self.assertEqual(TG.flat_target(one), [(2.0, 8.0, 1.0)])
        self.assertEqual(TG.set_target(one), [])

    def test_saliency_rule(self):
        # clip 80 >= T = 75: ignored
        ann = ann_from_scores({0: [4, 4, 2], 1: [4, 3, 3], 2: [1, 2, 2], 80: [4, 4, 4]}, 150)
        h, used = TG.qvh_saliency(ann)
        self.assertEqual(used, "vg")
        self.assertEqual(len(h), 75)
        self.assertEqual(h[:3], [2 / 3.0, 1 / 3.0, 0.0])
        self.assertEqual(sum(h[3:]), 0.0)
        fb = ann_from_scores({0: [3, 3, 2], 1: [1, 2, 3]}, 150)
        h, used = TG.qvh_saliency(fb)
        self.assertEqual(used, "vg_fallback_mean")
        self.assertEqual(h[:2], [(8 / 3.0) / 4.0, (6 / 3.0) / 4.0])
        hm, used = TG.qvh_saliency(ann, "mean")
        self.assertEqual(used, "mean")
        self.assertEqual(hm[0], (10 / 3.0) / 4.0)


def random_ann(rng, dur):
    T = int(dur / 2)
    ids = sorted(rng.sample(range(T), rng.randint(1, min(T, 40))))
    return ann_from_scores({i: [rng.randint(0, 4) for _ in range(3)] for i in ids}, dur)


class TestShuf(unittest.TestCase):
    def test_resample_hand(self):
        donor = {"relevant_clip_ids": [12, 10, 11, 13], "saliency_scores": [[3, 3, 3], [0, 0, 0], [1, 1, 1],
                                                                            [4, 4, 4]]}
        # floor(0.5 * 4 / 2) = 1, floor(1.5 * 2) = 3
        self.assertEqual(TG.resample_scores([5, 6], donor), [[1, 1, 1], [4, 4, 4]])
        two = {"relevant_clip_ids": [1, 2], "saliency_scores": [[4, 0, 0], [4, 4, 0]]}
        # floor((k + 0.5) * 2 / 3) = 0, 1, 1
        self.assertEqual(TG.resample_scores([0, 1, 2], two), [[4, 0, 0], [4, 4, 0], [4, 4, 0]])
        ann = ann_from_scores({20: [0, 0, 0], 21: [0, 0, 0], 22: [0, 0, 0]}, 150)
        tg = TG.shuf_target(ann, two)
        # h = 1/3, 2/3, 2/3 on clips 20-22
        self.assertEqual([(s, e) for s, e, _ in tg], [(40.0, 46.0), (42.0, 46.0)])
        self.assertAlmostEqual(tg[0][2], 0.5, delta=TOL)

    def test_own_donor_is_level_stack(self):
        rng = random.Random(7)
        for t in range(200):
            ann = random_ann(rng, rng.choice([150, 148, 126]))
            self.assertEqual(TG.shuf_target(ann, ann), TG.level_stack_target(ann))

    def test_inside_own_clips(self):
        rng = random.Random(8)
        for t in range(300):
            dur = rng.choice([150, 148, 126])
            ann, donor = random_ann(rng, dur), random_ann(rng, 150)
            tg = TG.shuf_target(ann, donor)
            if not tg:
                self.assertTrue(all(sum(s) == 0 for s in TG.resample_scores(ann["relevant_clip_ids"], donor)))
                continue
            self.assertAlmostEqual(sum(w for _, _, w in tg), 1.0, delta=TOL)
            c = TG.coverage(tg, dur)
            own = set(ann["relevant_clip_ids"])
            self.assertTrue(all(c[i] == 0 for i in range(len(c)) if i not in own))

    def test_stratified_derangement(self):
        rng = random.Random(9)
        for t in range(100):
            k = [rng.choice([1, 1, 2, 2, 2, 3, 5, 9]) for _ in range(rng.randint(2, 60))]
            perm = TG.stratified_derangement(k, seed=t)
            self.assertEqual(sorted(perm), list(range(len(k))))
            self.assertTrue(all(perm[i] != i for i in range(len(k))))
            self.assertEqual(perm, TG.stratified_derangement(k, seed=t))
            single = {v for v in k if k.count(v) == 1}
            for i in range(len(k)):                  # donors come from the own stratum or a merged single item
                if k[i] not in single:
                    self.assertTrue(k[perm[i]] == k[i] or k[perm[i]] in single)
        perm = TG.stratified_derangement([1, 1, 4, 6, 6])   # the single 4 joins 6 (|4 - 6| = 2 < 3)
        self.assertEqual(sorted(perm[:2]), [0, 1])
        self.assertEqual(sorted(perm[2:]), [2, 3, 4])

    def test_training_rows(self):
        """20 real train queries: target rows equal to our training data, row by row."""
        data = fixture("qvh_train_shuf20.jsonl")
        self.assertEqual(len(data), 20)
        for d in data:
            tg = TG.shuf_target(d["annotation"], d["donor"])
            got = [(json.dumps([s, e]), w) for s, e, w in tg]
            want = [(r["answer"], r["mt_w"]) for r in d["rows"]]
            self.assertEqual(got, want, f"query {d['qid']}")
            self.assertEqual(len(TG.level_stack(TG.qvh_saliency(d["annotation"])[0])[0]), d["k"])

    def test_training_donors(self):
        """the donors of all 7218 train queries, re-drawn from their level-stack sizes, equal those of our training
        data.
        """
        with open(os.path.join(FIX, "qvh_train_shuf_donors.json"), encoding="utf-8") as f:
            ref = json.load(f)
        qid = ref["qid"]
        self.assertEqual(len(qid), 7218)
        self.assertEqual(qid, sorted(qid))
        perm = TG.stratified_derangement(ref["k"])
        self.assertEqual([qid[p] for p in perm], ref["donor"])
        don = dict(zip(qid, ref["donor"]))
        for d in fixture("qvh_train_shuf20.jsonl"):
            self.assertEqual(don[d["qid"]], d["donor"]["qid"])
            self.assertEqual(ref["k"][qid.index(d["qid"])], d["k"])


class TestTextScores(unittest.TestCase):
    def test_target_hand(self):
        ann = ann_from_scores({3: [4, 4, 2], 0: [1, 2, 2], 80: [4, 4, 4]}, 150)     # clip 80 >= T = 75: not written
        self.assertEqual(TG.text_score_target(ann), "The highlight timestamps are in the 1, 7 seconds. "
                                                     "Their saliency scores are 1.7, 3.3.")
        p = TG.text_score_prompt("  A man   talks to the camera. ")
        self.assertTrue(p.startswith("You are given a video from the QVHighlights dataset."))
        self.assertIn("the sentence query: 'A man talks to the camera'. Please return", p)

    def test_parse_hand(self):
        one = "There are 2 highlight moments in the 1, 3, 5 second. Their saliency scores are 1.0, 2.0, 3.0."
        # the first 2 of each list
        self.assertEqual(TG.parse_text_scores(one, 10.0), [1.0, 2.0, 0.0, 0.0, 0.0])
        rep = "The highlight timestamps are in the 1, 2, 9, 11 seconds. Their saliency scores are 1.0, 3.0, 2.0, 4.0."
        # 1 and 2 -> clip 0; 11 > duration
        self.assertEqual(TG.parse_text_scores(rep, 10.0), [2.0, 0.0, 0.0, 0.0, 2.0])
        lines = ("Highlight 1: at 21 second, score 2.5.\nHighlight 2: at 23 second, score 3.0.\n"
                 "Highlight 3: at 5 second, score 1.0.")
        # one per line; times <= 10 dropped
        self.assertEqual(TG.timechat_parse(lines), ([21.0, 23.0], [2.5, 3.0]))
        self.assertEqual(TG.parse_text_scores(lines, 30.0)[9:13], [0.0, 2.5, 3.0, 0.0])
        self.assertEqual(TG.parse_text_scores("no answer", 30.0), [0.0] * 15)

    def test_round_trip(self):
        rng = random.Random(10)
        for t in range(200):
            dur = rng.choice([150, 148, 126])
            ann = random_ann(rng, dur)
            want = [0.0] * int(dur / 2)
            for c, s in zip(ann["relevant_clip_ids"], ann["saliency_scores"]):
                want[c] = float(f"{sum(s) / 3:.1f}")
            self.assertEqual(TG.parse_text_scores(TG.text_score_target(ann), float(dur)), want)

    def test_training_rows(self):
        """20 real train queries: instruction and target text equal to our training data; TimeChat's parse of the
        target.
        """
        data = fixture("qvh_train_txt20.jsonl")
        self.assertEqual(len(data), 20)
        for d in data:
            a = d["annotation"]
            self.assertEqual(TG.text_score_prompt(a["query"]), d["prompt"], f"query {d['qid']}")
            self.assertEqual(TG.text_score_target(a), d["answer"], f"query {d['qid']}")
            self.assertEqual(TG.parse_text_scores(d["answer"], float(a["duration"])), d["clip_scores"],
                             f"query {d['qid']}")


@unittest.skipUnless(os.environ.get("TRIAD_TARGET_SAMPLES"), "TRIAD_TARGET_SAMPLES not set")
class TestAgainstTrainingRows(unittest.TestCase):
    FN = {"level": TG.level_stack_target, "fifo": TG.fifo_target, "clip": TG.clip_target, "flat": TG.flat_target,
          "set": TG.set_target}

    def test_rows(self):
        n = 0
        with open(os.environ["TRIAD_TARGET_SAMPLES"], encoding="utf-8") as f:
            lines = [line for line in f if line.strip()]
        for line in lines:
            d = json.loads(line)
            for kind, rows in d["rows"].items():
                tg = self.FN[kind](d["annotation"])
                got = [(json.dumps([s, e]), w) for s, e, w in tg]
                want = [(r["answer"], r["mt_w"]) for r in rows]
                self.assertEqual(got, want, f"query {d.get('qid')} {kind}")
            n += 1
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
