"""scripts/eval_greedy.py without a GPU or a video: answer parsing, prompt, IoU and frame plan.

tests/fixtures/greedy_*.jsonl hold five invented queries (video_000 to video_004).
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import eval_greedy as eg  # noqa: E402

FIXTURES = os.path.join(HERE, "fixtures")


class TestEvalGreedy(unittest.TestCase):
    def test_parser_cases(self):
        gt, duration = [[10.0, 20.0]], 60.0
        cases = [
            ("<answer>10 to 20</answer>", [10, 20], True),
            ("<answer> 10.5 to 19.5 </answer>", [10, 20], True),   # half to even: 10.5 -> 10, 19.5 -> 20
            ("<answer>11.5 - 20.5</answer>", [12, 20], True),
            ("<answer>0:10 to 0:20</answer>", [10, 20], True),
            ("<answer>1:00:05 to 1:00:09</answer>", [3605, 3609], True),
            ("<answer>from 10 until 20</answer>", [10, 20], True),
            ("<answer>3 to 4</answer> later <answer>10 to 20</answer>", [3, 4], True),
            ("<answer>the event never happens</answer>", [70, 80], False),   # no answer: duration + 10, + 20
            ("10 to 20", [10, 20], True),
        ]
        for text, pred, ok in cases:
            s = eg.score_answer(text, gt, duration)
            self.assertEqual((s["pred"], s["parse_ok"]), (pred, ok), msg=text)
        self.assertEqual(eg.score_answer("<answer>15 to 25</answer>", gt, duration)["iou"], round(5 / 15, 4))
        self.assertEqual(eg.score_answer("<answer>nothing</answer>", gt, duration)["iou"], 0.0)

    def test_prompt(self):
        p = eg.build_prompt("  A man   opens the door. ")
        self.assertTrue(p.startswith('To accurately pinpoint the event "A man opens the door" in the video'))

    def test_fixture(self):
        """Spans, IoUs (1, 1/3, 7/10, 0, 0), frame counts (2 fps, at most 768) and pixel caps worked out by hand."""
        board = eg.load_board(os.path.join(FIXTURES, "greedy_board.jsonl"))
        with open(os.path.join(FIXTURES, "greedy_preds.jsonl"), encoding="utf-8") as f:
            preds = {r["qid"]: r for r in map(json.loads, f)}
        self.assertEqual(len(board), 5)
        for b in board:
            r = preds[b["qid"]]
            self.assertEqual(eg.build_prompt(b["query"]), r["prompt"])
            s = eg.score_answer(r["text"], b["gt"], b["duration"])
            self.assertEqual((s["pred"], s["iou"], s["parse_ok"]), (r["pred"], r["iou"], r["parse_ok"]))
            v = r["video_info"]
            n, size, cap, _ = eg.frame_plan(v["src_total_frames"], v["src_fps"], *v["src_hw"], eg.PRESETS["anet"])
            self.assertEqual((n, list(size)), (v["nframes"], v["resized_hw"]))
            self.assertAlmostEqual(cap, v["frame_max_pixels"], delta=1e-6)


if __name__ == "__main__":
    unittest.main()
