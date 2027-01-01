"""data/prepare_data.py on two hand-written annotation files."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
import prepare_data as PD  # noqa: E402

ANET = {
    "v_000": {"duration": 60.0, "timestamps": [[0, 12.5], [30.0, 58.0]], "sentences": [" A man  waves. ", "He sits."]},
    "v_001": {"duration": 20.0, "timestamps": [[4.0, 4.0]], "sentences": ["A dog barks."]},
}


class TestPrepareData(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def path(self, name, text=None):
        p = os.path.join(self.dir.name, name)
        if text is not None:
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
        return p

    def run_main(self, *args):
        old, sys.argv = sys.argv, ["prepare_data.py", *args]
        try:
            PD.main()
        finally:
            sys.argv = old

    def test_activitynet_sft_and_rl_rows(self):
        out = self.path("anet.jsonl")
        self.run_main("--anet", self.path("train.json", json.dumps(ANET)), "--out", out)
        rows = PD.read_jsonl(out)
        # the empty window of v_001 is skipped
        self.assertEqual([r["problem_id"] for r in rows], ["anet:v_000:0", "anet:v_000:1"])
        self.assertTrue(rows[0]["problem"].startswith('<video>To accurately pinpoint the event "A man waves" in'))
        self.assertEqual(rows[0]["answer"], "[0.0, 12.5]")
        self.assertEqual(rows[0]["videos"][0], dict(path="activitynet/v_000.mp4", fps=2.0, max_frames=768,
                                                    total_pixels=14680064))

    def test_charades_rows(self):
        anno = self.path("sta.txt", "VID00 1.5 9.0##person opens a door.\nVID01 0.0 6.9##person reads a book.\n")
        table = self.path("sta.csv", "id,subject,length\nVID00,S1,31.2\nVID01,S2,28.0\n")
        rows = PD.charades_rows(anno, table)
        self.assertEqual([(r["problem_id"], r["answer"], r["duration"]) for r in rows],
                         [("sta:VID00:0", "[1.5, 9.0]", 31.2), ("sta:VID01:1", "[0.0, 6.9]", 28.0)])
        self.assertEqual((rows[0]["videos"][0]["fps"], rows[0]["videos"][0]["max_frames"]), (4.0, 160))

    def test_soft_target_rows(self):
        anno, out, board = self.path("train.json", json.dumps(ANET)), self.path("soft.jsonl"), self.path("board.jsonl")
        preds = self.path("preds.jsonl", '{"qid": 0, "status": "ok", "parse_ok": true, "pred": [1, 13]}\n'
                                         '{"qid": 1, "status": "ok", "parse_ok": false, "pred": [70, 80]}\n')
        self.run_main("--anet", anno, "--out", out, "--board", board, "--greedy", preds)
        rows = PD.read_jsonl(out)
        self.assertEqual(len(rows), 1)   # query 1 has no parsed answer
        self.assertEqual([rows[0][k] for k in ("answer", "mt_kind", "mt_k", "mt_w")], ["[1, 13]", "p1", 1, 1.0])
        self.assertEqual(PD.read_jsonl(board)[0], dict(qid=0, vid="v_000", query="A man waves", duration=60.0,
                                                       relevant_windows=[[0.0, 12.5]], video="activitynet/v_000.mp4"))

    def test_relative_paths(self):
        row = dict(source="ab1_sta", problem_id="ab1:x:0", label="A",
                   videos=[dict(path="/data/charades_v1/X.mp4", fps=4)])
        new, bad = PD.convert(row, PD.DIR_MAP, set(PD.DROP), False)
        self.assertEqual(new, dict(source="sta", problem_id="x:0", videos=[dict(path="charades/X.mp4", fps=4)]))
        self.assertEqual(bad, [])
        self.assertEqual(PD.convert(dict(path="/data/other/X.mp4"), PD.DIR_MAP, set(), False)[1], ["/data/other/X.mp4"])


if __name__ == "__main__":
    unittest.main()
