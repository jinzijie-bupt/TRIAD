"""Tree engine against the plain transformers forward on a tiny random Qwen3-VL, in float64 on the CPU."""
import importlib.util
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)


def _have_qwen3vl():
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        return False
    try:
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration  # noqa: F401
        return True
    except Exception:
        return False


HAVE = _have_qwen3vl()
TOL = 1e-9
VID, IMG, VS, VE = 500, 501, 502, 503
T_FR, H_P, W_P, PATCH = 3, 4, 4, 4          # video grid (temporal patches, height / width patches), patch size


def tiny_model(seed=0):
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    torch.manual_seed(seed)
    c = Qwen3VLConfig(video_token_id=VID, image_token_id=IMG, vision_start_token_id=VS, vision_end_token_id=VE)
    t = c.text_config
    t.vocab_size, t.hidden_size, t.intermediate_size, t.num_hidden_layers = 512, 128, 256, 2
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 32
    rp = dict(getattr(t, "rope_parameters", None) or {"rope_type": "default", "rope_theta": 10000.0})
    rp.update(mrope_section=[6, 5, 5], mrope_interleaved=True)
    t.rope_parameters = rp
    v = c.vision_config
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 2, 64, 128, 2, 128
    v.patch_size, v.temporal_patch_size, v.spatial_merge_size, v.deepstack_visual_indexes = PATCH, 2, 2, [0, 1]
    v.num_position_embeddings = 16
    m = Qwen3VLForConditionalGeneration(c).to(torch.float64).eval()
    return m


def add_bias(model, bias):
    import torch

    class Head(torch.nn.Module):
        def __init__(self, lin, b):
            super().__init__()
            self.lin = lin
            self.register_buffer("b", b)

        def forward(self, x):
            return self.lin(x) + self.b.to(x.dtype)

    model.lm_head = Head(model.lm_head, bias)


@unittest.skipUnless(HAVE, "needs torch and transformers with Qwen3-VL")
class TestTreeEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from synthetic import SynthTokenizer
        from triad.grammar import Grammar
        from triad.tree_engine import TreeEngine
        cls.torch = torch
        cls.tok = SynthTokenizer()
        cls.g = g = Grammar(cls.tok)
        cls.model = m = tiny_model(0)
        bias = torch.zeros(512, dtype=torch.float64)
        bias[list(g.DIG)] = 7.0
        bias[[g.TO, g.SP] + list(g.END) + list(g.ANS)] = 8.0
        bias[g.DOT] = 6.0
        bias[sorted(g.EOS)] = 6.0
        add_bias(m, bias)
        gen = torch.Generator().manual_seed(1)
        cls.pix = torch.randn(T_FR * H_P * W_P, 3 * 2 * PATCH * PATCH, generator=gen, dtype=torch.float64)
        cls.grid = torch.tensor([[T_FR, H_P, W_P]])
        ids = cls.tok.ids
        sysp = [ids["Q"], ids[":"], ids["\n"]]
        video = []
        for f in range(T_FR):   # Qwen3-VL layout: a timestamp, then each frame between vision start / end
            video += [ids[str(f)], ids["x"], VS] + [VID] * (H_P * W_P // 4) + [VE]
        texts = {"recall": [ids["Q"], ids["y"], ids["x"]], "set": [ids["Q"], ids["x"], ids["x"], ids["y"]],
                 "highlight": [ids["y"], ids["Q"]]}
        queries = {0: [ids["x"], ids["y"], ids["\n"]], 1: [ids["y"], ids["y"], ids["\n"], ids["x"]]}
        cls.anchors = {(q, mname): sysp + video + qt + texts[mname] + list(g.ANS) for q,
                       qt in queries.items() for mname in texts}
        cls.eng = TreeEngine(model=m, device="cpu", dtype=torch.float64, attn="torch", topk=20, eos=sorted(g.EOS),
                             n_open=len(g.ANS), max_tokens_fwd=64, max_reqs_fwd=7)

    def ref_logprobs(self, seq, n_last):
        torch = self.torch
        x = torch.tensor([seq])
        mm = (x == VID).int() * 2
        with torch.inference_mode():
            lo = self.model(input_ids=x, pixel_values_videos=self.pix, video_grid_thw=self.grid, mm_token_type_ids=mm,
                            logits_to_keep=n_last).logits[0].to(torch.float64)
        return torch.log_softmax(lo, -1)

    def cmp(self, d, greedy, ref_lp, msg):
        torch = self.torch
        v, i = torch.topk(ref_lp, 20)
        ref = {int(a): float(b) for a, b in zip(i, v)}
        self.assertEqual(int(torch.argmax(ref_lp)), greedy, msg)
        common = set(ref) & set(d)
        self.assertGreaterEqual(len(common), 19, msg)
        self.assertLessEqual(max(abs(ref[t] - d[t]) for t in common), TOL, msg)

    def test_positions_nodes_and_self_check(self):
        torch = self.torch
        g, eng = self.g, self.eng
        G = eng.prefill("v0", self.anchors, self.pix, self.grid)
        for key, A in self.anchors.items():
            x = torch.tensor([A])
            mm = (x == VID).int() * 2
            pos, _ = self.model.model.get_rope_index(x, mm_token_type_ids=mm, video_grid_thw=self.grid)
            self.assertEqual([int(p) for p in pos[:, 0, -1]], [G["maps"][key]["p_last"]] * 3, key)
            lp = self.ref_logprobs(A, len(g.ANS) + 1)
            # stored anchor distributions (answer-prefix positions and the root node)
            for j in range(len(g.ANS) + 1):
                d, gr = G["maps"][key]["last"][j]
                self.cmp(d, gr, lp[j], (key, "anchor", j))
        D = g.DIG
        nodes = [((0, "recall"), (), 3), ((0, "recall"), (D[1],), 1), ((1, "set"), (D[1], D[2]), 4),
                 ((1, "highlight"), (D[3], g.DOT, D[5]), 3), ((0, "set"), (D[1], D[0], g.TO, g.SP), 4),
                 ((1, "recall"), (D[2], g.DOT, D[5], g.TO, g.SP, D[3]), 3), ((0, "highlight"), (D[2],), 4)]
        got = eng.run_nodes([("v0", key, n, k) for key, n, k in nodes])
        for (key, n, k), (pid, cached, toks, lps) in zip(nodes, got):
            A = self.anchors[key]
            self.assertEqual(pid, A + list(n))
            self.assertEqual(cached, len(A))
            self.assertTrue(1 <= len(lps) <= k and len(toks) == len(lps))
            lp = self.ref_logprobs(A + list(n) + toks[:-1], len(lps))
            for j in range(len(lps)):
                self.cmp(lps[j], toks[j], lp[j], (key, n, j))
        worst, bad = eng.self_check("v0", (0, "recall"), [(), (D[1],), (D[1], D[0]), (D[1], D[0], g.TO)], self.pix,
                                    self.grid, tol=1e-9)
        self.assertEqual(bad, [])
        self.assertLessEqual(worst, TOL)
        o = eng.generate([dict(kind="open", gid="v0", map=(0, "recall"))])[0]
        self.assertEqual(o.prompt_token_ids, self.anchors[(0, "recall")][:-len(g.ANS)])
        eng.release("v0")

    def test_maps_equal_plain_forward(self):
        torch = self.torch
        from triad.enumeration import exact_map
        from triad.batching import BatchCoord
        from triad.tree import read_group, run_groups
        g, eng, model = self.g, self.eng, self.model
        # the tree is bounded by the grammar (values <= duration), not by eps
        cfg = dict(max_dec=1, eps=1e-12, m_max=6)
        dur = 6.0
        coord = BatchCoord(eng)
        res = {}

        def start(item, done):
            read_group(coord, eng, "v1", self.anchors, dur, cfg, exact_map, g, g.ANS, self.pix, self.grid,
                       on_done=done)

        def emit(item, r):
            eng.release("v1")
            res.update(r)

        n_pref = eng.n_prefill
        run_groups(["v1"], 1, coord, start, emit)
        self.assertEqual(eng.n_prefill, n_pref + 1)                 # six maps, one prefill
        self.assertLess(coord.n_calls, sum(v[1]["stats"]["rounds"] for v in res.values()))

        test = self

        # reference oracle: plain forward of anchor + node (+ greedy tokens) for every step of every request
        class Ref:
            def __init__(self, A):
                self.A, self.cache, self.n_req = list(A), {}, 0

            def run(self, nodes, k):
                for n in nodes:
                    self.n_req += 1
                    cur = tuple(n)
                    for step in range(k):
                        lp = test.ref_logprobs(self.A + list(cur), 1)[0]
                        v, i = torch.topk(lp, 20)
                        self.cache[cur] = ({int(a): float(b) for a, b in zip(i, v)}, None)
                        gr = int(torch.argmax(lp))
                        if gr in g.EOS:
                            break
                        cur = cur + (gr,)

        n_entries = 0
        for key in [(0, "recall"), (1, "highlight")]:
            st, mp = res[key][0], res[key][1]
            self.assertEqual(st, "ok")
            ref = exact_map(Ref(self.anchors[key]), g, dur, cfg)
            self.assertEqual(mp["entry_str"], ref["entry_str"], key)
            # relative: the random model puts little mass on well-formed answers
            for x, y in zip(mp["entries"], ref["entries"]):
                self.assertLessEqual(abs(x[2] - y[2]), TOL * abs(y[2]) + 1e-300, key)
                self.assertLessEqual(abs(x[3] - y[3]), TOL * abs(y[3]) + 1e-300, key)
            for k_ in ("mass_entries", "mass_exact", "mass_pruned", "identity"):
                self.assertLessEqual(abs(mp[k_] - ref[k_]), TOL, (key, k_))
            self.assertEqual(set(mp["pruned"]), set(ref["pruned"]))
            self.assertEqual(mp["stats"]["requests"], ref["stats"]["requests"])
            n_entries += len(mp["entries"])
        self.assertGreater(n_entries, 100)


if __name__ == "__main__":
    unittest.main()
