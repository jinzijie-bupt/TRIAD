"""exact_map against brute force, the mass identity, and the vLLM oracle over a fake engine (numpy only)."""
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from triad.grammar import Grammar, parse_answer  # noqa: E402
from triad.enumeration import exact_map  # noqa: E402
from triad.oracles import VLLMOracle  # noqa: E402
from triad.batching import BatchCoord, BatchedOracle, run_batched  # noqa: E402
from synthetic import SynthTokenizer, SynthLM, SynthOracle, FakeLLM, SP, brute_force, string_prob, VOCAB  # noqa: E402

TOK = SynthTokenizer()
G = Grammar(TOK)
EXACT = dict(bin_from=0, end_rep1=False)


def emap(seed, D, cfg, topk=len(VOCAB), full_tail=True):
    return exact_map(SynthOracle(SynthLM(seed), topk=topk, full_tail=full_tail, eos=G.EOS), G, D, cfg)


class TestGrammar(unittest.TestCase):
    def test_layout_and_parse(self):
        self.assertEqual(TOK.encode("<answer>12.5 to 30</answer>"), G.ANS + G.answer_tokens("12.5", "30"))
        self.assertEqual(parse_answer(G, G.answer_tokens("3", "4.25")), ("3", "4.25"))
        self.assertIsNone(parse_answer(G, G.answer_tokens("03", "4")))   # leading zero is not canonical
        self.assertIsNone(parse_answer(G, G.num("3") + [G.TO] + G.num("4") + G.END))   # missing " "


class TestMassIdentity(unittest.TestCase):
    def test_identity_exact_tail(self):
        """exact + approx + pruned = 1 with the out-of-top-k tail taken from the full distribution (independent of the
        top-k sum).
        """
        for seed, D, cfg, k in [(1, 12, dict(EXACT, max_dec=0, eps=1e-6), 8), (2, 6, dict(max_dec=2, eps=1e-6), 20),
                                (3, 30, dict(max_dec=1, eps=1e-5), 12),
                                (4, 40, dict(EXACT, max_dec=2, eps=1e-6, grid=2), 10),
                                (5, 6, dict(max_dec=2, eps=1e-6, m_max=3), 20)]:
            mp = emap(seed, D, cfg, topk=k, full_tail=True)
            tot = mp["mass_exact"] + mp["mass_rep"] + mp["mass_approx"] + mp["mass_pruned"]
            self.assertAlmostEqual(tot, 1.0, delta=1e-12, msg=(seed, cfg))
            self.assertAlmostEqual(mp["identity"], 1.0, delta=1e-12)
            if k < len(VOCAB):
                self.assertGreater(mp["pruned"].get("tail", 0.0), 0.0)

    def test_identity_subtracted_tail(self):
        mp = emap(6, 12, dict(EXACT, max_dec=1, eps=1e-6), topk=10, full_tail=False)
        self.assertAlmostEqual(mp["identity"], 1.0, delta=1e-12)

    def test_exact_mode_has_no_rep_mass(self):
        mp = emap(7, 12, dict(EXACT, max_dec=1, eps=1e-7))
        self.assertEqual(mp["mass_rep"], 0.0)
        self.assertEqual(mp["mass_approx"], 0.0)


class TestBruteForce(unittest.TestCase):
    def check(self, seed, D, max_dec):
        lm = SynthLM(seed)
        cfg = dict(EXACT, max_dec=max_dec, eps=0.0, cover=2.0, m_max=10 ** 9)
        mp = exact_map(SynthOracle(lm, topk=len(VOCAB), eos=G.EOS), G, D, cfg)
        bf = brute_force(lm, G, mp["hi"], max_dec)
        got = {tuple(k): x[2] for k, x in zip(mp["entry_str"], mp["entries"])}
        self.assertEqual(set(got), {k for k, v in bf.items() if v > 0})
        for k, v in bf.items():
            self.assertAlmostEqual(got[k], v, delta=1e-15 + 1e-12 * v, msg=k)
        # with the full vocabulary and eps 0 nothing is lost except non-grammar continuations
        self.assertNotIn("tail", mp["pruned"])
        self.assertNotIn("eps", mp["pruned"])
        self.assertNotIn("unexpanded_s", mp["pruned"])
        self.assertAlmostEqual(mp["mass_entries"], sum(bf.values()), delta=1e-12)

    def test_integers(self):
        self.check(11, 12, 0)

    def test_one_decimal(self):
        self.check(12, 4, 1)


class TestSelection(unittest.TestCase):
    def test_top_m_and_eps(self):
        lm = SynthLM(21)
        full = exact_map(SynthOracle(lm, eos=G.EOS), G, 12, dict(EXACT, max_dec=0, eps=0.0, cover=2.0, m_max=10 ** 9))
        for M in (1, 3, 5):
            mp = exact_map(SynthOracle(lm, eos=G.EOS), G, 12, dict(EXACT, max_dec=0, eps=0.0, cover=2.0, m_max=M))
            self.assertEqual(mp["n_start_expanded"], M)
            ps = sorted((m for _, m in mp["p_start"]), reverse=True)
            self.assertAlmostEqual(mp["pruned"]["unexpanded_s"], sum(ps[M:]), delta=1e-14)
            starts = {s for s, _ in mp["entry_str"]}
            top = sorted(mp["p_start"], key=lambda x: -x[1])[:M]
            self.assertTrue({float(s) for s in starts} <= {x[0] for x in top})
            fe = {tuple(k): x[2] for k, x in zip(full["entry_str"], full["entries"])}
            for k, x in zip(mp["entry_str"], mp["entries"]):
                self.assertAlmostEqual(x[2], fe[tuple(k)], delta=1e-15)   # entries of the chosen starts are unchanged
        mp = exact_map(SynthOracle(lm, eos=G.EOS), G, 12, dict(EXACT, max_dec=0, eps=1e-3))
        self.assertTrue(all(x[2] >= 0 for x in mp["entries"]))
        self.assertGreater(mp["pruned"].get("eps", 0.0), 0.0)

    def test_binned_exact_parts(self):
        """default reader config (bin_from 2, end_rep1): every exactly walked string's p_exact is its exact
        likelihood.
        """
        reps = []
        for seed, D in ((31, 20), (32, 45)):
            lm = SynthLM(seed, bonus={"digit": 2.0, ".": 2.0, " to": 3.0, " ": 3.0, "</": 3.0, "answer": 3.0,
                                      ">": 3.0})
            mp = exact_map(SynthOracle(lm, eos=G.EOS), G, D, dict(max_dec=2, eps=1e-6))
            n = 0
            for k, x in zip(mp["entry_str"], mp["entries"]):
                if x[3] > 0:
                    ref = string_prob(lm, G, *k)
                    self.assertAlmostEqual(x[3], ref, delta=1e-15 + 1e-10 * ref)
                    n += 1
                self.assertGreaterEqual(x[2] + 1e-15, x[3])
            self.assertGreater(n, 0)
            self.assertGreater(mp["n_start_bins"], 0)
            reps.append(mp["mass_rep"])
            self.assertAlmostEqual(mp["mass_exact"], sum(x[3] for x in mp["entries"]), delta=1e-12)
            self.assertAlmostEqual(mp["identity"], 1.0, delta=1e-12)
        self.assertGreater(max(reps), 0.0)   # some mass was carried by representatives


class TableOracle:
    """oracle of a model that only produces the given answer strings {(S, E): probability} (next-token support only,
    no tail).
    """

    def __init__(self, answers):
        self.seqs = [(G.answer_tokens(s, e), p) for (s, e), p in answers.items()]
        self.cache = {}

    def run(self, nodes, k):
        for n in nodes:
            n = tuple(n)
            d = {}
            for seq, p in self.seqs:
                if len(seq) > len(n) and tuple(seq[:len(n)]) == n:
                    d[seq[len(n)]] = d.get(seq[len(n)], 0.0) + p
            tot = sum(d.values())
            self.cache[n] = ({t: math.log(v / tot) for t, v in d.items()} if tot > 0 else {min(G.EOS): 0.0}, 0.0)


class TestRepresentativeApproximation(unittest.TestCase):
    """the documented approximation of the default walk, on a model that only answers "0.10 to 2" (0.6) and "0.11 to
    4" (0.4).
    """
    ANS = {("0.10", "2"): 0.6, ("0.11", "4"): 0.4}

    def test_default_borrows_the_representative_continuation(self):
        mp = exact_map(TableOracle(self.ANS), G, 10, dict(max_dec=2, eps=1e-6))   # default: bin_from 2, end_rep1 True
        # one interval: start bin 0.1 -> the representative's end
        self.assertEqual(mp["entry_str"], [["0.10", "2"]])
        s, e, p, pe = mp["entries"][0]
        self.assertEqual((s, e), (0.1, 2.0))
        self.assertAlmostEqual(p, 1.0, delta=1e-12)                # the whole 0.1-s start bin mass
        self.assertAlmostEqual(pe, 0.6, delta=1e-12)               # the string's own probability
        self.assertAlmostEqual(mp["mass_exact"], 0.6, delta=1e-12)
        self.assertAlmostEqual(mp["mass_rep"], 0.4, delta=1e-12)   # carried by the borrowed continuation
        self.assertAlmostEqual(mp["identity"], 1.0, delta=1e-12)

    def test_exact_walk_recovers_the_strings(self):
        mp = exact_map(TableOracle(self.ANS), G, 10, dict(EXACT, max_dec=2, eps=1e-6))
        got = {tuple(k): (x[2], x[3]) for k, x in zip(mp["entry_str"], mp["entries"])}
        self.assertEqual(set(got), {("0.10", "2"), ("0.11", "4")})
        for k, (p, pe) in got.items():
            self.assertAlmostEqual(p, self.ANS[k], delta=1e-12)
            self.assertAlmostEqual(pe, self.ANS[k], delta=1e-12)
        self.assertAlmostEqual(mp["mass_rep"], 0.0, delta=1e-12)
        self.assertAlmostEqual(mp["identity"], 1.0, delta=1e-12)


class TestVLLMOracle(unittest.TestCase):
    PREFIX = "Q:<answer>"

    def test_fake_engine_equals_direct(self):
        lm = SynthLM(41)
        cfg = dict(max_dec=1, eps=1e-6)
        m1 = exact_map(SynthOracle(lm, topk=12, full_tail=False, eos=G.EOS), G, 15, cfg)
        fl = FakeLLM(lm, TOK, self.PREFIX, eos=G.EOS)
        orc = VLLMOracle(fl, self.PREFIX, TOK, topk=12, sp_factory=SP)
        m2 = exact_map(orc, G, 15, cfg)
        self.assertEqual(m1["entry_str"], m2["entry_str"])
        self.assertEqual([x[:4] for x in m1["entries"]], [x[:4] for x in m2["entries"]])
        self.assertEqual(orc.anchor_ids, TOK.encode(self.PREFIX))
        self.assertAlmostEqual(m2["identity"], 1.0, delta=1e-12)

    def test_cross_query_batching(self):
        lms = [SynthLM(50 + i) for i in range(4)]
        cfg = dict(max_dec=1, eps=1e-6)
        seq = []
        for lm in lms:
            fl = FakeLLM(lm, TOK, self.PREFIX, eos=G.EOS)
            seq.append(exact_map(VLLMOracle(fl, self.PREFIX, TOK, topk=12, sp_factory=SP), G, 10, cfg))

        # one engine serving queries of different synthetic models (selected by a query marker in the prompt)
        class Multi:
            def __init__(self):
                self.calls = 0

            def generate(self, reqs, sampling_params=None, use_tqdm=False):
                self.calls += 1
                outs = []
                for r, sp in zip(reqs, sampling_params):
                    i = int(r["marker"])
                    outs += FakeLLM(lms[i], TOK, self.PREFIX_, eos=G.EOS).generate([r], sp)
                return outs

        eng = Multi()
        eng.PREFIX_ = self.PREFIX
        coord = BatchCoord(eng)

        class Marked(BatchedOracle):
            def _req(self, node):
                r = super()._req(node)
                r["marker"] = self.marker
                return r

        res = {}

        def process(i):
            o = Marked(coord, self.PREFIX, TOK, topk=12, sp_factory=SP)
            o.marker = i
            return exact_map(o, G, 10, cfg)

        def emit(ok, i, r, tb):
            self.assertTrue(ok, tb)
            res[i] = r

        run_batched(range(4), 3, coord, process, emit)
        for i in range(4):
            self.assertEqual(res[i]["entry_str"], seq[i]["entry_str"])
            self.assertEqual([x[:4] for x in res[i]["entries"]], [x[:4] for x in seq[i]["entries"]])
        self.assertLess(coord.n_calls, sum(m["stats"]["rounds"] for m in seq))


if __name__ == "__main__":
    unittest.main()
