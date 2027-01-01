"""Template reader: grammar checks, brute force, free and fixed ends, answer parsers, greedy anchor (numpy only).

The test of TimeLens's own parser runs only if the TimeLens repository is installed.
"""
import hashlib
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from triad.grammar import Grammar  # noqa: E402
from triad.enumeration import exact_map  # noqa: E402
from triad.oracles import VLLMOracle  # noqa: E402
from triad.maps import load_map  # noqa: E402
# noqa: E402
from triad.template import (TemplateGrammar, GrammarError, template_map, parse_template, locate_first_pair,
                            locate_last_to_and, locate_timelens_official, timelens_extract_time, make_locator,
                            TIMELENS_MODULE, prefix_token_count, greedy_anchor, rank_in_map, SEPS)
# noqa: E402
from synthetic import SynthTokenizer, SynthLM, GrammarLM, SynthOracle, FakeLLM, SP, VOCAB, canonical_numbers, topk_of

TV = VOCAB + ["The", " event", " happens", " in", " -", " seconds", " and"]
TOK = SynthTokenizer(TV)
EXACT = dict(bin_from=0, end_rep1=False)
TL = dict(prefix="The event happens in ", sep=" - ", end=" seconds")
BONUS = {"digit": 3.0, ".": 1.0, " to": 2.0, " -": 2.0, " ": 2.0, " seconds": 2.0, "</": 1.0, "answer": 1.0, ">": 1.0}


def lm_of(seed, scale=1.0):
    return SynthLM(seed, bonus=BONUS, scale=scale, vocab=TV)


def tmap(lm, g, D, cfg, topk=len(TV), full_tail=True):
    return template_map(SynthOracle(lm, topk=topk, full_tail=full_tail, eos=g.EOS), g, D, cfg)


def brute_template(lm, g, hi, max_dec):
    """{(S, E): P(S digits, TO, SP, E digits, end)} over all canonical S < E <= hi under the full distribution; free
    end: the last factor is the probability of a token that cannot continue E (not a digit; not "." while E has no
    decimal).
    """
    nums = canonical_numbers(hi, max_dec)
    res = {}
    for s in nums:
        ps, node = 1.0, ()
        for t in g.num(s) + [g.TO]:
            ps *= lm.prob(node, t)
            node = node + (t,)
        for e in nums:
            if float(e) <= float(s):
                continue
            p, n2 = ps, node
            for t in [g.SP] + g.num(e) + ([] if g.free_end else list(g.END)):
                p *= lm.prob(n2, t)
                n2 = n2 + (t,)
            if g.free_end:
                lp = lm.logprobs(n2)
                stop = [t for t in range(len(lp)) if t not in g.D2I and not (t == g.DOT and "." not in e)]
                p *= float(np.exp(lp[stop]).sum())
            res[(s, e)] = p
    return res


class TableLM:
    """next-token distribution of a model that only writes the given token sequences (after the prompt) with the given
    probabilities, each followed by end of text.
    """

    def __init__(self, seqs, eos):
        self.seqs, self.eos, self.nv = [(list(q) + [eos], p) for q, p in seqs], eos, len(TV)

    def logprobs(self, node):
        node = list(node)
        d = np.zeros(self.nv)
        for q, p in self.seqs:
            if len(q) > len(node) and q[:len(node)] == node:
                d[q[len(node)]] += p
        if d.sum() == 0:
            d[self.eos] = 1.0
        with np.errstate(divide="ignore"):
            return np.log(d / d.sum())

    def prob(self, node, t):
        return float(np.exp(self.logprobs(node)[t]))


class TestTemplateGrammar(unittest.TestCase):
    def test_layout(self):
        g = TemplateGrammar(TOK, **TL)
        ids = TOK.encode("The event happens in 12.5 - 17.83 seconds")
        self.assertEqual(ids, g.ANS + g.answer_tokens("12.5", "17.83"))
        self.assertEqual(TOK.decode(g.ANS), "The event happens in ")
        self.assertEqual((g.TO, g.SP, g.END), (TOK.ids[" -"], TOK.ids[" "], [TOK.ids[" seconds"]]))
        f = TemplateGrammar(TOK, "<answer>\n", " to ", None)
        self.assertTrue(f.free_end)
        self.assertEqual(f.answer_tokens("3", "7"), f.num("3") + [f.TO, f.SP] + f.num("7"))

    def test_errors(self):
        with self.assertRaises(GrammarError):    # separator without the trailing space token
            TemplateGrammar(TOK, "x ", " -", None)
        multi = SynthTokenizer(TV + ["12"])      # a tokenizer that merges "12" into one token
        with self.assertRaises(GrammarError) as cm:
            TemplateGrammar(multi, **TL)
        self.assertIn("compositionally", str(cm.exception))

        class TwoTokenDigit(SynthTokenizer):
            def encode(self, s, add_special_tokens=False):
                return [self.ids["7"], self.ids["7"]] if s == "7" else super().encode(s)

        with self.assertRaises(GrammarError) as cm:
            TemplateGrammar(TwoTokenDigit(TV), **TL)
        self.assertIn("digit 7", str(cm.exception))


class TestSameAsAnswerGrammar(unittest.TestCase):
    """The template <answer> S to E </answer> gives the same maps as grammar.Grammar."""

    def test_same_maps(self):
        g0, g1 = Grammar(TOK), TemplateGrammar(TOK, "<answer>", " to ", "</answer>", none="none")
        self.assertEqual((g0.ANS, g0.TO, g0.SP, g0.END, g0.DIG, g0.DOT, g0.NONE, g0.EOS),
                         (g1.ANS, g1.TO, g1.SP, g1.END, g1.DIG, g1.DOT, g1.NONE, g1.EOS))
        for seed, D, cfg, k in [(1, 12, dict(EXACT, max_dec=1, eps=1e-6), 10),
                                (2, 8, dict(max_dec=2, eps=1e-6, end_rep1=True), 20),
                                (3, 8, dict(max_dec=2, eps=1e-6, end_rep1=False), 20),
                                (4, 40, dict(max_dec=2, eps=1e-5, m_max=5, end_rep1=True), 12),
                                (5, 330, dict(EXACT, max_dec=0, eps=1e-4), 12)]:
            # ("<answer>" model; its tokens are the first ids of TV)
            lm = GrammarLM(seed, hi=min(D, 20.0), max_dec=cfg["max_dec"])
            m0 = exact_map(SynthOracle(lm, topk=k, eos=g0.EOS), g0, D, cfg)
            m1 = template_map(SynthOracle(lm, topk=k, eos=g1.EOS), g1, D, cfg)
            for key in ("entries", "entry_str", "approx", "pruned", "p_start", "mass_exact", "mass_rep",
                        "mass_entries", "mass_approx", "mass_pruned", "identity", "n_start_expanded", "n_start_bins",
                        "start_cover", "entropy"):
                self.assertEqual(m0[key], m1[key], msg=(seed, key))
            self.assertEqual(m0["stats"]["requests"], m1["stats"]["requests"])
            self.assertGreater(len(m0["entries"]), 10)

    def test_vllm_oracle_and_map_file(self):
        lm = GrammarLM(41, hi=10.0, max_dec=1)
        g = TemplateGrammar(TOK, "<answer>", " to ", "</answer>", none="none")
        cfg = dict(max_dec=1, eps=1e-6, end_rep1=True)
        m1 = exact_map(SynthOracle(lm, topk=12, full_tail=False, eos=g.EOS), Grammar(TOK), 15, cfg)
        fl = FakeLLM(lm, TOK, "Q:<answer>", eos=g.EOS)
        orc = VLLMOracle(fl, "Q:<answer>", TOK, topk=12, sp_factory=SP)
        m2 = template_map(orc, g, 15, cfg)
        self.assertEqual(m1["entry_str"], m2["entry_str"])
        self.assertEqual(m1["entries"], m2["entries"])
        self.assertGreater(len(m2["entries"]), 10)
        with tempfile.TemporaryDirectory() as d:   # the rows load like any map row
            fn = os.path.join(d, "preds.shard0of1.jsonl")
            with open(fn, "w", encoding="utf-8") as f:
                f.write(json.dumps(dict(m2, vid="v", query="q", status="ok")) + "\n")
            C, P = load_map(fn, {("v", "q"): {"qid": 1}})[1]
            self.assertEqual(len(C), sum(1 for x in m2["entries"] if x[1] > x[0]))
            self.assertAlmostEqual(float(P.sum()), 1.0, delta=1e-12)


class TemplateLM(SynthLM):
    """dense model of a template answer (after the prefix): seeded noise (scale) + `allowed` on the tokens that keep
    "S sep E end" well formed with S, E <= hi and at most max_dec decimals, + `close` on the closing tokens once a
    number is complete. With a free end the closing tokens after E are " seconds", "\\n", end of text and (once E
    has a decimal) "."; deterministic in (seed, node).
    """

    def __init__(self, seed, g, hi, max_dec, scale=1.5, allowed=8.0, close=1.0):
        super().__init__(seed, bonus={}, scale=scale, vocab=TV)
        self.g = g
        self.hi = float(hi)
        self.max_dec = int(max_dec)
        self.allowed = float(allowed)
        self.close = float(close)

    def _allowed(self, node):
        g, ids = self.g, TOK.ids
        state, num, j = "s", "", 0
        for t in node:
            if state in ("s", "e"):
                if t in g.D2I:
                    num += str(g.D2I[t])
                elif t == g.DOT and not (state == "e" and g.free_end and "." in num):
                    num += "."
                elif state == "s" and t == g.TO:
                    state = "sp"
                elif state == "e" and not g.free_end and t == g.END[0]:
                    state, j = ("end", 1) if len(g.END) > 1 else ("z", 0)
                elif state == "e" and g.free_end:
                    state = "z"
                else:
                    return [], []
            elif state == "sp":
                state, num = ("e", "") if t == g.SP else ("x", "")
            elif state == "end":
                if t != g.END[j]:
                    return [], []
                j += 1
                state = "z" if j == len(g.END) else "end"
            else:
                return [], []
        if state in ("s", "e"):
            ip, dot, dp = num.partition(".")
            al = []
            for d in range(10):
                ok = (len(dp) < self.max_dec) if dot else (ip != "0" and float(ip + str(d)) <= self.hi)
                if ok:
                    al.append(g.DIG[d])
            if ip and not dot and self.max_dec > 0:
                al.append(g.DOT)
            cl = []
            if ip and not (dot and not dp):
                if state == "s":
                    cl = [g.TO]
                elif not g.free_end:
                    cl = [g.END[0]]
                else:
                    cl = [ids[" seconds"], ids["\n"], ids["<|im_end|>"]] + ([g.DOT] if dot else [])
            return al + cl, cl
        return {"sp": [g.SP], "end": [g.END[j]] if state == "end" else [], "z": [ids["<|im_end|>"]]}.get(state,
                                                                                                         []), []

    def logprobs(self, node):
        node = tuple(node)
        if node not in self._memo:
            h = int.from_bytes(hashlib.sha256(repr((self.seed, "t", node)).encode()).digest()[:8], "little")
            z = np.random.default_rng(h).normal(0.0, self.scale, self.nv)
            al, cl = self._allowed(node)
            for t in al:
                z[t] += self.allowed
            for t in cl:
                z[t] += self.close
            z = z - z.max()
            self._memo[node] = z - math.log(np.exp(z).sum())
        return self._memo[node]


class TestBruteForce(unittest.TestCase):
    def check(self, g, lm, D, max_dec, min_mass):
        mp = tmap(lm, g, D, dict(EXACT, max_dec=max_dec, eps=0.0, cover=2.0, m_max=10 ** 9))
        bf = brute_template(lm, g, mp["hi"], max_dec)
        got = {tuple(k): x[2] for k, x in zip(mp["entry_str"], mp["entries"])}
        self.assertEqual(set(got), {k for k, v in bf.items() if v > 0})
        for k, v in bf.items():
            self.assertAlmostEqual(got[k], v, delta=1e-15 + 1e-12 * v, msg=k)
        self.assertNotIn("tail", mp["pruned"])
        self.assertNotIn("eps", mp["pruned"])
        self.assertNotIn("unexpanded_s", mp["pruned"])
        self.assertAlmostEqual(mp["identity"], 1.0, delta=1e-12)
        self.assertGreater(mp["mass_entries"], min_mass)

    def test_fixed_end(self):
        g = TemplateGrammar(TOK, **TL)
        self.check(g, lm_of(11), 10, 0, 0.0)               # random model: small but exact masses
        self.check(g, TemplateLM(12, g, 10, 0), 10, 0, 0.2)
        self.check(g, TemplateLM(13, g, 3, 1), 3, 1, 0.2)

    def test_free_end(self):
        g = TemplateGrammar(TOK, "The event happens in ", " - ", None)
        self.check(g, lm_of(14), 10, 0, 0.0)
        self.check(g, TemplateLM(15, g, 10, 0), 10, 0, 0.2)
        self.check(g, TemplateLM(16, g, 3, 1), 3, 1, 0.2)
        g = TemplateGrammar(TOK, "<answer>\n", " to ", None)
        self.check(g, TemplateLM(17, g, 2, 2), 2, 2, 0.05)


class TestMassIdentity(unittest.TestCase):
    def test_identity(self):
        for end in (" seconds", None):
            g = TemplateGrammar(TOK, "The event happens in ", " - ", end)
            for seed, D, cfg, k, ft in [(21, 12, dict(EXACT, max_dec=0, eps=1e-6), 8, True),
                                        (22, 6, dict(max_dec=2, eps=1e-6), 20, True),
                                        (23, 30, dict(max_dec=1, eps=1e-5, end_rep1=True), 12, True),
                                        (24, 6, dict(max_dec=2, m_max=3), 20, False),
                                        (25, 400, dict(EXACT, max_dec=2, eps=1e-5), 10, True),
                                        (26, 20, dict(max_dec=2, eps=1e-6), 6, True)]:
                for lm in (lm_of(seed), TemplateLM(seed, g, min(D, 20), cfg["max_dec"])):
                    mp = tmap(lm, g, D, cfg, topk=k, full_tail=ft)
                    tot = mp["mass_exact"] + mp["mass_rep"] + mp["mass_approx"] + mp["mass_pruned"]
                    self.assertAlmostEqual(tot, 1.0, delta=1e-12, msg=(end, seed))
                    self.assertAlmostEqual(mp["identity"], 1.0, delta=1e-12)
                    self.assertEqual(mp["cfg"]["term_any"], end is None)
                    if isinstance(lm, TemplateLM) and k >= 10:
                        self.assertGreater(mp["n_entries"], 10, msg=(end, seed))

    def test_cfg_conflict(self):
        with self.assertRaises(ValueError):
            tmap(lm_of(1), TemplateGrammar(TOK, **TL), 5, dict(term_any=True))


class TestFreeEnd(unittest.TestCase):
    """a model that writes "3 - 7 seconds" (0.5), "3 - 7" then a new line (0.3) and "3 - 7.5 seconds" (0.2)."""

    def setUp(self):
        e = lambda s: TOK.encode(s)
        eos = TOK.eos_token_id
        self.lm = TableLM([(e("3 - 7 seconds"), 0.5), (e("3 - 7\n"), 0.3), (e("3 - 7.5 seconds"), 0.2)], eos)

    def got(self, end):
        g = TemplateGrammar(TOK, "", " - ", end)
        mp = tmap(self.lm, g, 10, dict(EXACT, max_dec=2, eps=1e-9))
        return {tuple(k): x[2] for k, x in zip(mp["entry_str"], mp["entries"])}, mp

    def test_free_vs_fixed(self):
        got, mp = self.got(None)
        self.assertEqual(set(got), {("3", "7"), ("3", "7.5")})
        self.assertAlmostEqual(got[("3", "7")], 0.8, delta=1e-12)
        self.assertAlmostEqual(got[("3", "7.5")], 0.2, delta=1e-12)
        got, mp = self.got(" seconds")
        self.assertAlmostEqual(got[("3", "7")], 0.5, delta=1e-12)
        self.assertAlmostEqual(got[("3", "7.5")], 0.2, delta=1e-12)
        # "7" followed by a new line is not the template
        self.assertAlmostEqual(mp["pruned"]["fmt"], 0.3, delta=1e-12)


def _timelens_installed():
    try:
        import importlib
        importlib.import_module(TIMELENS_MODULE)
        return True
    except Exception:
        return False


class TestParsers(unittest.TestCase):
    """the package's own parsers (parse_template, locate_first_pair, locate_last_to_and) and the optional TimeLens
    hook.
    """

    def test_parse_template(self):
        self.assertEqual(parse_template("The event happens in 12.5 - 17.8 seconds.", **TL),
                         ([12.5, 17.8], (21, "12.5", " - ", "17.8")))
        # fixed end missing
        self.assertEqual(parse_template("The event happens in 12.5 - 17.8 sec", **TL), (None, None))
        # free end
        self.assertEqual(parse_template("The event happens in 12.5 - 17.8 sec", TL["prefix"], " - ")[0], [12.5, 17.8])
        self.assertEqual(parse_template("Answer: The event happens in 3 - 7 seconds", **TL)[1], (29, "3", " - ", "7"))
        t = "The event happens in a moment. The event happens in 3 - 7 seconds."
        # second prefix
        self.assertEqual(parse_template(t, **TL), ([3.0, 7.0], (52, "3", " - ", "7")))
        # clock times
        self.assertEqual(parse_template("The event happens in 00:12 - 01:30 seconds", **TL), (None, None))
        # not a number
        self.assertEqual(parse_template("The event happens in 12.5.3 - 4 seconds", **TL), (None, None))
        # other separator
        self.assertEqual(parse_template("The event happens in 3 to 7 seconds", **TL), (None, None))
        self.assertEqual(parse_template("from 3 to 7.", "", " to ")[0], [3.0, 7.0])
        # E "7." = 7.0
        self.assertEqual(parse_template("The event happens in 3 - 7.", TL["prefix"], " - ")[1],
                         (21, "3", " - ", "7."))
        self.assertEqual(parse_template("no answer", **TL), (None, None))

    def test_parse_template_synthetic(self):
        """TimeLens-style texts with numbers in every format the grammar writes: the fixed-end parser returns exactly
        the written numbers, and nothing when the end is not " seconds".
        """
        rnd = np.random.default_rng(3)
        n_ok = 0
        for _ in range(3000):
            nums = []
            for _k in range(2):
                v = int(rnd.integers(0, 2000))
                nd = int(rnd.integers(0, 3))
                nums.append(str(v) if nd == 0 else f"{v / 10 ** nd:.{nd}f}")
            tail = str(rnd.choice([" seconds.", " seconds", " seconds.\n", ".", "", " s."]))
            lead = str(rnd.choice(["", "", "Answer: ", "<answer>\n"]))
            t = f"{lead}The event happens in {nums[0]} - {nums[1]}{tail}"
            pred, loc = parse_template(t, **TL)
            if tail.startswith(" seconds"):
                n_ok += 1
                self.assertEqual(pred, [float(nums[0]), float(nums[1])])
                self.assertEqual(loc, (len(lead) + len(TL["prefix"]), nums[0], " - ", nums[1]))
                self.assertEqual(locate_first_pair(t), (pred, loc))
            else:
                self.assertEqual((pred, loc), (None, None))
        self.assertGreater(n_ok, 1000)

    def test_first_pair(self):
        t = "<answer>\nThe event happens in 3 to 7 seconds</answer>"
        pred, loc = locate_first_pair(t)
        self.assertEqual((pred, t[:loc[0]], loc[2]), ([3.0, 7.0], "<answer>\nThe event happens in ", " to "))
        # "-" without spaces is not a separator
        self.assertEqual(locate_first_pair("a 1-2, then 3 - 4")[0], [3.0, 4.0])
        self.assertEqual(locate_first_pair("from 00:12 to 01:30"), (None, None))
        self.assertEqual(locate_first_pair("4 and 10"), ([4.0, 10.0], (0, "4", " and ", "10")))

    def test_last_to_and(self):
        t = "<think>first 1 to 2</think><answer>\nThe event happens in 3 to 7 seconds.\n</answer>"
        pred, loc = locate_last_to_and(t)
        self.assertEqual(pred, [3.0, 7.0])
        self.assertEqual(t[:loc[0]], "<think>first 1 to 2</think><answer>\nThe event happens in ")
        self.assertEqual(locate_last_to_and("no answer"), (None, None))

    def test_make_locator(self):
        loc = make_locator("template", **TL)
        self.assertEqual(loc("The event happens in 3 - 7 seconds."), ([3.0, 7.0], (21, "3", " - ", "7")))
        self.assertEqual(loc("The event happens in 3 - 7."), (None, None))
        self.assertIs(make_locator("pair"), locate_first_pair)
        self.assertIs(make_locator("last_to_and"), locate_last_to_and)
        with self.assertRaises(ValueError):
            make_locator("timelens")

    def test_official_location_with_a_stub(self):
        """locate_timelens_official with a stand-in for TimeLens's parser (the location rule only; TimeLens code is
        not used).
        """

        def stub(pairs):
            return lambda text: pairs

        t = "The event happens in 3 to 5, or 12.5 - 17.8 seconds."
        self.assertEqual(locate_timelens_official(t, stub([(12.5, 17.8)])),
                         ([12.5, 17.8], (32, "12.5", " - ", "17.8")))
        self.assertEqual(locate_timelens_official(t, stub([(3.0, 5.0)])), ([3.0, 5.0], (21, "3", " to ", "5")))
        self.assertEqual(locate_timelens_official("from 00:12 to 01:30", stub([(12.0, 90.0)])), ([12.0, 90.0], None))
        self.assertEqual(locate_timelens_official("nothing", stub([])), (None, None))

    @unittest.skipIf(_timelens_installed(), "TimeLens is installed")
    def test_timelens_not_installed(self):
        with self.assertRaises(ImportError) as cm:
            timelens_extract_time("The event happens in 3 - 7 seconds.")
        self.assertIn("License Term of TimeLens", str(cm.exception))
        with self.assertRaises(ImportError):
            make_locator("timelens_official")

    @unittest.skipUnless(_timelens_installed(), "needs the TimeLens repository on PYTHONPATH (module timelens.utils)")
    def test_timelens_official(self):
        """with TimeLens installed: its parser and the package's template parser agree on TimeLens-style answers."""
        rnd = np.random.default_rng(4)
        locate = make_locator("timelens_official")
        for _ in range(500):
            s, e = sorted(int(x) for x in rnd.integers(0, 3000, size=2))
            t = f"The event happens in {s / 10:.1f} - {e / 10:.1f} seconds."
            self.assertEqual(timelens_extract_time(t)[0], (float(f"{s / 10:.1f}"), float(f"{e / 10:.1f}")))
            self.assertEqual(locate(t), parse_template(t, **TL))

    def test_prefix_token_count(self):
        ids = TOK.encode("The event happens in 3")
        self.assertEqual(prefix_token_count(TOK, ids, "The event happens in "), 5)
        self.assertIsNone(prefix_token_count(TOK, ids, "The ev"))
        self.assertEqual(prefix_token_count(TOK, ids, ""), 0)


class TestTimeLensStyle(unittest.TestCase):
    """a TimeLens-style model behind a fake vLLM engine: it writes "The event happens in 12.5 - 17.8 seconds." (0.7),
    "... 12 - 18 ..." (0.2) or "... 30 - 34.5 ..." (0.1). The greedy-prefix anchor and the fixed template give the
    same map, with the greedy answer on top.
    """
    ANS = {("12.5", "17.8"): 0.7, ("12", "18"): 0.2, ("30", "34.5"): 0.1}

    def setUp(self):
        self.lm = TableLM([(TOK.encode(f"The event happens in {s} - {e} seconds."), p) for (s, e),
                           p in self.ANS.items()], TOK.eos_token_id)
        self.eos = {TOK.eos_token_id}

    def greedy(self, prompt="Q:"):
        fl = FakeLLM(self.lm, TOK, prompt, eos=self.eos)
        o = fl.generate([{"prompt": prompt}], SP(64, 5))[0].outputs[0]
        toks = [t for t in o.token_ids if t not in self.eos]
        return TOK.decode(toks), toks

    def read(self, g, prefix, cfg):
        fl = FakeLLM(self.lm, TOK, "Q:", eos=self.eos)
        orc = VLLMOracle(fl, "Q:" + prefix, TOK, topk=20, sp_factory=SP)
        mp = template_map(orc, g, 60, cfg)
        self.assertEqual(orc.anchor_ids, TOK.encode("Q:" + prefix))
        return mp

    def test_greedy_anchor_and_fixed_template(self):
        text, toks = self.greedy()
        self.assertEqual(text, "The event happens in 12.5 - 17.8 seconds.")
        G = {sep: TemplateGrammar(TOK, "", sep, None, check_prefixes=["The event happens in ", "<answer>\n"])
             for sep in SEPS}
        an = greedy_anchor(TOK, G, text, toks, locate_first_pair, "The event happens in ")
        # the fixed-template reader's parser, same answer
        self.assertEqual(parse_template(text, **TL)[0], an["greedy_pred"])
        self.assertEqual((an["kind"], an["prefix"], an["sep"], an["n_greedy_tok"], an["ans_in_grammar"]),
                         ("greedy", "The event happens in ", " - ", 5, True))
        for cfg in (dict(max_dec=2, eps=1e-6), dict(EXACT, max_dec=2, eps=1e-6)):
            m_gp = self.read(G[an["sep"]], an["prefix"], cfg)
            m_fx = self.read(TemplateGrammar(TOK, **TL), TL["prefix"], cfg)
            # (with a free end, this table model's zero-probability tokens also end E: entries with p = 0)
            for mp in (m_gp, m_fx):
                got = {tuple(k): x[2] for k, x in zip(mp["entry_str"], mp["entries"]) if x[2] > 0}
                self.assertEqual(set(got), set(self.ANS))
                for k, v in self.ANS.items():
                    self.assertAlmostEqual(got[k], v, delta=1e-12)
                self.assertEqual(rank_in_map(mp["entries"], *an["greedy_pred"]), 1)
                self.assertAlmostEqual(mp["identity"], 1.0, delta=1e-12)

    def test_default_anchor(self):
        G = {sep: TemplateGrammar(TOK, "", sep, None) for sep in SEPS}
        for text in ("xy", "The event happens in 3  to 7 seconds."):   # no pair / separator not in the grammar set
            an = greedy_anchor(TOK, G, text, TOK.encode(text), locate_first_pair, "The event happens in ")
            self.assertEqual((an["kind"], an["prefix"], an["sep"], an["n_greedy_tok"]),
                             ("default", "The event happens in ", " to ", None))


if __name__ == "__main__":
    unittest.main()
