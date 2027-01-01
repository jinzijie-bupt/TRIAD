"""Scheduling of the tree reader with a fake engine (numpy only).

Grouped maps must equal the maps read one request at a time, and pruning must lose no more than the mass it records.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from triad.grammar import Grammar  # noqa: E402
from triad import enumeration  # noqa: E402
from triad.enumeration import exact_map  # noqa: E402
from triad.oracles import VLLMOracle  # noqa: E402
from triad.batching import BatchCoord  # noqa: E402
from triad.tree import TreeOracle, read_group, run_groups  # noqa: E402
# noqa: E402
from synthetic import SynthTokenizer, SynthLM, GrammarLM, SynthOracle, FakeLLM, FakeTreeEngine, SP, open_logprobs

TOK = SynthTokenizer()
G = Grammar(TOK)
PREFIX = "Q:<answer>"
PIDS = TOK.encode(PREFIX)
EXACT = dict(bin_from=0, end_rep1=False)
TOPK = 20
MAPS = ("recall", "set", "highlight")
TOL = 1e-9
SCALARS = ("mass_exact", "mass_rep", "mass_entries", "mass_approx", "mass_pruned", "identity", "start_cover",
           "p_none", "entropy")


def seed_of(gid, key):
    return 1000 + 37 * int(str(gid).split(":")[-1]) + MAPS.index(key)


LMS = {}


def lm_of(gid, key):
    """the synthetic model of query gid under instruction key (a GrammarLM bounded by the query's duration)."""
    s = seed_of(gid, key)
    if s not in LMS:
        LMS[s] = GrammarLM(s, hi=DUR[int(gid)])
    return LMS[s]


def tree_read(queries, cfg, group_by_video, V, open_bonus=0.0):
    """queries: list of (qid, video, duration). Returns ({(qid, key): map}, engine, coord, groups)."""
    eng = FakeTreeEngine(lambda gid, key: lm_of(key[0], key[1]), topk=TOPK, eos=G.EOS, n_open=len(G.ANS),
                         open_bonus=open_bonus)
    coord = BatchCoord(eng)
    if group_by_video:
        vids = {}
        for q in queries:
            vids.setdefault(q[1], []).append(q)
        groups = list(vids.values())
    else:
        groups = [[q] for q in queries]
    res = {}

    def start(grp, done):
        gid = "g:" + ",".join(str(q[0]) for q in grp)
        anchors = {(q[0], m): PIDS for q in grp for m in MAPS}
        durs = {(q[0], m): q[2] for q in grp for m in MAPS}
        read_group(coord, eng, gid, anchors, None, cfg, exact_map, G, G.ANS, durations=durs, on_done=done)

    def emit(grp, r):
        for key, v in r.items():
            assert v[0] == "ok", v
            res[key] = v[1]

    run_groups(groups, V, coord, start, emit)
    return res, eng, coord, groups


def per_prefix(qid, key, dur, cfg):
    lm = lm_of(qid, key)
    orc = VLLMOracle(FakeLLM(lm, TOK, PREFIX, eos=G.EOS), PREFIX, TOK, topk=TOPK, sp_factory=SP)
    m1 = exact_map(orc, G, dur, cfg)
    m1["n_requests"] = orc.n_req
    m2 = exact_map(SynthOracle(lm, topk=TOPK, full_tail=False, eos=G.EOS), G, dur, cfg)
    return m1, m2


QUERIES = [(0, "v0", 4.6), (1, "v0", 4.6), (2, "v1", 6.0), (3, "v2", 3.2)]   # (query id, video, duration)
DUR = {q[0]: q[2] for q in QUERIES}


class TestTreeEqualsPerPrefix(unittest.TestCase):
    def assert_same(self, a, b, msg):
        self.assertEqual(a["entry_str"], b["entry_str"], msg)
        self.assertEqual(len(a["entries"]), len(b["entries"]), msg)
        for x, y in zip(a["entries"], b["entries"]):
            self.assertEqual(x[:2], y[:2], msg)
            self.assertLessEqual(abs(x[2] - y[2]), TOL, msg)
            self.assertLessEqual(abs(x[3] - y[3]), TOL, msg)
        for k in SCALARS:
            self.assertLessEqual(abs(a[k] - b[k]), TOL, (msg, k))
        self.assertEqual(set(a["pruned"]), set(b["pruned"]), msg)
        for k in a["pruned"]:
            self.assertLessEqual(abs(a["pruned"][k] - b["pruned"][k]), TOL, (msg, k))
        self.assertEqual([x[0] for x in a["p_start"]], [x[0] for x in b["p_start"]], msg)
        for x, y in zip(a["p_start"], b["p_start"]):
            self.assertLessEqual(abs(x[1] - y[1]), TOL, msg)
        self.assertEqual(a["stats"]["requests"], b["stats"]["requests"], msg)
        self.assertEqual(a["stats"]["rounds"], b["stats"]["rounds"], msg)

    def run_case(self, cfg, group_by_video, V, min_entries=100):
        res, eng, coord, groups = tree_read(QUERIES, cfg, group_by_video, V)
        self.assertEqual(len(res), len(QUERIES) * len(MAPS))
        n_entries = 0
        for qid, _, dur in QUERIES:
            for m in MAPS:
                ref, direct = per_prefix(qid, m, dur, cfg)
                t = res[(qid, m)]
                self.assert_same(t, ref, (cfg, qid, m, "vs per-prefix"))
                self.assert_same(t, direct, (cfg, qid, m, "vs direct oracle"))
                self.assertEqual(t["n_requests"], ref["n_requests"])
                self.assertEqual(t["anchor_len"], len(PIDS))
                self.assertLessEqual(abs(t["identity"] - 1.0), 1e-12)
                n_entries += len(t["entries"])
        self.assertGreaterEqual(n_entries, min_entries)
        return res, eng, coord, groups

    def test_eps0_fully_exact_walk(self):
        self.run_case(dict(EXACT, max_dec=1, eps=0.0), group_by_video=False, V=2)

    def test_eps0_default_walk(self):
        self.run_case(dict(max_dec=2, eps=0.0), group_by_video=True, V=2)

    def test_paper_settings(self):
        """eps 1e-6, M 40, cover 0.99, default walk; and the eps 1e-4 point of the cost/accuracy frontier."""
        for eps in (1e-6, 1e-4):
            self.run_case(dict(max_dec=2, eps=eps, m_max=40, cover=0.99), group_by_video=False, V=2, min_entries=100)


class TestGroupingAndBatching(unittest.TestCase):
    def test_one_prefill_per_group_and_depth_batching(self):
        cfg = dict(max_dec=2, eps=1e-6)
        for by_video, V in ((False, 1), (False, 2), (True, 2)):
            res, eng, coord, groups = tree_read(QUERIES, cfg, by_video, V)
            self.assertEqual(eng.n_prefill, len(groups))           # each group (query, or video) is prefilled once
            if by_video:
                self.assertEqual(eng.n_prefill, len({q[1] for q in QUERIES}))
            rounds = sum(m["stats"]["rounds"] for m in res.values())
            self.assertLess(coord.n_calls, rounds)                  # maps share engine calls
            multi_map = [c for c in eng.calls if len({(r[0], r[1]) for r in c}) >= 2]
            self.assertTrue(multi_map)                              # one engine call serves several maps
            if V >= 2 or by_video:
                multi_q = [c for c in eng.calls if len({r[0] for r in c}) >= 2]
                self.assertTrue(multi_q)                            # ... and several queries
            # one call never mixes the request lengths k of one map's depth
            for c in eng.calls:
                per = {}
                for gid, key, d, k in c:
                    per.setdefault((gid, key), set()).add(k)
                self.assertTrue(all(len(v) == 1 for v in per.values()))

    def test_open_probability(self):
        """p_open = prod_j P(answer-prefix token j | prompt, tokens < j) along the teacher-forced answer prefix (None
        when a token is not visible in the top-k or the greedy path has left the prefix).
        """
        import math
        seen = set()
        for bonus in (0.0, 4.0, 12.0):
            res, _, _, _ = tree_read(QUERIES[:2], dict(max_dec=1, eps=1e-3), False, 1, open_bonus=bonus)
            for (q, m), mp in res.items():
                lm = lm_of(q, m)
                want, ok = 0.0, True
                for j, t in enumerate(G.ANS):
                    lp = open_logprobs(lm, j, t, bonus)
                    order = sorted(range(len(lp)), key=lambda i: (-lp[i], i))
                    if t not in order[:TOPK] or not ok:
                        want = None
                        break
                    want += float(lp[t])
                    ok = order[0] == t
                if want is None:
                    self.assertIsNone(mp["p_open"])
                    seen.add("none")
                else:
                    self.assertAlmostEqual(mp["p_open"], math.exp(want), delta=1e-12)
                    seen.add("value")
        self.assertEqual(seen, {"none", "value"})


class CountingAcct(enumeration.Acct):
    events = []

    def add(self, c, m):
        if c in ("eps", "unexpanded_s") and m != 0.0:
            CountingAcct.events.append((c, m))
        super().add(c, m)


class TestEpsPruning(unittest.TestCase):
    def check(self, cfg0, eps):
        base = dict(cfg0, cover=2.0, m_max=10 ** 9)               # start selection limited by eps only
        r0, _, _, _ = tree_read(QUERIES, dict(base, eps=0.0), False, 2)
        old = enumeration.Acct
        enumeration.Acct = CountingAcct
        try:
            CountingAcct.events = []
            rE, _, _, _ = tree_read(QUERIES, dict(base, eps=eps), False, 2)
            events = list(CountingAcct.events)
        finally:
            enumeration.Acct = old
        self.assertTrue(events)
        self.assertTrue(all(m < eps for _, m in events))          # every pruned node carries less than eps
        n_req0 = n_reqE = 0
        for key, m0 in r0.items():
            mE = rE[key]
            self.assertLessEqual(abs(mE["identity"] - 1.0), 1e-12)
            self.assertNotIn("eps", m0["pruned"])
            self.assertNotIn("unexpanded_s", m0["pruned"])
            e0 = {tuple(k): x for k, x in zip(m0["entry_str"], m0["entries"])}
            for k, x in zip(mE["entry_str"], mE["entries"]):
                self.assertIn(tuple(k), e0)                       # kept entries are entries of the eps = 0 map ...
                self.assertLessEqual(abs(x[2] - e0[tuple(k)][2]), TOL)   # ... with the same probability
                self.assertLessEqual(abs(x[3] - e0[tuple(k)][3]), TOL)
            lost = m0["mass_entries"] - mE["mass_entries"]
            pruned_eps = mE["pruned"].get("eps", 0.0) + mE["pruned"].get("unexpanded_s", 0.0)
            self.assertGreaterEqual(lost, -TOL)
            self.assertLessEqual(lost, pruned_eps + TOL)           # lost entry mass <= mass pruned for eps
            n_req0 += m0["n_requests"]
            n_reqE += mE["n_requests"]
        total_pruned = sum(m["pruned"].get("eps", 0.0) + m["pruned"].get("unexpanded_s", 0.0) for m in rE.values())
        self.assertAlmostEqual(total_pruned, sum(m for _, m in events), delta=1e-12)
        self.assertLessEqual(total_pruned, eps * len(events))     # <= eps x the number of pruned nodes
        self.assertLess(n_reqE, n_req0)                           # pruning saves requests

    def test_fully_exact_walk(self):
        for eps in (1e-4, 1e-3):
            self.check(dict(EXACT, max_dec=1), eps)

    def test_default_walk(self):
        for eps in (1e-4, 1e-3):
            self.check(dict(max_dec=2), eps)


class TestTreeOracleChecks(unittest.TestCase):
    def test_prompt_ids_are_checked(self):
        eng = FakeTreeEngine(lambda gid, key: SynthLM(1), topk=TOPK, eos=G.EOS)
        eng.prefill("g", {"a": PIDS})
        coord = BatchCoord(eng)

        class Direct:   # submit straight to the engine (single thread)
            def submit(self, build, sp):
                return eng.generate(list(build()))

        orc = TreeOracle(Direct(), "g", "a", PIDS + [G.DIG[1]])   # wrong anchor
        with self.assertRaises(ValueError):
            orc.run([()], 1)
        self.assertEqual(coord.n_calls, 0)


if __name__ == "__main__":
    unittest.main()
