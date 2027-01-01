"""Best window, ranked list and highlight scores on toy maps and against brute force (numpy only)."""
import os
import random
import sys
import unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from triad import mbr as MB, joint_list as JL, hd as HD, maps as MP  # noqa: E402


def iou(a, b):
    i = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    u = max(a[1], b[1]) - min(a[0], b[0])
    return i / u if u > 0 else 0.0


def u_pre(x):
    return float(x >= 0.5) + float(x >= 0.7) + x


def u_u4(x):
    return float(x >= 0.3) + float(x >= 0.5) + float(x >= 0.7) + x


def u_tau(x):
    return float(sum(float(x >= t) for t in MB.TAUS))


def brute_mbr(C, p, u):
    """argmax_I sum_J p_J u(IoU(I, J)); first maximum in the given order."""
    best, bi = -1.0, None
    for i in range(len(C)):
        v = sum(p[j] * u(iou(C[i], C[j])) for j in range(len(C)))
        if v > best + 1e-12:
            best, bi = v, i
    return bi


class TestGrid(unittest.TestCase):
    def test_to_grid(self):
        C = np.array([[0.5, 3.49], [10.2, 10.4], [29.6, 31.0], [2.0, 4.0], [1.0, 3.0]])
        P = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
        M = MB.to_grid(C, P, 30)
        # (0.5, 3.49) -> (1, 3) round half up; summed with (1, 3)
        self.assertAlmostEqual(M[1, 3], (0.1 + 0.25) / 1.0)
        self.assertAlmostEqual(M[10, 11], 0.2)                 # e <= s after rounding -> e = s + 1
        self.assertAlmostEqual(M[29, 30], 0.3)                 # s clipped to D - 1, e to D
        self.assertAlmostEqual(M[2, 4], 0.15)
        self.assertAlmostEqual(M.sum(), 1.0)
        self.assertEqual(np.tril(M).sum(), 0.0)

    def test_mbr_toy(self):
        D = 150
        M = np.zeros((D + 1, D + 1))
        M[10, 20] = 0.6
        M[50, 70] = 0.4
        s, e, p = MB.cells(M)
        b = MB.mbr(s, e, p, ["pre", "u4", "tau"])
        self.assertTrue(all(s[i] == 10 and e[i] == 20 for i in b.values()))
        # MBR differs from the mode: two overlapping windows outweigh a single heavier one
        D = 40
        M = np.zeros((D + 1, D + 1))
        M[0, 10] = 0.4
        M[20, 30] = 0.3
        M[21, 31] = 0.3
        s, e, p = MB.cells(M)
        b = MB.mbr(s, e, p, ["pre"])["pre"]
        self.assertEqual((s[b], e[b]), (20.0, 30.0))            # tie between (20, 30) and (21, 31) -> row-major order
        self.assertEqual((s[0], e[0]), (0.0, 10.0))             # the mode
        C = np.array([[0.0, 10.0], [20.0, 30.0], [21.0, 31.0]])
        P = np.array([0.4, 0.3, 0.3])
        self.assertEqual(MB.mbr_grid(C, P, 40)[0], [20.0, 30.0])
        self.assertEqual(MB.mbr_raw(C, P), [20.0, 30.0])

    def test_mbr_brute_force(self):
        rng = np.random.default_rng(0)
        for trial in range(30):
            D = int(rng.integers(20, 60))
            n = int(rng.integers(1, 40))
            s = rng.integers(0, D, n)
            e = np.minimum(s + rng.integers(1, 20, n), D)
            M = np.zeros((D + 1, D + 1))
            np.add.at(M, (s, e), rng.random(n) ** 2)
            M /= M.sum()
            cs, ce, cp = MB.cells(M)
            C = list(zip(cs, ce))
            b = MB.mbr(cs, ce, cp, ["pre", "u4", "tau"], ch=7)
            for name, u in (("pre", u_pre), ("u4", u_u4), ("tau", u_tau)):
                bi = brute_mbr(C, cp, u)
                vb = sum(cp[j] * u(iou(C[bi], C[j])) for j in range(len(C)))
                vm = sum(cp[j] * u(iou(C[b[name]], C[j])) for j in range(len(C)))
                self.assertAlmostEqual(vm, vb, delta=1e-9, msg=(trial, name))

    def test_mbr_pick_u4(self):
        rng = np.random.default_rng(1)
        for trial in range(20):
            n = int(rng.integers(1, 30))
            s = np.round(rng.random(n) * 50, 2)
            e = np.round(s + 0.01 + rng.random(n) * 30, 2)
            p = rng.random(n) ** 3
            row = {"status": "ok", "entries": [[float(a), float(b), float(c), float(c)] for a, b, c in zip(s, e, p)],
                   "gt": [[10.0, 25.5]], "duration": 90.0}
            rec, info = MB.mbr_pick(row, ch_elems=17)
            C = list(zip(s, e))
            P = p / p.sum()
            for name, u in (("mbr_u4", u_u4), ("mbr_iou", lambda x: x)):
                bi = brute_mbr(C, P, u)
                vb = sum(P[j] * u(iou(C[bi], C[j])) for j in range(n))
                w = info[name]
                vm = sum(P[j] * u(iou(w, C[j])) for j in range(n))
                self.assertAlmostEqual(vm, vb, delta=1e-9)
            self.assertAlmostEqual(rec["mbr_u4"], iou(info["mbr_u4"], [10.0, 25.5]))
            self.assertEqual(info["mode"], [float(s[np.argmax(p)]), float(e[np.argmax(p)])])


class TestJointList(unittest.TestCase):
    @staticmethod
    def check_greedy(tc, L, ms):
        """slots 2..: each = argmax expected new tau-hits on the top-300 P_set entries given the slots before it."""
        Cs, ps = ms["q"]
        o = np.argsort(-ps, kind="stable")
        Cs, ps = Cs[o], ps[o]
        cnt = lambda a, b: u_tau(iou(a, b))
        tc.assertLessEqual(len(L), 10)
        tc.assertEqual(len({tuple(x) for x in L}), len(L))   # no window twice
        cand = [i for i in range(len(Cs)) if list(map(float, Cs[i])) != L[0]]
        tc.assertEqual(len(L), 1 + min(9, len({tuple(map(float, Cs[i])) for i in cand})))
        h = [cnt(L[0], Cs[j]) for j in range(len(Cs))]
        for k in range(1, len(L)):
            free = [i for i in cand if [float(Cs[i, 0]), float(Cs[i, 1])] not in L[:k]]
            gains = {i: sum(ps[j] * max(cnt(Cs[i], Cs[j]) - h[j], 0) for j in range(len(Cs))) for i in free}
            pick = next(i for i in free if [float(Cs[i, 0]), float(Cs[i, 1])] == L[k])
            tc.assertAlmostEqual(gains[pick], max(gains.values()), delta=1e-9)
            h = [max(h[j], cnt(Cs[pick], Cs[j])) for j in range(len(Cs))]

    @staticmethod
    def mk(rng, n):
        s = rng.integers(0, 100, n).astype(float)
        e = s + rng.integers(1, 40, n)
        C = np.stack([s, e], 1)
        P = rng.random(n) ** 2
        return C, P / P.sum()

    def test_slot1_is_the_r1_window(self):
        """default: slot 1 = the R@1 window given by the caller (mbr_grid on P_1); a P_set copy of it is not listed
        again.
        """
        rng = np.random.default_rng(2)
        for trial in range(15):
            m1, ms = {"q": self.mk(rng, int(rng.integers(1, 25)))}, {"q": self.mk(rng, int(rng.integers(1, 25)))}
            w, _ = MB.mbr_grid(*m1["q"], 140)
            if trial % 3 == 0:   # put the R@1 window into the P_set map
                C, P = ms["q"]
                ms["q"] = (np.vstack([C, [w]]), np.append(P, 0.2) / 1.2)
            L = JL.joint_lists(ms, ["q"], {"q": w})["q"]
            self.assertEqual(L[0], w)
            self.check_greedy(self, L, ms)

    def test_numeric_aliases_listed_once(self):
        """two entries with the same numbers are one window: the list holds it once and stops when nothing new is
        left.
        """
        C = np.array([[10.0, 12.0], [10.0, 12.0], [20.0, 22.0]])
        P = np.array([0.4, 0.4, 0.2])
        L = JL.greedy_from([0.0, 2.0], C, P)
        self.assertEqual(L, [[0.0, 2.0], [10.0, 12.0], [20.0, 22.0]])
        rng = np.random.default_rng(11)
        for trial in range(20):   # maps with many repeated intervals
            C, P = self.mk(rng, int(rng.integers(2, 30)))
            k = int(rng.integers(1, len(C)))
            C = np.vstack([C, C[:k]])
            P = np.append(P, P[:k])
            P = P / P.sum()
            L = JL.joint_lists({"q": (C, P)}, ["q"], {"q": [float(C[0, 0]), float(C[0, 1])]})["q"]
            self.check_greedy(self, L, {"q": (C, P)})

    def test_tau_option(self):
        """option slot1_rule="tau": slot 1 = MBR over all P_1 entries under u = #{tau : IoU >= tau}."""
        rng = np.random.default_rng(5)
        for trial in range(10):
            n1 = int(rng.integers(1, 25))
            m1, ms = {"q": self.mk(rng, n1)}, {"q": self.mk(rng, int(rng.integers(1, 25)))}
            L = JL.joint_lists(ms, ["q"], None, m1=m1, slot1_rule="tau", ch_elems=13)["q"]
            C1, p1 = m1["q"]
            bi = brute_mbr([tuple(x) for x in C1], p1, u_tau)
            v = lambda x: sum(p1[j] * u_tau(iou(x, C1[j])) for j in range(n1))
            self.assertAlmostEqual(v(L[0]), v(C1[bi]), delta=1e-9)
            self.check_greedy(self, L, ms)

    def test_chunking_does_not_change_scores(self):
        rng = np.random.default_rng(3)
        s = rng.random(200) * 100
        C = np.stack([s, s + 1 + rng.random(200) * 30], 1)
        W = rng.random((200, 1))
        a = JL.slot1_scores(C, W, ch_elems=10 ** 9)
        b = JL.slot1_scores(C, W, ch_elems=999)
        self.assertEqual(int(np.argmax(a)), int(np.argmax(b)))
        self.assertTrue(np.allclose(a, b, rtol=0, atol=1e-12))


class TestHD(unittest.TestCase):
    def test_coverage_formula(self):
        rnd = random.Random(7)
        for trial in range(200):
            D = rnd.choice([30.0, 75.0, 150.0])
            E = []
            for _ in range(rnd.randint(1, 30)):
                s = round(rnd.uniform(0, D - 0.5), 2)
                e = round(rnd.uniform(s + 0.01, D + 5), 2)
                E.append([s, e, rnd.random() ** 3])
            Ent = HD.clip_entries([x + [0.0] for x in E], D)
            c = HD.coverage_overlap(Ent, D)
            self.assertEqual(len(c), int(D / 2))
            for i in range(int(D / 2)):
                # c_p(i) = sum_I p(I) o(i, I)
                ref = sum(p * max(0.0, min(e, 2 * i + 2) - max(s, 2 * i)) / 2.0 for s, e, p in Ent)
                self.assertAlmostEqual(c[i], ref, delta=1e-12)
            self.assertLessEqual(c.max(), sum(p for _, _, p in Ent) + 1e-12)

    def test_tie_rule(self):
        c = np.array([0.2, 0.5, 0.5, 0.0, 0.5 + 1e-14, 0.1])
        sc = HD.saliency_scores(c)
        # 12-dp rounding merges 0.5 and 0.5 + 1e-14; ties -> lower clip index first; strictly decreasing ranks
        self.assertEqual(list(np.argsort(-sc, kind="stable")), [1, 2, 4, 0, 5, 3])
        self.assertEqual(len(set(sc.tolist())), len(sc))
        self.assertAlmostEqual(sc.max(), 1.0)

    def test_raw_rule_and_vector_coverage(self):
        rnd = random.Random(9)
        for trial in range(100):
            D = rnd.choice([30.0, 150.0])
            E = []
            for _ in range(rnd.randint(0, 20)):
                s = round(rnd.uniform(0, D - 0.5), 2)
                e = round(rnd.uniform(s + 0.01, D + 5), 2)
                E.append([s, e, rnd.random() ** 3])
            Ent = HD.clip_entries([x + [0.0] for x in E], D)
            cv = HD.coverage_vec(Ent, int(D / 2))
            co = HD.coverage_overlap(Ent, D)
            self.assertTrue(np.allclose(cv, co, rtol=0, atol=1e-12))
            sc, c = HD.clip_scores(Ent, D, "raw")
            self.assertEqual(sc, [float(x) for x in np.round(cv, 12)])   # raw rule: coverage itself, ties kept
            sr, _ = HD.clip_scores(Ent, D, "rank")
            self.assertEqual(len(set(sr)), len(sr))                       # rank rule: no ties
        sc, _ = HD.clip_scores([[0.0, 4.0, 0.5]], 10.0, "raw")
        self.assertEqual(sc, [0.5, 0.5, 0.0, 0.0, 0.0])                   # tied clips stay tied

    def test_nms(self):
        rnd = random.Random(8)
        for trial in range(100):
            E = []
            for _ in range(rnd.randint(1, 30)):
                s = rnd.randint(0, 100)
                e = rnd.randint(s + 1, 150)
                E.append([float(s), float(e), rnd.random() ** 3])
            out = MP.nms2d(E, 0.7, 10)
            keep = []
            for x in sorted(E, key=lambda x: -x[2]):
                if all(iou(x, k) < 0.7 for k in keep):
                    keep.append(x)
            self.assertEqual([k[:3] for k in keep[:10]], out)


if __name__ == "__main__":
    unittest.main()
