"""Theorem 1 on synthetic saliency curves: the level stack attains the bound and random maps never break it."""
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import climb as CL  # noqa: E402

CURVES = [
    [0, 0, 1 / 3, 1, 2 / 3, 1, 1 / 3, 0, 0, 0],
    [0, 2 / 3, 2 / 3, 1 / 3, 1, 1, 0, 0],
    [0, 0, 0, 1 / 3, 2 / 3, 1, 2 / 3, 1 / 3, 1 / 3, 1, 0, 0],
    [1 / 3, 1, 0, 0, 0, 0],
]


def g_of(h):
    r = np.array(h, float)
    idx = np.flatnonzero(r > 0)
    return dict(r=r, T=len(r), dur=2.0 * len(r), w0=int(idx[0]), w1=int(idx[-1]))


class TestClimb(unittest.TestCase):
    def test_mixtures_attain(self):
        for h in CURVES:
            g = g_of(h)
            _, _, _, rmin, vp = CL.chain(g)
            for beta in (0.0, 0.25, 0.5, 0.9):
                s = CL.score_query(CL.level_stack(g, beta), g)
                self.assertAlmostEqual(s["S"], 1 - s["lam"], places=9)
                self.assertAlmostEqual(s["gamma"], (1 - beta) / vp, places=9)
                self.assertAlmostEqual(s["gamma"] * (vp - rmin), s["S"], places=9)
                self.assertEqual(s["viol"], 0)

    def test_flat_and_per_clip(self):
        for h in CURVES:
            g = g_of(h)
            r = g["r"]
            flat = [(2.0 * g["w0"], 2.0 * (g["w1"] + 1), 1.0)]
            s = CL.score_query(flat, g)
            self.assertAlmostEqual(s["lam"], 1.0)
            self.assertAlmostEqual(s["S"], 0.0)
            self.assertAlmostEqual(s["gamma"], 0.0)
            per = [(2.0 * i, 2.0 * i + 2, r[i] / r.sum()) for i in range(len(r)) if r[i] > 0]
            s = CL.score_query(per, g)
            self.assertAlmostEqual(s["gamma"], 1 / r.sum(), places=9)

    def test_bound_on_random_maps(self):
        rng = random.Random(0)
        for h in CURVES:
            g = g_of(h)
            T = g["T"]
            for _ in range(500):
                E = []
                for _ in range(rng.randint(1, 8)):
                    a = rng.uniform(0, 2 * T)
                    b = rng.uniform(0, 2 * T)
                    E.append((min(a, b), max(a, b) + 1e-3, rng.random()))
                z = sum(p for _, _, p in E)
                E = [(s, e, p / z) for s, e, p in E]
                self.assertEqual(CL.score_query(E, g)["viol"], 0)


if __name__ == "__main__":
    unittest.main()
