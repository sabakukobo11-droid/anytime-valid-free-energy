"""Tests for avbar.  Run from the repository root:  python -m unittest discover -s tests

The key test compares the library (exact endpoints by bisection) with the grid-based
implementation used for the paper (code/d106f_narrower.py) on the same data.
"""
import importlib.util
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import avbar  # noqa: E402


def _load_paper_code():
    spec = importlib.util.spec_from_file_location("d106f", os.path.join(ROOT, "code", "d106f_narrower.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gaussian_work(rng, diss, n):
    """Dragged-trap work: W ~ N(diss, 2 diss), dF = 0, same law forward and reverse."""
    return rng.normal(diss, np.sqrt(2 * diss), n)


class TestAgainstPaperCode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = _load_paper_code()

    def test_av_bar_matches_grid_version(self):
        rng = np.random.default_rng(11)
        grid = np.arange(-15, 15, 0.01)
        for diss in (1.0, 6.0):
            for n in (20, 200):
                wf, wr = gaussian_work(rng, diss, n), gaussian_work(rng, diss, n)
                lo_g, hi_g = self.f.interval_from(*self.f.crossed_bar(wf, wr, grid), grid)
                ci = avbar.av_bar(wf, wr, method="fermi")
                # grid points inside the exact interval: endpoints agree to one grid step
                self.assertLessEqual(ci.lower, lo_g + 1e-9)
                self.assertGreater(ci.lower, lo_g - 0.01 - 1e-9)
                self.assertGreaterEqual(ci.upper, hi_g - 1e-9)
                self.assertLess(ci.upper, hi_g + 0.01 + 1e-9)

    def test_mixed_matches_grid_version(self):
        spec = importlib.util.spec_from_file_location("d106n", os.path.join(ROOT, "code", "d106n_mixed.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rng = np.random.default_rng(13)
        grid = np.arange(-15, 15, 0.002)
        for sig, n in ((0.16, 200), (1.0, 100), (2.0, 60)):
            wf = rng.normal(sig ** 2 / 2, sig, n)
            wr = rng.normal(sig ** 2 / 2, sig, n)
            lo_g, hi_g = mod.paths(wf, wr, grid, n, look=n)["mixed"][-1]
            ci = avbar.av_bar(wf, wr)
            self.assertLessEqual(ci.lower, lo_g + 1e-9)
            self.assertGreater(ci.lower, lo_g - 0.002 - 1e-9)
            self.assertGreaterEqual(ci.upper, hi_g - 1e-9)
            self.assertLess(ci.upper, hi_g + 0.002 + 1e-9)

    def test_je_matches_grid_version(self):
        rng = np.random.default_rng(12)
        grid = np.arange(-15, 15, 0.01)
        for diss in (1.0, 3.0):
            wf, wr = gaussian_work(rng, diss, 200), gaussian_work(rng, diss, 200)
            lo_g, hi_g = self.f.interval_from(self.f.crossed_fixed(self.f.log_ratio(wf, grid, +1)),
                                              self.f.crossed_fixed(self.f.log_ratio(wr, grid, -1)), grid)
            ci = avbar.je(wf, wr)
            self.assertLess(abs(ci.lower - lo_g), 0.0100001)
            self.assertLess(abs(ci.upper - hi_g), 0.0100001)


class TestBehaviour(unittest.TestCase):
    def test_bar_estimate_symmetric_case(self):
        rng = np.random.default_rng(1)
        wf, wr = gaussian_work(rng, 1.0, 20000), gaussian_work(rng, 1.0, 20000)
        self.assertLess(abs(avbar.bar_estimate(wf, wr)), 0.05)

    def test_intervals_nest_over_time(self):
        rng = np.random.default_rng(2)
        wf, wr = gaussian_work(rng, 3.0, 400), gaussian_work(rng, 3.0, 400)
        path = avbar.av_bar_path(wf, wr, every=50)
        for a, b in zip(path, path[1:]):
            self.assertGreaterEqual(b.lower, a.lower - 1e-7)
            self.assertLessEqual(b.upper, a.upper + 1e-7)

    def test_units(self):
        rng = np.random.default_rng(3)
        wf, wr = gaussian_work(rng, 3.0, 300), gaussian_work(rng, 3.0, 300)
        kT = 2.479
        a = avbar.av_bar(wf, wr)
        b = avbar.av_bar(wf * kT, wr * kT, kT=kT)
        self.assertAlmostEqual(a.lower * kT, b.lower, places=5)
        self.assertAlmostEqual(a.upper * kT, b.upper, places=5)

    def test_shift_equivariance(self):
        # true dF = 2: forward work shifted by +2, reverse by -2
        rng = np.random.default_rng(4)
        wf, wr = gaussian_work(rng, 3.0, 300), gaussian_work(rng, 3.0, 300)
        a = avbar.av_bar(wf, wr)
        b = avbar.av_bar(wf + 2.0, wr - 2.0)
        self.assertAlmostEqual(a.lower + 2.0, b.lower, places=5)
        self.assertAlmostEqual(a.upper + 2.0, b.upper, places=5)

    def test_one_sided_je(self):
        rng = np.random.default_rng(5)
        ci = avbar.je(gaussian_work(rng, 1.0, 200))
        self.assertEqual(ci.lower, -np.inf)
        self.assertTrue(np.isfinite(ci.upper))

    def test_small_sample_upper_may_be_infinite(self):
        ci = avbar.av_bar([1.0], [1.0])
        self.assertTrue(ci.contains(0.0))

    def test_coverage_quick(self):
        # 100 replicates, every-prefix coverage; nominal >= 0.95 (loose check)
        rng = np.random.default_rng(6)
        miss = 0
        for _ in range(100):
            wf, wr = gaussian_work(rng, 3.0, 100), gaussian_work(rng, 3.0, 100)
            if not avbar.av_bar(wf, wr).contains(0.0):
                miss += 1
        self.assertLessEqual(miss, 12)

    def test_coverage_quick_mixed_small_spread(self):
        # well-overlapping states (work s.d. 0.2): 100 replicates, nominal >= 0.95 (loose check)
        rng = np.random.default_rng(8)
        miss = 0
        for _ in range(100):
            wf, wr = rng.normal(0.02, 0.2, 200), rng.normal(0.02, 0.2, 200)
            if not avbar.av_bar(wf, wr).contains(0.0):
                miss += 1
        self.assertLessEqual(miss, 12)

    def test_mixed_narrower_for_small_spread(self):
        rng = np.random.default_rng(9)
        wf, wr = rng.normal(0.0128, 0.16, 200), rng.normal(0.0128, 0.16, 200)
        self.assertLess(avbar.av_bar(wf, wr).width, 0.75 * avbar.av_bar(wf, wr, method="fermi").width)

    def test_metropolis_bets_are_predictable(self):
        # changing pair t must not change bets 1..t (they use earlier pairs only)
        rng = np.random.default_rng(10)
        wf, wr = rng.normal(0.5, 1.0, 120), rng.normal(0.5, 1.0, 120)
        a = avbar.metropolis_bets(wf, wr, 0.05)
        wf2 = wf.copy(); wf2[60] += 5.0
        b = avbar.metropolis_bets(wf2, wr, 0.05)
        np.testing.assert_array_equal(a[:61], b[:61])
        self.assertTrue(np.all((a >= 0) & (a <= 0.99)))

    def test_empty_set_is_flagged(self):
        # data whose first half has dF = -3 and second half dF = +3 (not identically distributed)
        rng = np.random.default_rng(7)
        wf = np.concatenate([gaussian_work(rng, 2.0, 500) - 3.0, gaussian_work(rng, 2.0, 500) + 3.0])
        wr = np.concatenate([gaussian_work(rng, 2.0, 500) + 3.0, gaussian_work(rng, 2.0, 500) - 3.0])
        with self.assertWarns(RuntimeWarning):
            ci = avbar.av_bar(wf, wr)
        self.assertTrue(ci.empty)
        self.assertEqual(ci.width, 0.0)
        self.assertFalse(ci.contains(0.0))

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            avbar.av_bar([1, 2], [1], ratio=0)
        with self.assertRaises(ValueError):
            avbar.av_bar([1], [1], alpha=1.5)
        with self.assertRaises(ValueError):
            avbar.av_bar([np.nan], [1])
        with self.assertRaises(ValueError):
            avbar.av_bar([1], [1], method="metropolis")



class TestUnequalSizes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("d106p", os.path.join(ROOT, "code", "d106p_unequal.py"))
        cls.p = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.p)

    def test_matches_independent_implementation(self):
        rng = np.random.default_rng(21)
        for sig, nf, nr in ((0.3, 400, 100), (1.0, 250, 100), (2.0, 300, 120)):
            wf, wr = rng.normal(sig ** 2 / 2, sig, nf), rng.normal(sig ** 2 / 2, sig, nr)
            for meth in ("fermi", "mixed"):
                lo, hi, _, _ = self.p.interval(wf, wr, method=meth)   # accepted points within 1e-4
                ci = avbar.av_bar(wf, wr, method=meth)
                self.assertLessEqual(ci.lower, lo + 1e-7)
                self.assertGreater(ci.lower, lo - 1e-4 - 1e-7)
                self.assertGreaterEqual(ci.upper, hi - 1e-7)
                self.assertLess(ci.upper, hi + 1e-4 + 1e-7)
                self.assertEqual(ci.n, nr)

    def test_fewer_forward_is_mirror_image(self):
        # swapping directions maps dF to -dF
        rng = np.random.default_rng(22)
        wf, wr = rng.normal(0.5, 1.0, 100), rng.normal(0.5, 1.0, 300)
        a = avbar.av_bar(wf, wr)
        b = avbar.av_bar(wr, wf)
        self.assertAlmostEqual(a.lower, -b.upper, places=6)
        self.assertAlmostEqual(a.upper, -b.lower, places=6)

    def test_ratio_one_is_truncation(self):
        rng = np.random.default_rng(23)
        wf, wr = rng.normal(1.0, 1.4, 250), rng.normal(1.0, 1.4, 100)
        a = avbar.av_bar(wf, wr, ratio=1)
        b = avbar.av_bar(wf[:100], wr)
        self.assertAlmostEqual(a.lower, b.lower, places=9)
        self.assertAlmostEqual(a.upper, b.upper, places=9)

    def test_blocks_narrower_than_truncation(self):
        rng = np.random.default_rng(24)
        w_blk, w_trn = [], []
        for _ in range(10):
            wf, wr = rng.normal(1.0, 1.4, 400), rng.normal(1.0, 1.4, 100)
            w_blk.append(avbar.av_bar(wf, wr).width)
            w_trn.append(avbar.av_bar(wf[:100], wr).width)
        self.assertLess(np.median(w_blk), 0.9 * np.median(w_trn))

    def test_path_nests_and_uses_fixed_blocks(self):
        rng = np.random.default_rng(25)
        wf, wr = rng.normal(1.5, np.sqrt(3.0), 300), rng.normal(1.5, np.sqrt(3.0), 100)
        path = avbar.av_bar_path(wf, wr, every=25)
        self.assertEqual([c.n for c in path], [25, 50, 75, 100])
        for a, b in zip(path, path[1:]):
            self.assertGreaterEqual(b.lower, a.lower - 1e-7)
            self.assertLessEqual(b.upper, a.upper + 1e-7)
        last = avbar.av_bar(wf, wr)
        self.assertAlmostEqual(path[-1].lower, last.lower, places=9)

    def test_bets_predictable_with_blocks(self):
        # changing a value in block t must not change bets 1..t
        rng = np.random.default_rng(26)
        wf, wr = rng.normal(0.5, 1.0, 360), rng.normal(0.5, 1.0, 120)
        a = avbar.metropolis_bets(wf, wr, 0.05)
        wf2 = wf.copy(); wf2[3 * 60 + 1] += 5.0          # block 60 (0-based)
        b = avbar.metropolis_bets(wf2, wr, 0.05)
        np.testing.assert_array_equal(a[:61], b[:61])
        self.assertFalse(np.array_equal(a[61:], b[61:]))

    def test_coverage_quick_unequal(self):
        rng = np.random.default_rng(27)
        miss = 0
        for _ in range(100):
            wf, wr = rng.normal(1.5, np.sqrt(3.0), 300), rng.normal(1.5, np.sqrt(3.0), 100)
            if not avbar.av_bar(wf, wr).contains(0.0):
                miss += 1
        self.assertLessEqual(miss, 12)


if __name__ == "__main__":
    unittest.main()
