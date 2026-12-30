import unittest

import numpy as np
from scipy.linalg import subspace_angles

from .broker import schedule
from .fixtures import CASES, fixture, spectrum
from .policy import continue_mixed, projected_gaps


class GapTests(unittest.TestCase):
    def test_registered_design(self):
        jobs = schedule()
        self.assertEqual(len(jobs), 64)
        for case in CASES:
            subset = [b for b in jobs if b["case"] == case]
            self.assertEqual(len(subset), 16 if case in ("wide", "local") else 8)
            for first, second in zip(subset[::8], subset[4::8]):
                self.assertNotEqual(first["seed"], second["seed"])

    def test_spectrum_contrasts(self):
        base = spectrum(48, "wide")
        np.testing.assert_array_equal(np.flatnonzero(spectrum(48, "local") != base), [12])
        np.testing.assert_array_equal(np.flatnonzero(spectrum(48, "effective") != base), [13])
        np.testing.assert_array_equal(np.flatnonzero(spectrum(48, "target") != base), [8])
        np.testing.assert_array_equal(spectrum(48, "tail")[:14], base[:14])
        np.testing.assert_array_equal(spectrum(48, "aligned"), base)
        for case in CASES:
            a, x, d, u = fixture(48, case, 6601, 6501)
            self.assertEqual(x.shape, (48, 13))
            np.testing.assert_allclose(np.linalg.eigvalsh(a), d, atol=3e-14)
            np.testing.assert_allclose(np.linalg.cond(a), 8, atol=3e-14)
        _, x0, _, u = fixture(48, "wide", 6601, 6501)
        _, x1, _, _ = fixture(48, "aligned", 6601, 6501)
        self.assertLess(max(subspace_angles(x1, u)), max(subspace_angles(x0, u)))

    def test_ritz_missing_and_locking(self):
        self.assertIsNone(projected_gaps([.5, .8], 0, 1, 2))
        self.assertIsNone(projected_gaps([.8, .9], 1, 1, 2))
        self.assertIsNone(projected_gaps([.5, .9, .8], 0, 1, 2))
        np.testing.assert_allclose(projected_gaps([.5, .8, .9], 1, 2, 3), [.1,.4])

    def test_cost_policy_and_fallback(self):
        args = dict(floor=1e-7, native_proxy=1e-9, rho64=.4, mixed_cost=1,
                    fp64_cost=6, monitoring_cost=.1, horizon=3, step=17, reserve=450)
        good = [.01, .002, .0004, .00008]
        self.assertTrue(continue_mixed(good, **args))
        self.assertFalse(continue_mixed(good, **(args | {"fp64_cost": .1})))
        self.assertFalse(continue_mixed([1e-5]*4, **args))
        self.assertFalse(continue_mixed([float("nan")]*4, **args))
        self.assertFalse(continue_mixed(good, **(args | {"step": 449})))
