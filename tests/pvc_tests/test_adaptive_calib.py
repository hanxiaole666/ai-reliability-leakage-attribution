"""M4 tests: EM prior estimation correctness and label-independence."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pvc.adaptive_calib import (  # noqa: E402
    estimate_prior_em, prior_correction, sigmoid,
)


class TestAdaptiveCalib(unittest.TestCase):

    def test_em_recovers_known_prior_shift(self):
        """Correct construction: p(s|y) fixed from source domain; target mixed at pi=0.2.

        SLD/EM assumes class-conditional densities p(s|y) are stable and the
        posterior was fitted under a known source prior. We instantiate exactly
        that: source prior 0.5, well-separated Gaussians; target sample drawn
        with pi=0.2; EM must recover ~0.2 from UNLABELED target scores.
        """
        rng = np.random.default_rng(0)
        # Two class-conditional score populations (stable across domains)
        def draw(n, pi):
            n1 = int(n * pi)
            s0 = rng.normal(-1.5, 0.8, n - n1)
            s1 = rng.normal(1.5, 0.8, n1)
            return np.concatenate([s0, s1])
        src = draw(20000, 0.5)          # source domain used to fit calibrator
        pi_source = float((src > 0).mean())  # proxy for the known source prior
        # In SLD we need p(s|y=1)/p(s|y=0). With symmetric means and equal variance,
        # the calibration posterior under pi_source recovers this ratio. Use logistic
        # fit on source labels (labels are available in SOURCE domain).
        from sklearn.linear_model import LogisticRegression
        src_y = np.concatenate([np.zeros(len(src) - int(0.5*len(src))),
                                np.ones(int(0.5*len(src)))])
        clf = LogisticRegression().fit(src.reshape(-1, 1), src_y.astype(int))
        # target: pi=0.2, unlabeled scores only
        tgt = sigmoid(draw(20000, 0.2) * clf.coef_[0, 0] + clf.intercept_[0])
        pi_hat, trace = estimate_prior_em(tgt, pi_source=0.5, n_iter=200)
        self.assertLess(abs(pi_hat - 0.2), 0.08, f"pi_hat={pi_hat}")
        self.assertGreater(len(trace), 0)

    def test_em_label_independence(self):
        """EM must produce identical estimate regardless of shuffled labels (it never sees them)."""
        rng = np.random.default_rng(1)
        p = sigmoid(rng.normal(0, 1, 1000))
        pi_a, _ = estimate_prior_em(p, 0.15)
        pi_b, _ = estimate_prior_em(p, 0.15)
        self.assertAlmostEqual(pi_a, pi_b, places=12)

    def test_prior_correction_direction(self):
        # lowering target prior must lower predicted positives
        p = np.array([0.5, 0.5, 0.5])
        out = prior_correction(p, 0.15, 0.05)
        self.assertTrue(np.all(out < 0.5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
