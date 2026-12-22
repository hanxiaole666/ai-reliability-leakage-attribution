import numpy as np

from timestep_curve_v2 import one_seed


def test_stratified_aggregator_tracks_prevalence():
    result = {
        "test_y": np.array([0, 1, 0, 1, 1, 1], dtype=int),
        "test_time": np.array([38, 38, 39, 39, 39, 39], dtype=int),
        "test_prob": np.array([0.1, 0.9, 0.9, 0.1, 0.2, 0.3], dtype=float),
    }
    strata, pooled, macro, weighted = one_seed(result)
    assert list(strata.step) == [38, 39]
    assert list(strata.n_illicit) == [1, 3]
    assert 0 <= pooled <= 1
    assert 0 <= macro <= 1
    assert 0 <= weighted <= 1
    assert weighted < macro  # the low-AP step has three times the positives
