"""E-A1: unit tests for the information-availability calculus.

Exit criterion (E1): injected known leaks must be flagged 100% correctly.
Run:  python -m pvc.tests.test_calculus
"""
from __future__ import annotations

import unittest

from pvc.calculus import (
    Availability, Channel, Protocol, judge, channel_bounds,
)


# Canonical protocols from the manuscript, expressed declaratively.
def p1_random_full() -> Protocol:
    return Protocol("P1_random_FULL", split="random", edge_policy="sym_all", view="FULL",
                    cross_step_future_edges=0, within_step_order_known=False,
                    aggregate_direction="unresolved", test_period_in_train=True)


def p4_chrono_local() -> Protocol:
    return Protocol("P4_chrono_LOCAL", split="chronological", edge_policy="incoming_past_or_same",
                    view="LOCAL", cross_step_future_edges=0, within_step_order_known=False,
                    aggregate_direction="past_only", test_period_in_train=False)


class TestCalculus(unittest.TestCase):

    # --- baseline protocols -------------------------------------------------
    def test_p4_local_disjoint_is_qualified_without_intra_step_timestamps(self):
        # Same-step incoming edges are ordered only by the heuristic value-flow
        # direction. Without observed intra-step order this is UNRESOLVED, not
        # AVAILABLE, so P4 is QUALIFIED (no proven leak) but not strictly VALID.
        cert = judge(p4_chrono_local())
        self.assertTrue(cert.valid, cert.to_dict())
        self.assertEqual(cert.verdict, "QUALIFIED")
        self.assertEqual(cert.violations, [])
        self.assertFalse(cert.strictly_valid)

    def test_p4_local_is_valid_with_intra_step_timestamps(self):
        # With observed intra-step order the same-step edge becomes AVAILABLE,
        # so the same disjoint protocol is strictly VALID.
        from dataclasses import replace
        p = replace(p4_chrono_local(), within_step_order_known=True)
        cert = judge(p)
        self.assertEqual(cert.verdict, "VALID")
        self.assertTrue(cert.strictly_valid)

    def test_p1_random_full_is_invalid(self):
        cert = judge(p1_random_full())
        self.assertFalse(cert.valid)
        self.assertEqual(cert.verdict, "INVALID")
        flagged = {f.channel for f in cert.violations}
        self.assertIn(Channel.SPLIT, flagged)  # co-location is a definite FUTURE item
        # AGG direction is UNRESOLVED (not a proven leak) -> lives in caveats
        caveated = {f.channel for f in cert.unresolved}
        self.assertIn(Channel.FEAT, caveated)

    # --- injected leaks: each channel must be flagged ----------------------
    def test_injected_future_edge_flagged(self):
        p = Protocol("inj_edge", split="chronological", edge_policy="incoming_past_or_same",
                     view="LOCAL", cross_step_future_edges=200,
                     within_step_order_known=True, aggregate_direction="past_only",
                     test_period_in_train=False)
        cert = judge(p)
        self.assertEqual(cert.verdict, "INVALID")
        self.assertIn(Channel.EDGE, {f.channel for f in cert.violations})

    def test_injected_forward_aggregate_flagged(self):
        p = Protocol("inj_feat", split="chronological", edge_policy="incoming_past_or_same",
                     view="FULL", cross_step_future_edges=0,
                     within_step_order_known=True, aggregate_direction="both",
                     test_period_in_train=False)
        cert = judge(p)
        self.assertEqual(cert.verdict, "INVALID")
        self.assertIn(Channel.FEAT, {f.channel for f in cert.violations})

    def test_injected_test_neighbour_label_flagged(self):
        p = Protocol("inj_label_nb", split="chronological", edge_policy="incoming_past_or_same",
                     view="LOCAL", label_use="test_neighbour_visible",
                     within_step_order_known=True, aggregate_direction="past_only",
                     test_period_in_train=False)
        cert = judge(p)
        self.assertEqual(cert.verdict, "INVALID")
        self.assertIn(Channel.LABEL, {f.channel for f in cert.violations})

    def test_injected_test_self_label_flagged(self):
        p = Protocol("inj_label_self", split="chronological", edge_policy="incoming_past_or_same",
                     view="LOCAL", label_use="test_self_visible",
                     within_step_order_known=True, aggregate_direction="past_only",
                     test_period_in_train=False)
        cert = judge(p)
        self.assertIn(Channel.LABEL, {f.channel for f in cert.violations})

    def test_injected_co_location_flagged(self):
        p = Protocol("inj_split", split="block_random", edge_policy="none", view="FULL",
                     within_step_order_known=True, aggregate_direction="past_only",
                     test_period_in_train=True)
        cert = judge(p)
        self.assertIn(Channel.SPLIT, {f.channel for f in cert.violations})

    # --- unresolved handling: must NOT be counted valid --------------------
    def test_unresolved_within_step_is_qualified_not_strict(self):
        p = Protocol("unres", split="chronological", edge_policy="sym_all", view="FULL",
                     cross_step_future_edges=0, within_step_order_known=False,
                     aggregate_direction="past_only", test_period_in_train=False)
        cert = judge(p)
        self.assertTrue(cert.valid)            # no definite leak
        self.assertFalse(cert.strictly_valid)  # but not fully certifiable
        self.assertEqual(cert.verdict, "QUALIFIED")
        self.assertTrue(cert.unresolved)

    def test_tabular_no_graph_p2_equals_p3(self):
        # XGBoost does not consume edges: both protocols instantiate edge_policy="none".
        common = dict(split="chronological", view="FULL", within_step_order_known=True,
                      aggregate_direction="past_only", test_period_in_train=False,
                      edge_policy="none")
        p2 = Protocol("P2_xgb", **common)
        p3 = Protocol("P3_xgb", **common)
        self.assertEqual(judge(p2).findings, judge(p3).findings)
        self.assertEqual(judge(p2).verdict, judge(p3).verdict)
        self.assertNotIn(Channel.EDGE, {f.channel for f in judge(p2).findings})

    # --- identification intervals ------------------------------------------
    def test_channel_bounds_widen_for_unresolved(self):
        b_valid = channel_bounds(p4_chrono_local())
        b_unres = channel_bounds(Protocol("u", split="chronological", edge_policy="none",
                                          view="FULL", aggregate_direction="unresolved",
                                          test_period_in_train=False))
        # FEAT bound must widen when aggregate direction is unresolved
        self.assertLess(b_valid["feat"][1], b_unres["feat"][1] + 1e-12)
        self.assertGreaterEqual(b_unres["feat"][1] - b_unres["feat"][0], 0.99)


if __name__ == "__main__":
    unittest.main(verbosity=2)
