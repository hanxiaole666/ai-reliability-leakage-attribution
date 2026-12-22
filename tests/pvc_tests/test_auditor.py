"""E-A3 tests: automatic auditor correctness on released result CSVs."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pvc.auditor import (  # noqa: E402
    canonical_protocols, facts_from_audit, audit_protocols,
    decomposition_with_ci,
)


class TestAuditor(unittest.TestCase):

    def test_canonical_protocols_6_and_p4_valid(self):
        facts = facts_from_audit({"edges_with_future_source": 0})
        protos = canonical_protocols(facts)
        self.assertEqual(len(protos), 6)
        df = audit_protocols(protos, "toy-graph")
        self.assertEqual(len(df), 6)
        row = df[df["protocol"] == "P4_chrono_LOCAL"].iloc[0]
        # Without observed intra-step timestamps, same-step incoming edges are
        # UNRESOLVED, so the canonical P4 is QUALIFIED, not strictly VALID.
        self.assertEqual(row["verdict"], "QUALIFIED")
        self.assertFalse(row["strictly_valid"])
        self.assertTrue(row["valid"])

    def test_certificates_include_all_channels(self):
        facts = facts_from_audit({"edges_with_future_source": 200})
        protos = canonical_protocols(facts)
        df = audit_protocols(protos, "leaky-graph")
        p1 = df[df["protocol"] == "P1_random_FULL"].iloc[0]
        self.assertIn("edge.future_source", p1["violations"])
        self.assertIn("split.co_location", p1["violations"])

    def test_unrecorded_edge_time_never_valid(self):
        """A graph without recorded edge timestamps must not be strictly certified."""
        facts = facts_from_audit({"source": "address_snapshot"})  # no future-edge field
        self.assertFalse(facts["edge_time_recorded"])
        protos = canonical_protocols(facts)
        df = audit_protocols(protos, "no-time-graph")
        self.assertFalse((df["verdict"] == "VALID").any())
        p4 = df[df["protocol"] == "P4_chrono_LOCAL"].iloc[0]
        self.assertIn("edge.time_not_recorded", p4["caveats"])

    def test_decomposition_telescopes(self):
        means = {"P1": 0.919, "P2b": 0.898, "P2": 0.501}
        dec = decomposition_with_ci(means, ["P1", "P2b", "P2"])
        total = dec["delta"].sum()
        self.assertAlmostEqual(total, 0.919 - 0.501, places=6)
        self.assertEqual(len(dec), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
