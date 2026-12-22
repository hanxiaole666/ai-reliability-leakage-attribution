"""A1 -- Information-Availability Calculus.

A declarative, computable language for stating WHEN each information item becomes
available, and for judging whether an evaluation protocol is prospective-valid for
a target node at its decision time.

Novel structure (exploration): instead of hard-coding named protocols P1..P6, we
model a protocol as a 4-tuple of *information policies* and reduce the legacy
four-channel taxonomy to predicates over an availability lattice. One judge
function (`judge`) decides validity for any protocol that can be instantiated on
any temporal graph, which is the formal core of the certification framework.

Data model
----------
InfoItem: an atomic piece of information with a symbolic availability time.
Availability is a partial order; AVAILABLE(at or before decision) < FUTURE >
UNRESOLVED (within-step order unknowable from released data).

Protocol: (D_train, D_test, V, F) where
  V = visibility mask :: channel -> bool   (which channels the scorer may consume)
  F = feature view                          (LOCAL / AGG / FULL)
and split policy determines co-location (test period intersecting training).

Judge result: a Certificate with per-channel findings and an overall verdict.
The judge is intentionally conservative: UNRESOLVED does NOT count as valid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Availability lattice
# ---------------------------------------------------------------------------


class Availability(Enum):
    """Symbolic availability of an information item relative to decision time t_v."""

    AVAILABLE = "available"      # tau(i) <= t_v: may be consumed prospectively
    FUTURE = "future"            # tau(i) >  t_v: look-ahead, invalid
    UNRESOLVED = "unresolved"    # within-step order unknown: cannot certify

    @property
    def ok(self) -> bool:
        return self is Availability.AVAILABLE


class Channel(str, Enum):
    EDGE = "edge"       # messages from neighbours
    SPLIT = "split"     # train/test co-location
    FEAT = "feat"       # pre-aggregated features
    LABEL = "label"     # labels entering loss / weighting / evaluation

    @property
    def symbol(self) -> str:
        return {
            "edge": r"$\mathcal{L}_{edge}$",
            "split": r"$\mathcal{L}_{split}$",
            "feat": r"$\mathcal{L}_{feat}$",
            "label": r"$\mathcal{L}_{label}$",
        }[self.value]


# ---------------------------------------------------------------------------
# Information items and protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InfoItem:
    """An atomic information item consumed by a scorer.

    availability is symbolic and is derived from (i) the item's own temporal
    origin and (ii) graph metadata (e.g. whether within-step order is known).
    """

    name: str
    channel: Channel
    availability: Availability
    note: str = ""


@dataclass(frozen=True)
class Protocol:
    """Declarative evaluation protocol = (D_train, D_test, V, F) + graph facts.

    split:       "random" | "block_random" | "chronological"
    edge_policy: "sym_all" | "incoming_past_or_same" | "none"
    view:        "LOCAL" | "AGG" | "FULL"
    label_use:   "train_only" | "test_neighbour_visible" | "test_self_visible"

    graph_facts: metadata about what the released data can actually certify.
      cross_step_future_edges : int   count of edges with t_src > t_dst
      within_step_order_known : bool  whether intra-step timestamps are released
      aggregate_direction     : str   "past_only" | "both" | "unresolved"
      test_period_in_train    : bool  whether any test time step appears in training
    """

    name: str
    split: str
    edge_policy: str
    view: str
    label_use: str = "train_only"
    cross_step_future_edges: int = 0
    within_step_order_known: bool = False
    aggregate_direction: str = "unresolved"
    test_period_in_train: bool = False
    edge_time_recorded: bool = True   # False => edge timestamps absent (e.g. address snapshot)

    def validate(self) -> None:
        assert self.split in {"random", "block_random", "chronological"}, self.split
        assert self.edge_policy in {"sym_all", "incoming_past_or_same", "none"}, self.edge_policy
        assert self.view in {"LOCAL", "AGG", "FULL"}, self.view
        assert self.label_use in {"train_only", "test_neighbour_visible", "test_self_visible"}, self.label_use
        assert self.aggregate_direction in {"past_only", "both", "unresolved"}, self.aggregate_direction

    # ---- derivation of information items from the declarative spec ---------

    def items(self) -> List[InfoItem]:
        """Materialise the information items this protocol lets the scorer see."""
        self.validate()
        out: List[InfoItem] = []

        # (1) edge channel -----------------------------------------------------
        if self.edge_policy == "none":
            pass  # tabular models: no message passing
        elif not self.edge_time_recorded:
            # The graph has no per-edge time semantics (e.g. an address-cluster
            # snapshot). Absence of a measurement must NOT be read as "zero future
            # edges"; it is an unresolved caveat that prevents strict certification.
            out.append(InfoItem("edge.time_not_recorded", Channel.EDGE, Availability.UNRESOLVED,
                                "edge timestamps absent; future-source status not measurable"))
        elif self.edge_policy == "incoming_past_or_same":
            # Strict-past incoming edges (t_src < t_dst) are unambiguously available.
            # Same-step incoming edges (t_src == t_dst) are available ONLY if the
            # intra-step order is actually observed. The released value-flow
            # direction (u -> v) is a heuristic proxy, not a timestamp, so treating
            # it as proof of same-step order would contradict the stated caveat
            # that within-step look-ahead cannot be excluded. Under the three-valued
            # calculus, unproven availability is UNRESOLVED, not AVAILABLE.
            if self.cross_step_future_edges > 0:
                out.append(InfoItem("edge.future_source", Channel.EDGE, Availability.FUTURE,
                                    f"{self.cross_step_future_edges} edges have t_src > t_dst"))
            else:
                out.append(InfoItem("edge.incoming_strict_past", Channel.EDGE, Availability.AVAILABLE,
                                    "incoming edges with t_src < t_dst, unambiguously in the past"))
                if self.within_step_order_known:
                    out.append(InfoItem("edge.incoming_same_step", Channel.EDGE, Availability.AVAILABLE,
                                        "same-step incoming edges; intra-step order observed"))
                else:
                    out.append(InfoItem("edge.incoming_same_step", Channel.EDGE, Availability.UNRESOLVED,
                                        "same-step incoming edges ordered only by heuristic value-flow "
                                        "direction, not observed timestamps; within-step order not certified"))
        elif self.edge_policy == "sym_all":
            # Symmetrisation ADDS outgoing same-step neighbours as message sources;
            # those successors may occur after the target within the coarse step.
            if not self.within_step_order_known:
                out.append(InfoItem("edge.outgoing_same_step", Channel.EDGE, Availability.UNRESOLVED,
                                    "symmetrised edges may read same-step successors"))
            else:
                out.append(InfoItem("edge.outgoing_known", Channel.EDGE, Availability.AVAILABLE))
            if self.cross_step_future_edges > 0:
                out.append(InfoItem("edge.future_source", Channel.EDGE, Availability.FUTURE))

        # (2) feature channel --------------------------------------------------
        if self.view in ("FULL", "AGG"):
            if self.aggregate_direction == "past_only":
                out.append(InfoItem("feature.aggregate_past", Channel.FEAT, Availability.AVAILABLE))
            elif self.aggregate_direction == "both":
                out.append(InfoItem("feature.aggregate_future", Channel.FEAT, Availability.FUTURE,
                                    "aggregate encodes two temporal directions"))
            else:  # unresolved
                out.append(InfoItem("feature.aggregate_direction", Channel.FEAT, Availability.UNRESOLVED,
                                    "temporal direction of aggregate not identifiable"))
            if not self.within_step_order_known:
                out.append(InfoItem("feature.aggregate_same_step", Channel.FEAT, Availability.UNRESOLVED,
                                    "aggregates may include same-step neighbours"))
        if self.view in ("FULL", "LOCAL"):
            out.append(InfoItem("feature.local", Channel.FEAT, Availability.AVAILABLE,
                                "local features assumed available at decision time"))

        # (3) split channel ----------------------------------------------------
        if self.test_period_in_train:
            out.append(InfoItem("split.co_location", Channel.SPLIT, Availability.FUTURE,
                                "test time step intersects training (transductive co-location)"))
        else:
            out.append(InfoItem("split.disjoint", Channel.SPLIT, Availability.AVAILABLE))

        # (4) label channel ----------------------------------------------------
        if self.label_use == "train_only":
            out.append(InfoItem("label.train_only", Channel.LABEL, Availability.AVAILABLE))
        elif self.label_use == "test_neighbour_visible":
            out.append(InfoItem("label.test_neighbour", Channel.LABEL, Availability.FUTURE,
                                "test-time neighbour labels visible at inference"))
        else:  # test_self_visible
            out.append(InfoItem("label.test_self", Channel.LABEL, Availability.FUTURE,
                                "test node's own label visible"))
        return out


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------


@dataclass
class Finding:
    channel: Channel
    item: str
    availability: Availability
    note: str


@dataclass
class Certificate:
    name: str
    verdict: str                       # "VALID" | "QUALIFIED" | "INVALID"
    valid: bool                        # no definite FUTURE leak (may still be QUALIFIED)
    strictly_valid: bool               # every item AVAILABLE (full certification)
    findings: List[Finding] = field(default_factory=list)
    violations: List[Finding] = field(default_factory=list)
    unresolved: List[Finding] = field(default_factory=list)

    def by_channel(self) -> Dict[str, List[Finding]]:
        d: Dict[str, List[Finding]] = {c.value: [] for c in Channel}
        for f in self.findings:
            d[f.channel.value].append(f)
        return d

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "verdict": self.verdict,
            "valid": self.valid,
            "strictly_valid": self.strictly_valid,
            "per_channel": {
                ch: [
                    {"item": f.item, "availability": f.availability.value, "note": f.note}
                    for f in fs
                ]
                for ch, fs in self.by_channel().items()
            },
            "violations": [f.item for f in self.violations],
            "unresolved": [f.item for f in self.unresolved],
        }


def judge(protocol: Protocol) -> Certificate:
    """Reduce a protocol to a prospective-validity certificate.

    Decision rule (three-valued, conservative but non-degenerate):
      * any FUTURE item      -> INVALID   (definite look-ahead; valid=False)
      * else any UNRESOLVED  -> QUALIFIED (no definite leak, but cannot be fully
                                certified from released data; valid=True,
                                strictly_valid=False, caveats recorded)
      * else all AVAILABLE   -> VALID     (strictly certified)
    UNRESOLVED is never silently counted as strict certification, but is also
    not conflated with a proven leak -- this preserves discriminative power.
    """
    cert = Certificate(name=protocol.name, verdict="VALID", valid=True, strictly_valid=True)
    for item in protocol.items():
        finding = Finding(item.channel, item.name, item.availability, item.note)
        cert.findings.append(finding)
        if item.availability is Availability.FUTURE:
            cert.violations.append(finding)
        elif item.availability is Availability.UNRESOLVED:
            cert.unresolved.append(finding)

    if cert.violations:
        cert.verdict, cert.valid, cert.strictly_valid = "INVALID", False, False
    elif cert.unresolved:
        cert.verdict, cert.valid, cert.strictly_valid = "QUALIFIED", True, False
    else:
        cert.verdict, cert.valid, cert.strictly_valid = "VALID", True, True
    return cert


def channel_bounds(protocol: Protocol) -> Dict[str, Tuple[float, float]]:
    """Return an identification-interval view over channels.

    AVAILABLE -> contribution identifiable in [0, 1] once measured;
    FUTURE    -> contributes a strictly positive bias lower bound (0, 1];
    UNRESOLVED-> fully bounded [0, 1] (cannot be point-identified).
    This is the language used by A2 (identifiability propositions).
    """
    bounds = {c.value: (0.0, 0.0) for c in Channel}
    for item in protocol.items():
        lo, hi = bounds[item.channel.value]
        if item.availability is Availability.FUTURE:
            lo, hi = max(lo, 0.0), max(hi, 1.0)
        elif item.availability is Availability.UNRESOLVED:
            lo, hi = 0.0, 1.0
        bounds[item.channel.value] = (lo, hi)
    return bounds


__all__ = [
    "Availability", "Channel", "InfoItem", "Protocol", "Finding",
    "Certificate", "judge", "channel_bounds",
]
