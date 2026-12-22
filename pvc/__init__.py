"""PVC: Prospective-Validity Certification for temporal-graph evaluation protocols.

Modules:
  calculus   -- A1 information-availability calculus (declarative protocol spec + judge)
  identifiability -- A2 decomposition identifiability propositions (M2)
  auditor    -- A3 automatic leakage auditor (M3)
"""
from . import calculus

__all__ = ["calculus"]
