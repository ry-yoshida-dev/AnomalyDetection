"""ECOD (empirical cumulative distribution-based outlier detection)."""

from .parameter import EmpiricalCumulativeDistributionParameters
from .processor import EmpiricalCumulativeDistributionProcessor

__all__ = [
    "EmpiricalCumulativeDistributionParameters",
    "EmpiricalCumulativeDistributionProcessor",
]
