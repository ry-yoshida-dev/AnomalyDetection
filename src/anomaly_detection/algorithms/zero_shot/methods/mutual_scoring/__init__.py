"""Scores each sample against the other samples of the same batch, assuming anomalies are rare and unlike the rest."""

from .parameter import MutualScoringParameters
from .processor import MutualScoringProcessor

__all__ = [
    "MutualScoringParameters",
    "MutualScoringProcessor",
]
