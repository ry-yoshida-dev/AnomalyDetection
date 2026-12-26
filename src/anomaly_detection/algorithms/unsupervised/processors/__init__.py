"""Processors shared by several unsupervised methods."""

from .protocols import SampleScorerLike
from .sample_scoring import SampleScoringProcessor

__all__ = [
    "SampleScorerLike",
    "SampleScoringProcessor",
]
