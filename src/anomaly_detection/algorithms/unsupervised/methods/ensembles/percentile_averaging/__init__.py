"""Combines several unsupervised methods by averaging the percentiles of their scores among their own out-of-fold training scores, so methods on different score scales weigh equally."""

from .parameter import PercentileAveragingParameters
from .processor import PercentileAveragingProcessor

__all__ = [
    "PercentileAveragingParameters",
    "PercentileAveragingProcessor",
]
