"""Methods that combine many detectors."""

from .isolation_forest import IsolationForestParameters
from .percentile_averaging import (
    PercentileAveragingParameters,
    PercentileAveragingProcessor,
)

__all__ = [
    "IsolationForestParameters",
    "PercentileAveragingParameters",
    "PercentileAveragingProcessor",
]
