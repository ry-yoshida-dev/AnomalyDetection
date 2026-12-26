"""Histogram gradient boosting on unscaled features, without early stopping so that no anomalous samples are held back."""

from .parameter import HistGradientBoostingParameters

__all__ = [
    "HistGradientBoostingParameters",
]
