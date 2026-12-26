"""Negative log-likelihood under a Gaussian mixture fitted to the training samples, scored through `SampleScoringProcessor`."""

from .covariance_structure import CovarianceStructure
from .parameter import GaussianMixtureParameters

__all__ = [
    "CovarianceStructure",
    "GaussianMixtureParameters",
]
