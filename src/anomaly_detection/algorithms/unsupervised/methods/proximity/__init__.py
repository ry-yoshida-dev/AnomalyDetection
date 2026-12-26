"""Methods that score samples by their distances to the nearest training samples."""

from .k_nearest_neighbors import KNearestNeighborsParameters, KNearestNeighborsProcessor
from .local_outlier_factor import (
    LocalOutlierFactorParameters,
    LocalOutlierFactorProcessor,
)

__all__ = [
    "KNearestNeighborsParameters",
    "KNearestNeighborsProcessor",
    "LocalOutlierFactorParameters",
    "LocalOutlierFactorProcessor",
]
