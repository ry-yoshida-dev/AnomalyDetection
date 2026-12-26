"""NeighborsMetric: distance metric for neighbor-based methods."""

from enum import Enum

from data_scaler import FeatureScaling, ScalingKind


class NeighborsMetric(Enum):
    """
    Distance metric for neighbor-based methods.

    Attributes
    ----------
    EUCLIDEAN
        Euclidean distance.
    MANHATTAN
        Manhattan distance.
    CHEBYSHEV
        Chebyshev distance.
    COSINE
        Cosine distance.
    """

    EUCLIDEAN = "euclidean"
    MANHATTAN = "manhattan"
    CHEBYSHEV = "chebyshev"
    COSINE = "cosine"

    def require_compatible_scaling(self, scaling: FeatureScaling) -> None:
        """
        Check that a feature scaling leaves the metric meaningful.

        Cosine distance needs a scaling that keeps the origin, such as NONE,
        MAX_ABS, or UNIT_NORM, because shifting moves typical samples to the
        zero vector, which has no direction.

        Parameters
        ----------
        scaling : FeatureScaling
            The scaling applied before distances are computed.

        Raises
        ------
        ValueError
            If cosine distance is combined with a scaling that shifts or
            reshapes the features.
        """
        match self, scaling.kind:
            case NeighborsMetric.COSINE, ScalingKind.AFFINE | ScalingKind.MONOTONIC:
                raise ValueError(
                    f"Cosine distance needs a scaling that keeps the origin, got {scaling}"
                )
            case _:
                pass
