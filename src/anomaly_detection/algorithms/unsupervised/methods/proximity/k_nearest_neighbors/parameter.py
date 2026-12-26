from dataclasses import dataclass
from typing import override

from data_scaler import FeatureScaling, ScalingKind
from sklearn.neighbors import NearestNeighbors

from ......neighbors_metric import NeighborsMetric
from ......validators import ParameterValidator
from ....method import UnsupervisedMethod
from ....parameter import UnsupervisedParameters
from .processor import KNearestNeighborsProcessor


@dataclass(frozen=True)
class KNearestNeighborsParameters(
    UnsupervisedParameters, method=UnsupervisedMethod.K_NEAREST_NEIGHBORS
):
    """
    Parameters for scoring by the distance to the nearest training samples.

    Attributes
    ----------
    n_neighbors : int
        Number of neighbors averaged; must be below the number of samples.
    metric : NeighborsMetric
        The distance metric. Cosine distance needs a scaling that keeps the
        origin, such as NONE, MAX_ABS, or UNIT_NORM, because shifting moves
        typical samples to the zero vector, which has no direction.
    scaling : FeatureScaling
        Feature scaling; distances depend on feature scale.
    n_jobs : int | None
        Number of parallel jobs.

    Raises
    ------
    TypeError
        If a count is not an integer, or metric or scaling is not of its Enum.
    ValueError
        If n_neighbors is not positive, n_jobs is 0, or cosine distance is
        combined with a scaling that shifts the features.
    """

    n_neighbors: int = 5
    metric: NeighborsMetric = NeighborsMetric.EUCLIDEAN
    scaling: FeatureScaling = FeatureScaling.STANDARD
    n_jobs: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_integers(
            n_neighbors=self.n_neighbors, n_jobs=self.n_jobs
        )
        ParameterValidator.require_instances(NeighborsMetric, metric=self.metric)
        ParameterValidator.require_instances(FeatureScaling, scaling=self.scaling)
        ParameterValidator.require_job_count(self.n_jobs)
        if self.n_neighbors <= 0:
            raise ValueError(
                f"n_neighbors must be greater than 0, got {self.n_neighbors}"
            )
        is_origin_moved: bool = self.scaling.kind in (
            ScalingKind.AFFINE,
            ScalingKind.MONOTONIC,
        )
        if self.metric is NeighborsMetric.COSINE and is_origin_moved:
            raise ValueError(
                f"Cosine distance needs a scaling that keeps the origin, got {self.scaling}"
            )

    @override
    def build_processor(self) -> KNearestNeighborsProcessor:
        """
        Build an unfitted k-nearest neighbors processor.

        Returns
        -------
        KNearestNeighborsProcessor
            The processor.
        """
        return KNearestNeighborsProcessor(
            contamination=self.contamination,
            scaling=self.scaling,
            estimator=NearestNeighbors(
                n_neighbors=self.n_neighbors,
                metric=self.metric.value,
                n_jobs=self.n_jobs,
            ),
        )
