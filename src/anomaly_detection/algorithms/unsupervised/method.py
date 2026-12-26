"""UnsupervisedMethod: unsupervised anomaly detection method."""

from enum import Enum


class UnsupervisedMethod(Enum):
    """
    Unsupervised anomaly detection method.

    Attributes
    ----------
    PRINCIPAL_COMPONENT
        Principal component reconstruction error.
    MAHALANOBIS
        Mahalanobis distance from the training mean.
    ONE_CLASS_SVM
        One-class support vector machine.
    K_NEAREST_NEIGHBORS
        Mean distance to the k nearest training samples.
    LOCAL_OUTLIER_FACTOR
        Local outlier factor.
    EMPIRICAL_CUMULATIVE_DISTRIBUTION
        ECOD, the tail probabilities of each feature.
    GAUSSIAN_MIXTURE
        Negative log-likelihood under a Gaussian mixture.
    ISOLATION_FOREST
        Isolation forest.
    PERCENTILE_AVERAGING
        The average of other methods' score percentiles.
    """

    PRINCIPAL_COMPONENT = "PrincipalComponent"
    MAHALANOBIS = "Mahalanobis"
    ONE_CLASS_SVM = "OneClassSVM"
    K_NEAREST_NEIGHBORS = "KNearestNeighbors"
    LOCAL_OUTLIER_FACTOR = "LocalOutlierFactor"
    EMPIRICAL_CUMULATIVE_DISTRIBUTION = "EmpiricalCumulativeDistribution"
    GAUSSIAN_MIXTURE = "GaussianMixture"
    ISOLATION_FOREST = "IsolationForest"
    PERCENTILE_AVERAGING = "PercentileAveraging"
