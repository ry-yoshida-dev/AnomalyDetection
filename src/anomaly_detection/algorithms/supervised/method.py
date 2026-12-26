"""SupervisedMethod: supervised anomaly detection method."""

from enum import Enum


class SupervisedMethod(Enum):
    """
    Supervised anomaly detection method.

    Attributes
    ----------
    LOGISTIC_REGRESSION
        Logistic regression.
    RANDOM_FOREST
        Random forest.
    HIST_GRADIENT_BOOSTING
        Histogram-based gradient boosting.
    """

    LOGISTIC_REGRESSION = "LogisticRegression"
    RANDOM_FOREST = "RandomForest"
    HIST_GRADIENT_BOOSTING = "HistGradientBoosting"
