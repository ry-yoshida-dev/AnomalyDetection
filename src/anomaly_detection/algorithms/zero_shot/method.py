"""ZeroShotMethod: zero-shot anomaly detection method."""

from enum import Enum


class ZeroShotMethod(Enum):
    """
    Zero-shot anomaly detection method.

    Attributes
    ----------
    PROTOTYPE_SIMILARITY
        Cosine similarity to embeddings of normal and anomalous.
    MUTUAL_SCORING
        Distances to the other samples of the batch.
    """

    PROTOTYPE_SIMILARITY = "PrototypeSimilarity"
    MUTUAL_SCORING = "MutualScoring"
