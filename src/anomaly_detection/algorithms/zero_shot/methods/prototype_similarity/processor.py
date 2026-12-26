"""PrototypeSimilarityProcessor: scores samples by their cosine similarity to reference embeddings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, override

import numpy as np
from array_type import FloatArray, NumericArray
from sklearn.exceptions import NotFittedError

from .....feature_validator import FeatureValidator
from .....processor import AnomalyProcessor
from .unit_normalizer import UnitNormalizer

# Directions closer than this, in the length of their unit-vector difference or
# mean, are lost in rounding noise.
DIRECTION_TOLERANCE: Final[float] = 1e-6


@dataclass(eq=False)
class PrototypeSimilarityProcessor(AnomalyProcessor):
    """
    Scores samples by their cosine similarity to reference embeddings.

    The prototypes must come from the same embedding space as the samples, such
    as text embeddings of "a normal photo" and "a damaged photo" for image
    embeddings of a joint model. Set them with ``set_prototypes`` before scoring.

    Attributes
    ----------
    temperature : float
        The softmax temperature applied to the similarities.
    decision_threshold : float
        The anomaly probability above which a sample is anomalous.
    """

    temperature: float
    decision_threshold: float
    _normal_prototype: FloatArray | None = field(default=None, init=False, repr=False)
    _anomalous_prototype: FloatArray | None = field(
        default=None, init=False, repr=False
    )

    def set_prototypes(
        self, normal_prototypes: NumericArray, anomalous_prototypes: NumericArray
    ) -> None:
        """
        Set the embeddings that describe normal and anomalous samples.

        Each kind is merged into the unit vector of its mean direction.

        Parameters
        ----------
        normal_prototypes : NumericArray
            Embeddings describing normal samples, with shape (n_normal, n_features).
        anomalous_prototypes : NumericArray
            Embeddings describing anomalous samples, with shape
            (n_anomalous, n_features).

        Raises
        ------
        TypeError
            If the prototypes are not plain numeric NumPy arrays.
        ValueError
            If the prototypes are not finite, non-empty matrices, differ in
            dimension, have zero length, cancel out within one kind, or the
            normal and anomalous prototypes point the same way.
        """
        self._normal_prototype = None
        self._anomalous_prototype = None
        FeatureValidator.require_matrix(normal_prototypes)
        FeatureValidator.require_matrix(anomalous_prototypes)
        if normal_prototypes.shape[1] != anomalous_prototypes.shape[1]:
            raise ValueError(
                "Prototypes must have the same number of features, got "
                + f"{normal_prototypes.shape[1]} and {anomalous_prototypes.shape[1]}"
            )
        normal_prototype: FloatArray = self._merge(normal_prototypes)
        anomalous_prototype: FloatArray = self._merge(anomalous_prototypes)
        if np.linalg.norm(anomalous_prototype - normal_prototype) < DIRECTION_TOLERANCE:
            raise ValueError(
                "Normal and anomalous prototypes must point in different directions"
            )
        self._normal_prototype = normal_prototype
        self._anomalous_prototype = anomalous_prototype

    @override
    def _compute_scores(self, X: NumericArray) -> FloatArray:
        if self._normal_prototype is None or self._anomalous_prototype is None:
            raise NotFittedError(
                "Processor has no prototypes yet. Call set_prototypes() first."
            )
        n_features: int = self._normal_prototype.size
        if X.shape[1] != n_features:
            raise ValueError(
                f"X must have {n_features} features as the prototypes do, got {X.shape[1]}"
            )
        difference: FloatArray = self._anomalous_prototype - self._normal_prototype
        logits: FloatArray = UnitNormalizer.normalize(X) @ difference / self.temperature
        # Computed in log space because exp(-logits) overflows at low temperatures.
        return np.exp(-np.logaddexp(0.0, -logits))

    @override
    def _resolve_threshold(self, scores: FloatArray) -> float:
        return self.decision_threshold

    @staticmethod
    def _merge(prototypes: NumericArray) -> FloatArray:
        mean: FloatArray = np.mean(
            UnitNormalizer.normalize(prototypes), axis=0, keepdims=True
        )
        if np.linalg.norm(mean) < DIRECTION_TOLERANCE:
            raise ValueError("Prototypes of one kind must not cancel out")
        return UnitNormalizer.normalize(mean).ravel()
