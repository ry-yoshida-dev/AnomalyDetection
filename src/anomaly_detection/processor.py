"""AnomalyProcessor: decides whether feature vectors are normal or anomalous."""

from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import BoolArray, FloatArray, NumericArray

from .feature_validator import FeatureValidator


class AnomalyProcessor(ABC):
    """
    Decides whether feature vectors are normal or anomalous.

    A higher score always means more anomalous, and a sample is anomalous when
    its score exceeds the threshold. How the scorer is prepared differs by
    family, so ``fit`` is defined by the families that need it.
    """

    def score(self, X: NumericArray) -> FloatArray:
        """
        Compute anomaly scores.

        Parameters
        ----------
        X : NumericArray
            The feature matrix with shape (n_samples, n_features).

        Returns
        -------
        FloatArray
            The scores with shape (n_samples,); higher is more anomalous.

        Raises
        ------
        TypeError
            If the features are not a plain numeric NumPy array, such as a masked
            array or a matrix.
        ValueError
            If the features are not a finite, non-empty 2-D matrix, or their
            scaled values cannot be represented.
        NotFittedError
            If the processor requires fitting and has not been fitted.
        """
        self._validate_features(X)
        return self._compute_scores(X)

    def predict(self, X: NumericArray) -> BoolArray:
        """
        Decide which samples are anomalous.

        Parameters
        ----------
        X : NumericArray
            The feature matrix with shape (n_samples, n_features).

        Returns
        -------
        BoolArray
            True for anomalous samples, with shape (n_samples,).

        Raises
        ------
        TypeError
            If the features are not a plain numeric NumPy array, such as a masked
            array or a matrix.
        ValueError
            If the features are not a finite, non-empty 2-D matrix, or their
            scaled values cannot be represented.
        NotFittedError
            If the processor requires fitting and has not been fitted.
        """
        scores: FloatArray = self.score(X)
        return scores > self._resolve_threshold(scores)

    def _validate_features(self, X: NumericArray) -> None:
        """Check the features before scoring; families that scale them leave it to the scaler."""
        FeatureValidator.require_matrix(X)

    @abstractmethod
    def _compute_scores(self, X: NumericArray) -> FloatArray: ...

    @abstractmethod
    def _resolve_threshold(self, scores: FloatArray) -> float: ...
