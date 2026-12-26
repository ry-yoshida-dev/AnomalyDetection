"""PrototypeSimilarityParameters: parameters for comparing samples with reference embeddings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

from parameter_validator import ParameterValidator

from ...method import ZeroShotMethod
from ...parameter import ZeroShotParameters
from .processor import PrototypeSimilarityProcessor


@dataclass(frozen=True)
class PrototypeSimilarityParameters(
    ZeroShotParameters, method=ZeroShotMethod.PROTOTYPE_SIMILARITY
):
    """
    Parameters for comparing samples with reference embeddings.

    The embeddings themselves are data rather than settings, so they are given
    to the processor through ``set_prototypes``.

    Attributes
    ----------
    temperature : float
        The softmax temperature, positive and finite; lower values make the
        scores more decisive.
    decision_threshold : float
        The anomaly probability above which a sample is anomalous, in (0, 1).

    Raises
    ------
    TypeError
        If the temperature or threshold is not a real number.
    ValueError
        If the temperature or threshold is out of range.
    """

    temperature: float = 0.01
    decision_threshold: float = 0.5

    def __post_init__(self) -> None:
        """Validate the parameters."""
        ParameterValidator.require_real_numbers(
            temperature=self.temperature, decision_threshold=self.decision_threshold
        )
        if not 0.0 < self.temperature < math.inf:
            raise ValueError(
                f"temperature must be positive and finite, got {self.temperature}"
            )
        if not 0.0 < self.decision_threshold < 1.0:
            raise ValueError(
                f"decision_threshold must be in (0, 1), got {self.decision_threshold}"
            )

    @override
    def build_processor(self) -> PrototypeSimilarityProcessor:
        """
        Build a prototype similarity processor without prototypes.

        Returns
        -------
        PrototypeSimilarityProcessor
            The processor; call ``set_prototypes`` before scoring.
        """
        return PrototypeSimilarityProcessor(
            temperature=self.temperature, decision_threshold=self.decision_threshold
        )
