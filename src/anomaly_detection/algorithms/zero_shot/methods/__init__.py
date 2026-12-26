"""Zero-shot methods, each with its parameter class and processor."""

from .mutual_scoring import MutualScoringParameters, MutualScoringProcessor
from .prototype_similarity import (
    PrototypeSimilarityParameters,
    PrototypeSimilarityProcessor,
)

__all__ = [
    "MutualScoringParameters",
    "MutualScoringProcessor",
    "PrototypeSimilarityParameters",
    "PrototypeSimilarityProcessor",
]
