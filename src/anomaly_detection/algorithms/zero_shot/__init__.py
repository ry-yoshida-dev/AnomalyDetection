"""Methods that need no training samples of the target, and therefore have no `fit`."""

from .method import ZeroShotMethod
from .method_config import ZeroShotMethodConfig
from .methods import (
    MutualScoringParameters,
    MutualScoringProcessor,
    PrototypeSimilarityParameters,
    PrototypeSimilarityProcessor,
)
from .parameter import ZeroShotParameters

__all__ = [
    "MutualScoringParameters",
    "MutualScoringProcessor",
    "PrototypeSimilarityParameters",
    "PrototypeSimilarityProcessor",
    "ZeroShotMethod",
    "ZeroShotMethodConfig",
    "ZeroShotParameters",
]
