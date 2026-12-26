"""Compares samples with given embeddings of normal and anomalous, such as text embeddings from the same joint model as the samples."""

from .parameter import PrototypeSimilarityParameters
from .processor import PrototypeSimilarityProcessor

__all__ = [
    "PrototypeSimilarityParameters",
    "PrototypeSimilarityProcessor",
]
