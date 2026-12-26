"""UnsupervisedParameters: base class for parameters of unsupervised methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, override

from parameter_validator import ParameterValidator

from ...parameter import AnomalyParameters
from .method import UnsupervisedMethod
from .processor import UnsupervisedProcessor


@dataclass(frozen=True, kw_only=True)
class UnsupervisedParameters(AnomalyParameters, ABC):
    """
    Base class for parameters of unsupervised methods.

    Each concrete subclass names its method in the class statement, such as
    ``class XParameters(UnsupervisedParameters, method=UnsupervisedMethod.X)``, which registers
    it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : UnsupervisedMethod
        The method these parameters configure.
    contamination : float
        The expected fraction of anomalous training samples, in (0, 1). With
        purely normal training samples, it approximates the false positive rate.

    Raises
    ------
    TypeError
        If contamination is not a real number.
    ValueError
        If contamination is outside (0, 1).
    """

    contamination: float = 0.01

    method: ClassVar[UnsupervisedMethod]
    _types: ClassVar[dict[UnsupervisedMethod, type[UnsupervisedParameters]]] = {}

    def __init_subclass__(cls, *, method: UnsupervisedMethod) -> None:
        """Register the subclass as the parameters of its method."""
        super().__init_subclass__()
        if method in UnsupervisedParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        UnsupervisedParameters._types[method] = cls

    @staticmethod
    def type_of(method: UnsupervisedMethod) -> type[UnsupervisedParameters]:
        """
        Get the parameter type of a method.

        Parameters
        ----------
        method : UnsupervisedMethod
            The method.

        Returns
        -------
        type[UnsupervisedParameters]
            The registered parameter type.
        """
        return UnsupervisedParameters._types[method]

    def __post_init__(self) -> None:
        """Validate the parameters."""
        ParameterValidator.require_real_numbers(contamination=self.contamination)
        if not 0.0 < self.contamination < 1.0:
            raise ValueError(
                f"contamination must be in (0, 1), got {self.contamination}"
            )

    @abstractmethod
    @override
    def build_processor(self) -> UnsupervisedProcessor:
        """
        Build an unfitted unsupervised processor.

        Returns
        -------
        UnsupervisedProcessor
            The processor.
        """
