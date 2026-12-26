"""SupervisedParameters: base class for parameters of supervised methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, override

from ...parameter import AnomalyParameters
from ...validators import ParameterValidator
from .method import SupervisedMethod
from .processor import SupervisedProcessor


@dataclass(frozen=True, kw_only=True)
class SupervisedParameters(AnomalyParameters, ABC):
    """
    Base class for parameters of supervised methods.

    Each concrete subclass names its method in the class statement, such as
    ``class XParameters(SupervisedParameters, method=SupervisedMethod.X)``, which registers
    it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : SupervisedMethod
        The method these parameters configure.
    decision_threshold : float
        The anomaly probability above which a sample is anomalous, in (0, 1).
    is_class_balanced : bool
        Whether samples are weighted inversely to their class frequency, which
        keeps rare anomalies from being ignored.

    Raises
    ------
    TypeError
        If the threshold is not a real number or is_class_balanced is not a bool.
    ValueError
        If the threshold is outside (0, 1).
    """

    decision_threshold: float = 0.5
    is_class_balanced: bool = True

    method: ClassVar[SupervisedMethod]
    _types: ClassVar[dict[SupervisedMethod, type[SupervisedParameters]]] = {}

    def __init_subclass__(cls, *, method: SupervisedMethod) -> None:
        """Register the subclass as the parameters of its method."""
        super().__init_subclass__()
        if method in SupervisedParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        SupervisedParameters._types[method] = cls

    @staticmethod
    def type_of(method: SupervisedMethod) -> type[SupervisedParameters]:
        """
        Get the parameter type of a method.

        Parameters
        ----------
        method : SupervisedMethod
            The method.

        Returns
        -------
        type[SupervisedParameters]
            The registered parameter type.
        """
        return SupervisedParameters._types[method]

    def __post_init__(self) -> None:
        """Validate the parameters."""
        ParameterValidator.require_real_numbers(
            decision_threshold=self.decision_threshold
        )
        ParameterValidator.require_instances(
            bool, is_class_balanced=self.is_class_balanced
        )
        if not 0.0 < self.decision_threshold < 1.0:
            raise ValueError(
                f"decision_threshold must be in (0, 1), got {self.decision_threshold}"
            )

    @abstractmethod
    @override
    def build_processor(self) -> SupervisedProcessor:
        """
        Build an unfitted supervised processor.

        Returns
        -------
        SupervisedProcessor
            The processor.
        """
