"""ZeroShotParameters: base class for parameters of zero-shot methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, override

from ...parameter import AnomalyParameters
from ...processor import AnomalyProcessor
from .method import ZeroShotMethod


class ZeroShotParameters(AnomalyParameters, ABC):
    """
    Base class for parameters of zero-shot methods.

    Each concrete subclass names its method in the class statement, such as
    ``class XParameters(ZeroShotParameters, method=ZeroShotMethod.X)``, which
    registers it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : ZeroShotMethod
        The method these parameters configure.
    """

    method: ClassVar[ZeroShotMethod]
    _types: ClassVar[dict[ZeroShotMethod, type[ZeroShotParameters]]] = {}

    def __init_subclass__(cls, *, method: ZeroShotMethod) -> None:
        """Register the subclass as the parameters of its method."""
        super().__init_subclass__()
        if method in ZeroShotParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        ZeroShotParameters._types[method] = cls

    @staticmethod
    def type_of(method: ZeroShotMethod) -> type[ZeroShotParameters]:
        """
        Get the parameter type of a method.

        Parameters
        ----------
        method : ZeroShotMethod
            The method.

        Returns
        -------
        type[ZeroShotParameters]
            The registered parameter type.
        """
        return ZeroShotParameters._types[method]

    @abstractmethod
    @override
    def build_processor(self) -> AnomalyProcessor:
        """
        Build a zero-shot processor.

        Returns
        -------
        AnomalyProcessor
            The processor.
        """
