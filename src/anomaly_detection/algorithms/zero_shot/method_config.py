"""ZeroShotMethodConfig: a zero-shot method and its parameters, as written in a config section."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer

from .method import ZeroShotMethod
from .parameter import ZeroShotParameters

if TYPE_CHECKING:
    from ...processor import AnomalyProcessor


@dataclass(frozen=True, eq=False)
class ZeroShotMethodConfig:
    """
    A zero-shot method and its parameters, as written in a config section.

    Builds from a section such as ``{method: PrototypeSimilarity, parameters: {...}}``
    through DataclassInitializer or DictConfigHandler. The parameters are
    validated on construction, and two configs are equal when they build equal
    parameters.

    Attributes
    ----------
    method : ZeroShotMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass; missing fields take their
        defaults.
    """

    method: ZeroShotMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the parameters."""
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        """Compare the parameters the configs build."""
        if not isinstance(other, ZeroShotMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    def build_parameters(self) -> ZeroShotParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        ZeroShotParameters
            The parameters.
        """
        return DataclassInitializer.build(
            ZeroShotParameters.type_of(self.method), self.parameters
        )

    def build_processor(self) -> AnomalyProcessor:
        """
        Build the processor of the method.

        Returns
        -------
        AnomalyProcessor
            The processor.
        """
        return self.build_parameters().build_processor()
