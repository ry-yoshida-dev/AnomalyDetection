"""SupervisedMethodConfig: a supervised method and its parameters, as written in a config section."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer

from .method import SupervisedMethod
from .parameter import SupervisedParameters

if TYPE_CHECKING:
    from .processor import SupervisedProcessor


@dataclass(frozen=True, eq=False)
class SupervisedMethodConfig:
    """
    A supervised method and its parameters, as written in a config section.

    Builds from a section such as ``{method: LogisticRegression, parameters: {...}}``
    through DataclassInitializer or DictConfigHandler. The parameters are
    validated on construction, and two configs are equal when they build equal
    parameters.

    Attributes
    ----------
    method : SupervisedMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass; missing fields take their
        defaults.
    """

    method: SupervisedMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the parameters."""
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        """Compare the parameters the configs build."""
        if not isinstance(other, SupervisedMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    def build_parameters(self) -> SupervisedParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        SupervisedParameters
            The parameters.
        """
        return DataclassInitializer.build(
            SupervisedParameters.type_of(self.method), self.parameters
        )

    def build_processor(self) -> SupervisedProcessor:
        """
        Build the processor of the method.

        Returns
        -------
        SupervisedProcessor
            The processor.
        """
        return self.build_parameters().build_processor()
