"""PercentileAveragingParameters: parameters for averaging the score percentiles of several methods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from data_scaler import FeatureScaling

from ....method import UnsupervisedMethod
from ....method_config import UnsupervisedMethodConfig
from ....parameter import UnsupervisedParameters
from .processor import PercentileAveragingProcessor


@dataclass(frozen=True)
class PercentileAveragingParameters(
    UnsupervisedParameters, method=UnsupervisedMethod.PERCENTILE_AVERAGING
):
    """
    Parameters for averaging the score percentiles of several methods.

    Combining methods that see different kinds of deviation, such as isolation
    forest, k-nearest neighbors, and Mahalanobis distance, spares choosing one
    of them. Fitting costs the sum of the members' fits.

    Attributes
    ----------
    members : dict[str, UnsupervisedMethodConfig]
        The methods to combine by name, at least one. Their own contamination
        is ignored; the averaged score's contamination sets the threshold.

    Raises
    ------
    ValueError
        If members is empty or a name is empty.
    """

    members: dict[str, UnsupervisedMethodConfig]

    def __post_init__(self) -> None:
        """Validate the parameters."""
        super().__post_init__()
        if not self.members:
            raise ValueError("members must not be empty")
        for name in self.members:
            if not name:
                raise ValueError("member names must not be empty")

    @override
    def build_processor(self) -> PercentileAveragingProcessor:
        """
        Build an unfitted percentile averaging processor.

        Returns
        -------
        PercentileAveragingProcessor
            The processor.
        """
        # Each member scales the features its own way.
        return PercentileAveragingProcessor(
            contamination=self.contamination,
            scaling=FeatureScaling.NONE,
            members={
                name: member.build_processor() for name, member in self.members.items()
            },
        )
