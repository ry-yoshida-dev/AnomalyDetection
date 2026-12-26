from __future__ import annotations

import unittest
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import override

import numpy as np
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from anomaly_detection import (
    AnomalyProcessor,
    PrototypeSimilarityProcessor,
    SupervisedMethod,
    SupervisedMethodConfig,
    SupervisedParameters,
    UnsupervisedMethod,
    UnsupervisedMethodConfig,
    UnsupervisedParameters,
    ZeroShotMethod,
    ZeroShotMethodConfig,
    ZeroShotParameters,
)

from .data import SyntheticFeatures

CONFIG: Traversable = files("anomaly_detection") / "config"
EXAMPLE_MEMBERS: dict[str, object | None] = {
    "members": {
        "isolation_forest": {"method": "IsolationForest"},
        "k_nearest_neighbors": {"method": "KNearestNeighbors"},
        "mahalanobis": {"method": "Mahalanobis"},
    }
}


def presets(group: str) -> dict[str, Traversable]:
    found: dict[str, Traversable] = {}
    pending: list[Traversable] = [CONFIG / group]
    while pending:
        for entry in pending.pop().iterdir():
            if entry.is_dir():
                pending.append(entry)
            elif entry.name.endswith(".yaml"):
                found[entry.name.removesuffix(".yaml")] = entry
    return found


def handler(preset: Traversable) -> DictConfigHandler:
    cfg = OmegaConf.create({"detector": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


class TestSupervisedPresets(unittest.TestCase):
    def test_presets_hold_the_defaults_of_every_method(self) -> None:
        expected: dict[str, SupervisedMethodConfig] = {
            method.name.lower(): SupervisedMethodConfig(method)
            for method in SupervisedMethod
        }
        found: dict[str, Traversable] = presets("supervised")
        self.assertEqual(sorted(found), sorted(expected))
        for name, config in expected.items():
            with self.subTest(preset=name):
                built: SupervisedMethodConfig = handler(found[name]).build_dataclass(
                    SupervisedMethodConfig, "detector"
                )
                self.assertIs(built.method, config.method)
                self.assertEqual(built, config)

    def test_presets_build_working_processors(self) -> None:
        X = np.concatenate([SyntheticFeatures.normal(), SyntheticFeatures.anomalous()])
        y = np.arange(len(X)) >= len(X) - 10
        for name, preset in presets("supervised").items():
            with self.subTest(preset=name):
                processor = (
                    handler(preset)
                    .build_dataclass(SupervisedMethodConfig, "detector")
                    .build_processor()
                )
                processor.fit(X, y)
                self.assertTrue(processor.predict(SyntheticFeatures.anomalous()).all())


class TestUnsupervisedPresets(unittest.TestCase):
    def test_presets_hold_the_defaults_of_every_method(self) -> None:
        expected: dict[str, UnsupervisedMethodConfig] = {
            method.name.lower(): UnsupervisedMethodConfig(method)
            for method in UnsupervisedMethod
            if method
            not in (
                UnsupervisedMethod.PRINCIPAL_COMPONENT,
                UnsupervisedMethod.PERCENTILE_AVERAGING,
            )
        }
        expected["principal_component_explained_variance"] = UnsupervisedMethodConfig(
            UnsupervisedMethod.PRINCIPAL_COMPONENT
        )
        expected["principal_component_n_components"] = UnsupervisedMethodConfig(
            UnsupervisedMethod.PRINCIPAL_COMPONENT, {"n_components": 1}
        )
        expected["percentile_averaging"] = UnsupervisedMethodConfig(
            UnsupervisedMethod.PERCENTILE_AVERAGING, EXAMPLE_MEMBERS
        )
        found: dict[str, Traversable] = presets("unsupervised")
        self.assertEqual(sorted(found), sorted(expected))
        for name, config in expected.items():
            with self.subTest(preset=name):
                built: UnsupervisedMethodConfig = handler(found[name]).build_dataclass(
                    UnsupervisedMethodConfig, "detector"
                )
                self.assertIs(built.method, config.method)
                self.assertEqual(built, config)

    def test_presets_build_working_processors(self) -> None:
        for name, preset in presets("unsupervised").items():
            with self.subTest(preset=name):
                processor = (
                    handler(preset)
                    .build_dataclass(UnsupervisedMethodConfig, "detector")
                    .build_processor()
                )
                processor.fit(SyntheticFeatures.normal())
                decisions = processor.predict(SyntheticFeatures.anomalous())
                self.assertEqual(decisions.shape, (10,))


class TestZeroShotPresets(unittest.TestCase):
    def test_presets_hold_the_defaults_of_every_method(self) -> None:
        expected: dict[str, ZeroShotMethodConfig] = {
            method.name.lower(): ZeroShotMethodConfig(method)
            for method in ZeroShotMethod
        }
        found: dict[str, Traversable] = presets("zero_shot")
        self.assertEqual(sorted(found), sorted(expected))
        for name, config in expected.items():
            with self.subTest(preset=name):
                built: ZeroShotMethodConfig = handler(found[name]).build_dataclass(
                    ZeroShotMethodConfig, "detector"
                )
                self.assertIs(built.method, config.method)
                self.assertEqual(built, config)

    def test_presets_build_working_processors(self) -> None:
        X = np.concatenate(
            [SyntheticFeatures.normal(), SyntheticFeatures.anomalous(n_samples=3)]
        )
        for name, preset in presets("zero_shot").items():
            with self.subTest(preset=name):
                processor: AnomalyProcessor = (
                    handler(preset)
                    .build_dataclass(ZeroShotMethodConfig, "detector")
                    .build_processor()
                )
                if isinstance(processor, PrototypeSimilarityProcessor):
                    processor.set_prototypes(
                        np.ones((1, 4)), np.array([[-1.0, -1.0, -1.0, -1.0]])
                    )
                self.assertEqual(processor.predict(X).shape, (len(X),))


class TestMethodConfig(unittest.TestCase):
    def test_every_method_has_registered_parameters(self) -> None:
        for supervised in SupervisedMethod:
            self.assertIs(SupervisedParameters.type_of(supervised).method, supervised)
        for unsupervised in UnsupervisedMethod:
            self.assertIs(
                UnsupervisedParameters.type_of(unsupervised).method, unsupervised
            )
        for zero_shot in ZeroShotMethod:
            self.assertIs(ZeroShotParameters.type_of(zero_shot).method, zero_shot)

    def test_section_inside_an_application_config(self) -> None:
        cfg = OmegaConf.create(
            {
                "detector": {
                    "method": "KNearestNeighbors",
                    "parameters": {"n_neighbors": 3},
                }
            }
        )
        config: UnsupervisedMethodConfig = DictConfigHandler(cfg).build_dataclass(
            UnsupervisedMethodConfig, "detector"
        )
        self.assertEqual(
            config,
            UnsupervisedMethodConfig(
                UnsupervisedMethod.K_NEAREST_NEIGHBORS, {"n_neighbors": 3}
            ),
        )

    def test_invalid_parameters_are_rejected_on_construction(self) -> None:
        with self.assertRaises(ValueError):
            _ = UnsupervisedMethodConfig(
                UnsupervisedMethod.ISOLATION_FOREST, {"contamination": 2.0}
            )
        with self.assertRaises(TypeError):
            _ = SupervisedMethodConfig(
                SupervisedMethod.RANDOM_FOREST, {"n_estimators": 1.5}
            )

    def test_duplicate_registration_is_rejected(self) -> None:
        with self.assertRaises(TypeError):

            class _Duplicate(  # pyright: ignore[reportUnusedClass]
                ZeroShotParameters, method=ZeroShotMethod.MUTUAL_SCORING
            ):
                @override
                def build_processor(self) -> AnomalyProcessor:
                    raise NotImplementedError


if __name__ == "__main__":
    _ = unittest.main()
