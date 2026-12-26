# anomaly_detection

## Overview

Normal or anomalous decisions on feature vectors: the shared base classes and types, and the algorithms grouped by what they need before they can decide, and YAML presets that build them. Every algorithm builds an `AnomalyProcessor` with `score` and `predict`.

## Components

| Component | Description |
|-----------|-------------|
| [parameter.py](./parameter.py) | `AnomalyParameters`, the abstract base class of parameters that build a processor. |
| [processor.py](./processor.py) | `AnomalyProcessor`, the abstract base class implementing `score` and `predict`. |
| [neighbors_metric.py](./neighbors_metric.py) | `NeighborsMetric` enum of distance metrics shared by neighbor-based methods, with the feature scalings each allows. |
| [random_state.py](./random_state.py) | The default seed of every method that draws random numbers. |
| [feature_validator.py](./feature_validator.py) | `FeatureValidator`, runtime checks of feature matrices matching those of DataScaler, used by the base processor and for prototypes. |
| [algorithms/](./algorithms/README.md) | Supervised, unsupervised, and zero-shot algorithms. |
| [config/](./config/README.md) | YAML presets of every method, one folder per algorithm group. |
