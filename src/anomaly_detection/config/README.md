# config

## Overview

YAML presets holding every parameter at its default, one folder per group in [algorithms/](../algorithms/README.md), split into the same method families as its `methods/` folder and named after the method. Each preset names the method and its parameters and builds `SupervisedMethodConfig`, `UnsupervisedMethodConfig`, or `ZeroShotMethodConfig`. The two principal component presets select its components by explained variance or by count. Percentile averaging has no default members, so its preset names an example set of methods, each at its defaults. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [supervised/](./supervised) | One per `SupervisedMethod` |
| [unsupervised/](./unsupervised) | One per `UnsupervisedMethod`, in `linear/`, `proximity/`, `probabilistic/`, and `ensembles/`, with two for principal components |
| [zero_shot/](./zero_shot) | One per `ZeroShotMethod` |

## Examples

```yaml
detector:
  method: PercentileAveraging
  parameters:
    contamination: 0.05
    members:
      isolation_forest: {method: IsolationForest}
      mahalanobis: {method: Mahalanobis, parameters: {scaling: robust}}
```

```python
config = DictConfigHandler(cfg).build_dataclass(UnsupervisedMethodConfig, "detector")
processor = config.build_processor()
processor.fit(X_train)
```
