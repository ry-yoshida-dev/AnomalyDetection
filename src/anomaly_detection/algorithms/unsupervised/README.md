# unsupervised

## Overview

Methods that learn normality from unlabeled, mostly normal samples and set their threshold from `contamination`.

## Components

| Component | Description |
|-----------|-------------|
| [method.py](./method.py) | `UnsupervisedMethod` enum of the available methods. |
| [method_config.py](./method_config.py) | `UnsupervisedMethodConfig`, a method and its parameters as written in a config section. |
| [parameter.py](./parameter.py) | `UnsupervisedParameters`, the abstract base class holding `contamination`, registering each method's parameter type. |
| [processor.py](./processor.py) | `UnsupervisedProcessor`, the abstract base class implementing scaling, `fit`, and the threshold. |
| [training_folds.py](./training_folds.py) | `TrainingFolds`, which splits training samples into folds for out-of-fold scoring. |
| [processors/](./processors/README.md) | Processors shared by several methods. |
| [methods/](./methods/README.md) | Parameter classes and method-specific processors, grouped by family. |
