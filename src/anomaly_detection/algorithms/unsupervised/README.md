# unsupervised

## Overview

Methods that learn normality from unlabeled, mostly normal samples and set their threshold from `contamination`.

## Components

| Component | Description |
|-----------|-------------|
| [parameter.py](./parameter.py) | `UnsupervisedParameters`, the abstract base class holding `contamination`. |
| [processor.py](./processor.py) | `UnsupervisedProcessor`, the abstract base class implementing scaling, `fit`, and the threshold. |
| [training_folds.py](./training_folds.py) | `TrainingFolds`, which splits training samples into folds for out-of-fold scoring. |
| [processors/](./processors/README.md) | Processors shared by several methods. |
| [methods/](./methods/README.md) | Parameter classes and method-specific processors, grouped by family. |
