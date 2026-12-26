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
| [sample_scoring.py](./sample_scoring.py) | `SampleScoringProcessor`, shared by isolation forest, one-class SVM, and Gaussian mixture. Such estimators score the samples they were fitted on as more normal, so training samples are scored out of fold. |
| [sample_scorer.py](./sample_scorer.py) | `SampleScorerLike`, the structural type of estimators with `fit` and `score_samples` that `SampleScoringProcessor` wraps. |
| [methods/](./methods/README.md) | Parameter classes and method-specific processors, grouped by family. |
