# supervised

## Overview

Anomaly detection as binary classification, for when anomalous samples are available. Scores are the estimated probability of the anomalous class. Other classifiers can be used by passing any object matching `ClassifierLike` to `SupervisedProcessor`.

## Components

| Component | Description |
|-----------|-------------|
| [method.py](./method.py) | `SupervisedMethod` enum of the available methods. |
| [method_config.py](./method_config.py) | `SupervisedMethodConfig`, a method and its parameters as written in a config section. |
| [classifier.py](./classifier.py) | `ClassifierLike`, the structural type of wrapped classifiers. |
| [parameter.py](./parameter.py) | `SupervisedParameters`, the abstract base class holding the threshold and class balancing, registering each method's parameter type. |
| [processor.py](./processor.py) | `SupervisedProcessor`, which implements scaling, `fit`, and scoring. |
| [methods/](./methods/README.md) | Parameter classes, one per classifier. |
