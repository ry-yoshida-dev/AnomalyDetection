# processors

## Overview

Processors shared by several unsupervised methods.

## Components

| Component | Description |
|-----------|-------------|
| [sample_scoring.py](./sample_scoring.py) | `SampleScoringProcessor`, used by isolation forest, one-class SVM, and Gaussian mixture. Such estimators score the samples they were fitted on as more normal, so training samples are scored out of fold. |
| [protocols/](./protocols/README.md) | Structural types of the estimators the processors wrap. |
