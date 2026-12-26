# methods

## Overview

Parameter classes of the supervised methods. Each is frozen, validates its fields on construction, and builds an unfitted `SupervisedProcessor` via `build_processor()`.

## Components

| Component | Description |
|-----------|-------------|
| [logistic_regression/](./logistic_regression/README.md) | Logistic regression. |
| [random_forest/](./random_forest/README.md) | Random forest. |
| [hist_gradient_boosting/](./hist_gradient_boosting/README.md) | Histogram gradient boosting. |
