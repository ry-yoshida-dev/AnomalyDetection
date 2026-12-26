# validators

## Overview

Runtime checks that type annotations cannot express, shared by every algorithm.

## Components

| Component | Description |
|-----------|-------------|
| [feature.py](./feature.py) | `FeatureValidator`, checks of feature matrices matching those of DataScaler. |
| [parameter.py](./parameter.py) | `ParameterValidator`, checks of parameter types, job counts, and seeds. |
