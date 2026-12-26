# zero_shot

## Overview

Methods that need no training samples of the target, and therefore have no `fit`.

## Components

| Component | Description |
|-----------|-------------|
| [method.py](./method.py) | `ZeroShotMethod` enum of the available methods. |
| [parameter.py](./parameter.py) | `ZeroShotParameters`, the abstract base class registering each method's parameter type. |
| [method_config.py](./method_config.py) | `ZeroShotMethodConfig`, a method and its parameters as written in a config section. |
| [methods/](./methods/README.md) | Parameter classes and processors, one folder per method. |
