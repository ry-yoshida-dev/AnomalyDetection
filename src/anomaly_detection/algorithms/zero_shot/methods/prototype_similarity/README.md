# prototype_similarity

## Overview

Compares samples with given embeddings of normal and anomalous, such as text embeddings from the same joint model as the samples. The embeddings are data, so the processor receives them through `set_prototypes` rather than from the parameters. Prototypes of one kind that nearly cancel out, or normal and anomalous prototypes that point the same way, are rejected because they leave no direction to compare with.

## Components

| Component | Description |
|-----------|-------------|
| [parameter.py](./parameter.py) | `PrototypeSimilarityParameters`, which validates the temperature and threshold and builds the processor. |
| [processor.py](./processor.py) | `PrototypeSimilarityProcessor`, which merges each kind of prototype into one unit vector and turns cosine similarities into an anomaly probability. |
| [unit_normalizer.py](./unit_normalizer.py) | `UnitNormalizer`, which scales vectors to unit length for cosine similarity. |
