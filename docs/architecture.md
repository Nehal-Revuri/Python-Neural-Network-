# Architecture

## Initial design (planned)

| Component | Shape |
| --- | --- |
| Grayscale image | 28 x 28 |
| Flattened image | 784 inputs |
| Fully connected hidden layer | 16 neurons |
| Output layer | 10 neurons |

Begin with 5 x 5 images and pure Python lists. Once the implementation is correct, introduce array-based computation using NumPy and compare performance.

## Module boundaries

- `image.py`: input representation and preprocessing.
- `neuron.py`: individual neuron calculations.
- `layer.py`: grouped neuron calculations.
- `network.py`: layer composition and predictions.
- `training.py`: learning and evaluation.

Record activation choices, loss function, learning rate, initialization, dataset partitions and training settings as they are selected.
