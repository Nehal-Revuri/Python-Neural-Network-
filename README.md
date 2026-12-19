# Python Neural Network from Scratch

A learning-focused Python project to build a handwritten digit classifier, starting with basic Python lists and progressing to a neural network trained on MNIST. The learning goal is to implement the core mathematics rather than rely on a machine learning framework.

## Planned architecture

```text
28 x 28 grayscale image
        |
784 normalized inputs
        |
16 hidden neurons (initial design)
        |
10 output neurons (digits 0–9)
```

The first milestone uses 5 x 5 images to practice pixel operations. The final design is planned, not yet implemented.

## Getting started

```bash
python3 main.py
python3 -m unittest discover -s tests -v
```

The initial stage uses only the Python standard library. Later dependencies will be recorded in `requirements.txt`.

## Development roadmap

- [ ] Create and display grayscale images using nested lists.
- [ ] Validate and modify individual pixels.
- [ ] Flatten and normalize images.
- [ ] Load MNIST training and test data.
- [ ] Implement neurons, weights, biases and activation functions.
- [ ] Build fully connected layers and forward propagation.
- [ ] Implement loss functions, backpropagation and gradient descent.
- [ ] Train the network and measure test accuracy.
- [ ] Save and reload trained model parameters.
- [ ] Improve numerical performance using NumPy.
- [ ] Explore a hyperdimensional computing (HDC) classifier as a comparison.

## Repository layout

- `main.py` — project entry point and early practice experiments.
- `src/` — image, neuron, layer, network and training modules.
- `data/` — dataset setup and provenance.
- `tests/` — unit tests.
- `docs/` — mathematical notes and architecture decisions.
- `results/` — recorded experimental results and figures.

## Research direction

Compare a conventional neural network with an HDC classifier on the same digit recognition task. Report accuracy, training time, inference latency and model memory at comparable settings. This is a planned experiment; no benchmark results are claimed.

## Status

Project scaffold. Core implementations and measurements will be added incrementally through development commits.
