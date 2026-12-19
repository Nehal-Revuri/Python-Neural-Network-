# Mathematics

## Image preprocessing

Each pixel is an integer from 0 (black) to 255 (white). Flatten rows in order and divide each pixel value by 255 to obtain inputs between 0 and 1.

## Artificial neuron

A neuron computes a weighted sum plus a bias:

```text
z = w1*x1 + w2*x2 + ... + wn*xn + b
a = activation(z)
```

## Learning topics

Document derivations and small numerical examples as each stage is implemented:

- Activation functions
- Forward propagation and output probabilities
- Classification loss
- Chain rule and backpropagation
- Gradient descent and learning rate
- Accuracy and numerical stability

Record implementation decisions and verify formulas with hand-calculated test cases.
