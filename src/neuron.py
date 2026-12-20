import random

def initialize_weights(weights, numInputs):
    for i in range(numInputs):
        weights.append(random.uniform(-1, 1))

def weighted_sum(inputs, weights, bias):
    total = 0.0
    for i in range(len(weights)):
        total += weights[i] * inputs[i]
    total += bias
    return total

def relu(z):
    if z < 0:
        return 0
    else:
        return z

def forward(inputs, weights, bias):
    z = weighted_sum(inputs, weights, bias)
    prediction = relu(z)

    return z, prediction

def relu_derivative(z):
    if z <= 0:
        return 0
    else:
        return 1
