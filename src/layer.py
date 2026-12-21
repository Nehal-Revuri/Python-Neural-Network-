import numpy as np

def initialize_layer(num_inputs, num_neurons):
    weights = np.random.randn(num_neurons, num_inputs) * 0.01
    biases = np.zeros(num_neurons) #creates one zero bias for every neuron
    return weights, biases

def relu(values):
    return np.maximum(0, values)

def forward_hidden(inputs, weights, biases):
    z = weights @ inputs + biases
    activations = relu(z)
    return z, activations
