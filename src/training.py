import numpy as np

def calculate_output_error(probabilities, target):
    output_error = probabilities.copy()
    output_error[target] -= 1
    return output_error

def calculate_output_weight_gradients(output_error, hidden_activations):
    output_weight_gradients = np.outer(output_error, hidden_activations)
    return output_weight_gradients

def calculate_hidden_activation_error(output_weights, output_error):
    hidden_activation_error = output_weights.T @ output_error
    return hidden_activation_error

def calculate_hidden_error(hidden_activation_error, hidden_pre_activations):
    relu_gradients = hidden_pre_activations > 0
    hidden_error = hidden_activation_error * relu_gradients
    return hidden_error

def calculate_hidden_weight_gradients(hidden_error, inputs):
    hidden_weight_gradients = np.outer(hidden_error, inputs)
    return hidden_weight_gradients

def update_parameters(parameters, gradients, learning_rate):
    parameters -= learning_rate * gradients

