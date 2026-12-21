from src.neuron import forward, relu_derivative

def calculate_loss(prediction, target):
    a = (prediction - target) ** 2 
    return a * 0.5

def calculate_gradients(inputs, prediction, target, z):
    gradients = []
    error = prediction - target

    for i in range(len(inputs)):
        gradients.append(error * inputs[i] * relu_derivative(z))

    return gradients

def update_weights(weights, gradients, learning_rate):
    for i in range(len(weights)):
        weights[i] = weights[i] - gradients[i] * learning_rate

def update_bias(bias, prediction, target, z, learning_rate): 
    bias_gradient = (prediction - target) * relu_derivative(z)
    bias = bias - learning_rate * bias_gradient
    return bias

def train_neuron(inputs, weights, bias, target, learning_rate, epochs):
    for i in range(epochs):

        #forward propagation
        z, prediction = forward(inputs, weights, bias)

        #calculate loss
        loss = calculate_loss(prediction, target)

        #calculate gradients
        gradients = calculate_gradients(inputs, prediction, target, z)

        #gradient descent
        update_weights(weights, gradients, learning_rate)
        bias = update_bias(bias, prediction, target, z, learning_rate)

        print("Epoch:", i + 1, "\nLoss:", loss)   

    return weights, bias
