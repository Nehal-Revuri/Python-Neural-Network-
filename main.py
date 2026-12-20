import random

def main():
    #userinput
    userChoice = "continue"
    width = 5
    image = [[0] * 5 for _ in range(width)]
    while userChoice != "q":
        print("\nWhich pixel would you like to edit?\n")
        set_pixel(image, width)
        userChoice = input("\nContinue? ")
    display_image(image)
    print("")

    #preprocessing
    inputs = []
    flatten_image(image, width, inputs)

    #weights/artificial neuron
    weights = []
    numInputs = len(inputs)
    initialize_weights(weights, numInputs)

    #forward propagation: uses the stored weighted sum value (weight * input + bias), applies ReLU function
    #bias = 0.0
    #tuple unpacking
    #z, prediction = forward(inputs, weights, bias)
    #print("\nNeuron Activation:", prediction)

    #loss function
        #target = 1.0
        #loss = calculate_loss(prediction, target)
        #print("Loss:", loss)

    #calculate weight gradients
        #gradients = calculate_gradients(inputs, prediction, target, z)
        #print("\nGradients:", gradients)

    #gradient descent: neuron learns
        #hyperparameter learning_rate (higher = more aggressive adjustments)
            #learning_rate = 0.1
        #update_weights(weights, gradients, learning_rate)
        #bias = update_bias(bias, prediction, target, z, learning_rate)

    #second iteration of forward propagation
        #new_z, new_prediction = forward(inputs, weights, bias)
        #print("\nNew weighted sum:", new_z)
        #print("New prediction:", new_prediction)

    #second iteration of loss calculation
        #new_loss = calculate_loss(new_prediction, target)
        #print("New loss:", new_loss)

    #training with epochs
    bias = 0.0
    target = 1
    learning_rate = 0.05
    epochs = 100
    weights, bias = train_neuron(inputs, weights, bias, target, learning_rate, epochs)

def set_pixel(image, width):
    row = int(input("Row: "))
    column = int(input("\nColumn: "))
    if 0 <= row < len(image) and 0 <= column < width:
        image[row][column] = 1
    else:
        print("\nPlease enter a row value between 0 and", len(image) - 1, "and a column value between 0 and", width - 1)

def display_image(image):
    print("")
    for i in range(len(image)):
        print(image[i])

def flatten_image(image, width, inputs):
    for i in range(len(image)):
        for n in range(width):
            inputs.append(image[i][n])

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

def calculate_loss(prediction, target):
    a = (prediction - target) ** 2 
    return a * 0.5

def relu_derivative(z):
    if z <= 0:
        return 0
    if z > 0:
        return 1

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

if __name__ == "__main__":
    main()

