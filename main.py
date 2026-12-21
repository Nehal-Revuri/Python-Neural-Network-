from src.image import set_pixel, display_image, flatten_image
from src.neuron import initialize_weights, forward, relu_derivative
from src.training import train_neuron, calculate_loss
import matplotlib.pyplot as plt
from src.dataset import load_mnist

x_train, y_train, x_test, y_test = load_mnist()

print("Correct label:", y_train[0])

plt.imshow(x_train[0], cmap="gray")
plt.show()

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

    #training with epochs
    bias = 0.0
    target = 1
    learning_rate = 0.05
    epochs = 300
    weights, bias = train_neuron(inputs, weights, bias, target, learning_rate, epochs)

    #results
    z, prediction = forward(inputs, weights, bias)
    loss = calculate_loss(prediction, target)

    print("\nFinal prediction:", prediction)
    print("Final loss:", loss)
    print("Final bias:", bias)
    print("Final weights:", weights)    

if __name__ == "__main__":
    main()

