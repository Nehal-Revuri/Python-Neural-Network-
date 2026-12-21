import numpy as np
from src.dataset import load_mnist, preprocess_image
from src.layer import initialize_layer, forward_hidden
from src.network import softmax, cross_entropy_loss

def main():
    x_train, y_train, x_test, y_test = load_mnist()
    inputs = preprocess_image(x_train[0])
    hidden_weights, hidden_biases = initialize_layer(784, 16)

    z_hidden, a_hidden = forward_hidden(inputs, hidden_weights, hidden_biases) #tuple unpacking, preactivation + activation

    output_weights, output_biases = initialize_layer(16, 10)
    z_output = output_weights @ a_hidden + output_biases

    probabilities = softmax(z_output)
    target = y_train[0]
    loss = cross_entropy_loss(probabilities, target)

    print("Probabilities:", probabilities)
    print("Predicted digits:", np.argmax(probabilities))
    print("Correct digit:", target)
    print("Loss:", loss)


if __name__ == "__main__":
    main()

