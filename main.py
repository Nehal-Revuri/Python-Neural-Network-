import numpy as np
from src.dataset import load_mnist, preprocess_image
from src.layer import initialize_layer, forward_hidden
from src.network import softmax, cross_entropy_loss
from src.training import calculate_output_error, calculate_output_weight_gradients, calculate_hidden_activation_error, calculate_hidden_error, calculate_hidden_weight_gradients, update_parameters

def main():

    x_train, y_train, x_test, y_test = load_mnist()

    hidden_weights, hidden_biases = initialize_layer(784, 16)
    output_weights, output_biases = initialize_layer(16, 10)

    #hyperparameters
    learning_rate = 0.01
    epochs = 10
    training_size = 10000

    #epoch loop
    for epoch in range(epochs):

        correct_predictions = 0
        total_loss = 0.0

        for i in range(training_size):
            inputs = preprocess_image(x_train[i])
            target = y_train[i]

            hidden_pre_activations, a_hidden = forward_hidden(inputs, hidden_weights, hidden_biases) #tuple unpacking, preactivation + activation
            
            z_output = output_weights @ a_hidden + output_biases
        
            probabilities = softmax(z_output)

            loss = cross_entropy_loss(probabilities, target)
        
            output_error = calculate_output_error(probabilities, target) #output_bias_gradients same as output_error
            output_bias_gradients = output_error.copy()
            output_weight_gradients = calculate_output_weight_gradients(output_error, a_hidden)
        
            hidden_activation_error = calculate_hidden_activation_error(output_weights, output_error)
            hidden_error = calculate_hidden_error(hidden_activation_error, hidden_pre_activations)
            hidden_bias_gradients = hidden_error.copy()
            hidden_weight_gradients = calculate_hidden_weight_gradients(hidden_error, inputs)

            update_parameters(output_weights, output_weight_gradients, learning_rate)
            update_parameters(output_biases, output_bias_gradients, learning_rate)
            update_parameters(hidden_weights, hidden_weight_gradients, learning_rate)
            update_parameters(hidden_biases, hidden_bias_gradients, learning_rate)

            total_loss += loss

            if np.argmax(probabilities) == target:
                correct_predictions += 1

        average_loss = total_loss/training_size
        accuracy = correct_predictions/training_size

        print(
            "Epoch:", epoch + 1,
            "Loss:", average_loss,
            "Accuracy:", accuracy)

    test_size = 1000
    test_correct = 0

    for i in range(test_size):
        inputs = preprocess_image(x_test[i])
        target = y_test[i]
        _, hidden_activations = forward_hidden(inputs, hidden_weights, hidden_biases)
        output_logits = (output_weights @ hidden_activations + output_biases)
        probabilities = softmax(output_logits)
        prediction = np.argmax(probabilities)
        if prediction == target:
            test_correct += 1

    test_accuracy = test_correct/test_size
    print("Test accuracy:", test_accuracy)

        
if __name__ == "__main__":
    main()

