import numpy as np

def load_mnist():
    with np.load("data/raw/mnist.npz") as data:
        x_train = data["x_train"]
        y_train = data["y_train"]
        x_test = data["x_test"]
        y_test = data["y_test"]

    return x_train, y_train, x_test, y_test

def preprocess_image(image):
    flattened_image = image.flatten() #flattening
    normalized_image = flattened_image/255.0 #normalization
    return normalized_image

#TESTS:
#test_image = np.array([[0, 255], [128, 64], [2, 6]])

#processed = preprocess_image(test_image)
#print(processed) #returns normalized, flattened array
#print(processed.shape) #returns dimensions