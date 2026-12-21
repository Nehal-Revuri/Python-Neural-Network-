import numpy as np

def load_mnist():
    with np.load("data/raw/mnist.npz") as data:
        x_train = data["x_train"]
        y_train = data["y_train"]
        x_test = data["x_test"]
        y_test = data["y_test"]

    return x_train, y_train, x_test, y_test