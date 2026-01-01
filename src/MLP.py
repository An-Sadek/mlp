import numpy as np
from sklearn.datasets import load_iris
np.random.seed(42)

from activation import relu, sigmoid


class FCLayer():

    def __init__(self, input_dim, output_dim):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.weights = self.create_weights_matrix()
        self.bias = self.create_bias_weights()

    def __call__(self, X: np.ndarray):
        assert X.shape[1] == self.input_dim
        return X @ self.weights + self.bias

    def create_weights_matrix(self):
        return np.random.normal(
            size=(
                self.input_dim,
                self.output_dim
            )
        )
    
    def create_bias_weights(self):
        return np.random.normal(size=self.output_dim)
    

class MLP():

    def __init__(self, conf_file):
        layers = []

        with open(conf_file) as f:
            for line in f:
                line = line.strip()
                try:
                    in_dim, out_dim = map(int, line.split())
                    layers.append(FCLayer(in_dim, out_dim))
                except ValueError as e:
                    layers.append(eval(f"{line}"))

        self.layers = layers

    def __call__(self, X):
        for layer in self.layers:
            X = layer(X)

        return X

    def backprop(self):
        pass


if __name__ == "__main__":
    dataset = load_iris()
    X = dataset["data"]
    y = dataset["target"]

    # FCLayer
    layer = FCLayer(4, 64)
    X_out = layer(X)
    print(X_out.shape)

    # MLP
    mlp = MLP("conf/model.conf")
    X_out = mlp(X)
    print(X_out)
    