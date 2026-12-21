import numpy as np
from layers import FullyConnected, BatchNorm1d, ReLU, Dropout


class Model:
    def __init__(self, n_input, H, n_classes, rng, p_drop=0.3):
        self.layers = [
            FullyConnected(n_input, H, rng),
            BatchNorm1d(H),
            ReLU(),
            Dropout(p_drop, rng),
            FullyConnected(H, H, rng),
            BatchNorm1d(H),
            ReLU(),
            FullyConnected(H, n_classes, rng),
        ]

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def params(self):
        result = []
        for layer in self.layers:
            for name in ["W", "b", "gamma", "beta"]:
                if hasattr(layer, name):
                    result.append(getattr(layer, name))
        return result

    def set_train(self, flag):
        for layer in self.layers:
            if hasattr(layer, "train"):
                layer.train = flag

    def predict(self, X):
        self.set_train(False)
        scores = self.forward(X)
        self.set_train(True)
        return scores.argmax(axis=1)