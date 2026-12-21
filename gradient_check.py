import numpy as np
from layers import FullyConnected


def numeric_grad(f, x, eps=1e-6):
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        plus = f()
        x[i] = old - eps
        minus = f()
        x[i] = old
        grad[i] = (plus - minus) / (2 * eps)
    return grad


def rel_error(a, b):
    return np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b)))


def check_layer(layer, X):
    rng = np.random.default_rng(0)
    G = rng.normal(size=layer.forward(X).shape)

    def loss():
        return np.sum(layer.forward(X) * G)

    layer.forward(X)
    dX = layer.backward(G)
    print("X:", rel_error(dX, numeric_grad(loss, X)))
    print("W:", rel_error(layer.W.grad, numeric_grad(loss, layer.W.value)))
    print("b:", rel_error(layer.b.grad, numeric_grad(loss, layer.b.value)))


if __name__ == "__main__":
    rng = np.random.default_rng(2966)
    layer = FullyConnected(4, 3, rng)
    X = rng.normal(size=(5, 4))
    check_layer(layer, X)