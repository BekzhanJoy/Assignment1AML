import numpy as np


class Param:
    def __init__(self, value):
        self.value = value
        self.grad = np.zeros_like(value)


class FullyConnected:
    def __init__(self, n_input, n_output, rng):
        scale = np.sqrt(2 / n_input)
        self.W = Param(scale * rng.normal(size=(n_input, n_output)))
        self.b = Param(np.zeros(n_output))

    def forward(self, X):
        self.X = X
        return X @ self.W.value + self.b.value

    def backward(self, dout):
        self.W.grad += self.X.T @ dout
        self.b.grad += dout.sum(axis=0)
        return dout @ self.W.value.T
    

class ReLU:
    def forward(self, X):
        self.mask = X > 0
        return X * self.mask

    def backward(self, dout):
        return dout * self.mask


def softmax_with_cross_entropy(logits, y):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = len(y)
    loss = -np.mean(np.log(probs[np.arange(N), y]))
    grad = probs.copy()
    grad[np.arange(N), y] -= 1
    return loss, grad / N