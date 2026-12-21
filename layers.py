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

class Dropout:
    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.train = True
        self.fixed = False

    def forward(self, X):
        if not self.train:
            return X
        if not self.fixed:
            self.mask = (self.rng.random(X.shape) >= self.p) / (1 - self.p)
        return X * self.mask

    def backward(self, dout):
        if not self.train:
            return dout
        return dout * self.mask


class BatchNorm1d:
    def __init__(self, n, momentum=0.9, eps=1e-5):
        self.gamma = Param(np.ones(n))
        self.beta = Param(np.zeros(n))
        self.running_mean = np.zeros(n)
        self.running_var = np.ones(n)
        self.momentum = momentum
        self.eps = eps
        self.train = True

    def forward(self, X):
        if self.train:
            mean = X.mean(axis=0)
            var = X.var(axis=0)
            m = self.momentum
            self.running_mean = m * self.running_mean + (1 - m) * mean
            self.running_var = m * self.running_var + (1 - m) * var
        else:
            mean = self.running_mean
            var = self.running_var
        self.inv_std = 1 / np.sqrt(var + self.eps)
        self.x_hat = (X - mean) * self.inv_std
        return self.gamma.value * self.x_hat + self.beta.value

    def backward(self, dout):
        N = dout.shape[0]
        self.gamma.grad += np.sum(dout * self.x_hat, axis=0)
        self.beta.grad += np.sum(dout, axis=0)
        dx_hat = dout * self.gamma.value
        return self.inv_std / N * (
            N * dx_hat
            - dx_hat.sum(axis=0)
            - self.x_hat * np.sum(dx_hat * self.x_hat, axis=0)
        )