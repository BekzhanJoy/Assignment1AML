import numpy as np
from layers import ReLU, softmax_with_cross_entropy
from gradient_check import numeric_grad, rel_error

rng = np.random.default_rng(2966)

relu = ReLU()
X = rng.normal(size=(5, 4))
G = rng.normal(size=(5, 4))
relu.forward(X)
dX = relu.backward(G)
print("ReLU:", rel_error(dX, numeric_grad(lambda: np.sum(relu.forward(X) * G), X)))

logits = rng.normal(size=(5, 43))
y = rng.integers(0, 43, size=5)
loss, grad = softmax_with_cross_entropy(logits, y)
num = numeric_grad(lambda: softmax_with_cross_entropy(logits, y)[0], logits)
print("loss:", loss, "softmax:", rel_error(grad, num))
print("big numbers:", softmax_with_cross_entropy(np.array([[1000.0, 0.0]]), np.array([0]))[0])