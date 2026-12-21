import numpy as np
from model import Model
from layers import softmax_with_cross_entropy
from gradient_check import numeric_grad, rel_error

rng = np.random.default_rng(2966)
model = Model(n_input=6, H=5, n_classes=4, rng=rng, p_drop=0.3)
X = rng.normal(size=(8, 6))
y = rng.integers(0, 4, size=8)


def loss():
    return softmax_with_cross_entropy(model.forward(X), y)[0]


model.forward(X)
model.layers[3].fixed = True

for p in model.params():
    p.grad[...] = 0
_, dscores = softmax_with_cross_entropy(model.forward(X), y)
model.backward(dscores)

names = ["FC1 W", "FC1 b", "BN1 gamma", "BN1 beta", "FC2 W", "FC2 b",
         "BN2 gamma", "BN2 beta", "FC3 W", "FC3 b"]
for name, p in zip(names, model.params()):
    num = numeric_grad(loss, p.value)
    print(f"{name:10s} error: {rel_error(p.grad, num):.2e}   max |grad|: {np.abs(p.grad).max():.2e}")