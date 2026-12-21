import numpy as np
from layers import BatchNorm1d, Dropout
from gradient_check import numeric_grad, rel_error

rng = np.random.default_rng(2966)
X = rng.normal(size=(6, 4)) * 3 + 2
G = rng.normal(size=(6, 4))

bn = BatchNorm1d(4)
bn.gamma.value = rng.normal(size=4)
bn.beta.value = rng.normal(size=4)


def bn_loss():
    return np.sum(bn.forward(X) * G)


bn.forward(X)
dX = bn.backward(G)
print("BatchNorm X:", rel_error(dX, numeric_grad(bn_loss, X)))
print("BatchNorm gamma:", rel_error(bn.gamma.grad, numeric_grad(bn_loss, bn.gamma.value)))
print("BatchNorm beta:", rel_error(bn.beta.grad, numeric_grad(bn_loss, bn.beta.value)))

drop = Dropout(0.5, rng)
drop.forward(X)
drop.fixed = True
dX = drop.backward(G)
print("Dropout:", rel_error(dX, numeric_grad(lambda: np.sum(drop.forward(X) * G), X)))
print("kept share:", (drop.mask > 0).mean())

drop.train = False
print("eval mode changes nothing:", np.allclose(drop.forward(X), X))