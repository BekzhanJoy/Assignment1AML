import numpy as np
import torch
import torch.nn.functional as F
from conv_layers import Conv2d, MaxPool2d
from gradient_check import numeric_grad, rel_error

rng = np.random.default_rng(2966)

for stride, padding in [(1, 0), (1, 1), (2, 1)]:
    conv = Conv2d(3, 4, 3, rng, stride=stride, padding=padding)
    X = rng.normal(size=(2, 3, 7, 7))
    G = rng.normal(size=conv.forward(X).shape)

    def loss():
        return np.sum(conv.forward(X) * G)

    conv.forward(X)
    dX = conv.backward(G)
    print(f"Conv2d stride={stride} padding={padding}: "
          f"X {rel_error(dX, numeric_grad(loss, X)):.1e}, "
          f"W {rel_error(conv.W.grad, numeric_grad(loss, conv.W.value)):.1e}, "
          f"b {rel_error(conv.b.grad, numeric_grad(loss, conv.b.value)):.1e}")

pool = MaxPool2d()
X = rng.normal(size=(2, 3, 6, 6))
G = rng.normal(size=(2, 3, 3, 3))
pool.forward(X)
dX = pool.backward(G)
print(f"MaxPool2d: X {rel_error(dX, numeric_grad(lambda: np.sum(pool.forward(X) * G), X)):.1e}")

print("--- compare with torch ---")
for stride, padding in [(1, 0), (1, 1), (2, 1)]:
    conv = Conv2d(3, 8, 3, rng, stride=stride, padding=padding)
    X = rng.normal(size=(4, 3, 32, 32))
    out = conv.forward(X)
    G = rng.normal(size=out.shape)
    dX = conv.backward(G)

    Xt = torch.tensor(X, requires_grad=True)
    Wt = torch.tensor(conv.W.value, requires_grad=True)
    bt = torch.tensor(conv.b.value, requires_grad=True)
    out_t = F.conv2d(Xt, Wt, bt, stride=stride, padding=padding)
    out_t.backward(torch.tensor(G))

    print(f"stride={stride} padding={padding}: "
          f"output {np.abs(out - out_t.detach().numpy()).max():.1e}, "
          f"dX {np.abs(dX - Xt.grad.numpy()).max():.1e}, "
          f"dW {np.abs(conv.W.grad - Wt.grad.numpy()).max():.1e}, "
          f"db {np.abs(conv.b.grad - bt.grad.numpy()).max():.1e}")