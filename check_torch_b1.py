import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import S, H
from model import Model
from layers import softmax_with_cross_entropy

rng = np.random.default_rng(S)
N = 16
X = rng.normal(size=(N, 3072))
y = rng.integers(0, 43, size=N)

model = Model(3072, H, 43, rng, p_drop=0.3)
for p in model.params():
    p.value = p.value.astype(np.float64)
    p.grad = np.zeros_like(p.value)

scores = model.forward(X)
mask = model.layers[3].mask
loss, dscores = softmax_with_cross_entropy(scores, y)
model.backward(dscores)


class FixedDropout(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.mask = torch.tensor(mask)

    def forward(self, x):
        return x * self.mask


net = nn.Sequential(
    nn.Linear(3072, H), nn.BatchNorm1d(H, eps=1e-5), nn.ReLU(), FixedDropout(mask),
    nn.Linear(H, H), nn.BatchNorm1d(H, eps=1e-5), nn.ReLU(),
    nn.Linear(H, 43),
).double()
net.train()

fc1, bn1, fc2, bn2, fc3 = model.layers[0], model.layers[1], model.layers[4], model.layers[5], model.layers[7]
pairs = [(net[0], fc1), (net[4], fc2), (net[7], fc3)]
with torch.no_grad():
    for t_layer, my_layer in pairs:
        t_layer.weight.copy_(torch.tensor(my_layer.W.value.T))
        t_layer.bias.copy_(torch.tensor(my_layer.b.value))
    for t_bn, my_bn in [(net[1], bn1), (net[5], bn2)]:
        t_bn.weight.copy_(torch.tensor(my_bn.gamma.value))
        t_bn.bias.copy_(torch.tensor(my_bn.beta.value))

scores_t = net(torch.tensor(X))
loss_t = F.cross_entropy(scores_t, torch.tensor(y))
loss_t.backward()

print(f"scores: {np.abs(scores - scores_t.detach().numpy()).max():.1e}")
print(f"loss:   {abs(loss - loss_t.item()):.1e}")
for name, (t_layer, my_layer) in zip(["FC1", "FC2", "FC3"], pairs):
    dW = np.abs(my_layer.W.grad - t_layer.weight.grad.numpy().T).max()
    db = np.abs(my_layer.b.grad - t_layer.bias.grad.numpy()).max()
    print(f"{name}: dW {dW:.1e}, db {db:.1e}")
for name, (t_bn, my_bn) in zip(["BN1", "BN2"], [(net[1], bn1), (net[5], bn2)]):
    dg = np.abs(my_bn.gamma.grad - t_bn.weight.grad.numpy()).max()
    dbeta = np.abs(my_bn.beta.grad - t_bn.bias.grad.numpy()).max()
    print(f"{name}: dgamma {dg:.1e}, dbeta {dbeta:.1e}")