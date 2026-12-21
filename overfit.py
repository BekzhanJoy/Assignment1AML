import numpy as np
from config import S, H
from data_utils import load_data
from model import Model
from layers import softmax_with_cross_entropy
from optimizers import Adam

x_tr, y_tr, _, _, _, _ = load_data()
X, y = x_tr[:32], y_tr[:32]

rng = np.random.default_rng(S)
model = Model(3072, H, 43, rng, p_drop=0.0)
opt = Adam(model.params(), lr=0.01)

for epoch in range(20):
    opt.zero_grad()
    loss, dscores = softmax_with_cross_entropy(model.forward(X), y)
    model.backward(dscores)
    opt.step()
    acc = (model.predict(X) == y).mean()
    print(f"epoch {epoch + 1}: loss {loss:.4f}, accuracy {acc:.2f}")