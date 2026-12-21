import time
import numpy as np
import matplotlib.pyplot as plt
from config import S
from split import get_tracks, split_by_track
from layers import FullyConnected, ReLU, Dropout, softmax_with_cross_entropy
from conv_layers import Conv2d, MaxPool2d, Flatten
from optimizers import Adam, step_decay, l2_regularization
from experiment_log import log_run

params = {"lr": 0.001, "epochs": 15, "batch": 64, "max_shift": 3,
          "p_drop": 0.5, "reg": 1e-4, "norm": "per-image", "conv": "16-32-64"}

x_all = np.load("data/train_x.npy").transpose(0, 3, 1, 2).astype(np.float32) / 255.0
y_all = np.load("data/train_y.npy")
x_test = np.load("data/test_x.npy").transpose(0, 3, 1, 2).astype(np.float32) / 255.0
y_test = np.load("data/test_y.npy")

train_mask, val_mask = split_by_track(get_tracks())
x_tr, y_tr = x_all[train_mask], y_all[train_mask]
x_val, y_val = x_all[val_mask], y_all[val_mask]


def normalize(X):
    mean = X.mean(axis=(1, 2, 3), keepdims=True)
    std = X.std(axis=(1, 2, 3), keepdims=True) + 1e-6
    return (X - mean) / std


x_tr = normalize(x_tr)
x_val = normalize(x_val)
x_test = normalize(x_test)

rng = np.random.default_rng(S)
layers = [
    Conv2d(3, 16, 3, rng, padding=1), ReLU(), MaxPool2d(),
    Conv2d(16, 32, 3, rng, padding=1), ReLU(), MaxPool2d(),
    Conv2d(32, 64, 3, rng, padding=1), ReLU(), MaxPool2d(),
    Flatten(), Dropout(params["p_drop"], rng),
    FullyConnected(64 * 4 * 4, 128, rng), ReLU(),
    FullyConnected(128, 43, rng),
]
model_params = [p for l in layers if hasattr(l, "W") for p in (l.W, l.b)]
for p in model_params:
    p.value = p.value.astype(np.float32)
    p.grad = np.zeros_like(p.value)
opt = Adam(model_params, lr=params["lr"])


def forward(X):
    for layer in layers:
        X = layer.forward(X)
    return X


def set_train(flag):
    for layer in layers:
        if hasattr(layer, "train"):
            layer.train = flag


def predict(X, batch=500):
    set_train(False)
    result = np.concatenate([forward(X[i:i + batch]).argmax(axis=1)
                             for i in range(0, len(X), batch)])
    set_train(True)
    return result


def augment(X):
    N = len(X)
    s = params["max_shift"]
    Xp = np.pad(X, ((0, 0), (0, 0), (s, s), (s, s)), mode="edge")
    oy = rng.integers(0, 2 * s + 1, size=N)
    ox = rng.integers(0, 2 * s + 1, size=N)
    rows = oy[:, None, None] + np.arange(32)[None, :, None]
    cols = ox[:, None, None] + np.arange(32)[None, None, :]
    X = Xp[np.arange(N)[:, None, None], :, rows, cols].transpose(0, 3, 1, 2)
    brightness = rng.uniform(-0.3, 0.3, size=(len(X), 1, 1, 1)).astype(np.float32)
    contrast = rng.uniform(0.8, 1.2, size=(len(X), 1, 1, 1)).astype(np.float32)
    return X * contrast + brightness


history = {"train_loss": [], "val_acc": []}
start = time.time()
for epoch in range(params["epochs"]):
    epoch_start = time.time()
    opt.lr = step_decay(params["lr"], epoch, drop=0.5, every=6)
    order = rng.permutation(len(x_tr))
    losses = []
    for i in range(0, len(x_tr), params["batch"]):
        idx = order[i:i + params["batch"]]
        opt.zero_grad()
        loss, d = softmax_with_cross_entropy(forward(augment(x_tr[idx])), y_tr[idx])
        loss += l2_regularization(model_params, params["reg"])
        for layer in reversed(layers):
            d = layer.backward(d)
        opt.step()
        losses.append(loss)
    val_acc = (predict(x_val) == y_val).mean()
    history["train_loss"].append(np.mean(losses))
    history["val_acc"].append(val_acc)
    print(f"epoch {epoch + 1}: loss {np.mean(losses):.4f}, val {val_acc:.4f}, "
          f"time {time.time() - epoch_start:.0f} s")

seconds = time.time() - start
log_run("B2 CNN", params, val_acc, seconds)
test_acc = (predict(x_test) == y_test).mean()
print(f"test accuracy: {test_acc:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
epochs = range(1, params["epochs"] + 1)
ax1.plot(epochs, history["train_loss"], label="train loss")
ax1.set_title("B2 CNN: loss")
ax1.set_xlabel("epoch")
ax1.set_ylabel("cross-entropy loss")
ax1.legend()
ax2.plot(epochs, history["val_acc"], label="validation")
ax2.set_title("B2 CNN: validation accuracy")
ax2.set_xlabel("epoch")
ax2.set_ylabel("accuracy")
ax2.legend()
plt.tight_layout()
plt.savefig("b2_curves.png")