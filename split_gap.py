import time
import numpy as np
from config import S, H
from split import get_tracks, split_by_track
from model import Model
from layers import softmax_with_cross_entropy
from optimizers import Adam
from experiment_log import log_run

x_all = np.load("data/train_x.npy").reshape(-1, 3072).astype(np.float32) / 255.0
y_all = np.load("data/train_y.npy")
x_test = np.load("data/test_x.npy").reshape(-1, 3072).astype(np.float32) / 255.0
y_test = np.load("data/test_y.npy")

track_train, track_val = split_by_track(get_tracks())

rng = np.random.default_rng(S)
random_val = np.zeros(len(y_all), dtype=bool)
random_val[rng.permutation(len(y_all))[:track_val.sum()]] = True
random_train = ~random_val


def run(name, train_mask, val_mask, epochs=8, batch=128, lr=0.001):
    mean = x_all[train_mask].mean(axis=0)
    std = x_all[train_mask].std(axis=0) + 1e-8
    x_tr = (x_all[train_mask] - mean) / std
    y_tr = y_all[train_mask]
    x_val = (x_all[val_mask] - mean) / std
    y_val = y_all[val_mask]

    rng = np.random.default_rng(S)
    model = Model(3072, H, 43, rng, p_drop=0.3)
    opt = Adam(model.params(), lr=lr)
    start = time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(x_tr))
        for i in range(0, len(x_tr), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            _, dscores = softmax_with_cross_entropy(model.forward(x_tr[idx]), y_tr[idx])
            model.backward(dscores)
            opt.step()
    seconds = time.time() - start

    val_acc = (model.predict(x_val) == y_val).mean()
    test_acc = (model.predict((x_test - mean) / std) == y_test).mean()
    log_run(name, {"epochs": epochs, "batch": batch, "lr": lr}, val_acc, seconds)
    print(f"{name}: validation {val_acc:.4f}, test {test_acc:.4f}, gap {val_acc - test_acc:+.4f}")


run("split: random", random_train, random_val)
run("split: by track", track_train, track_val)