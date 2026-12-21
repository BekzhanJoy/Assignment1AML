import time
import numpy as np
import matplotlib.pyplot as plt
from config import S, H
from data_utils import load_data
from model import Model
from layers import softmax_with_cross_entropy
from optimizers import Adam, l2_regularization, step_decay
from experiment_log import log_run

params = {"lr": 0.001, "epochs": 20, "batch": 128, "p_drop": 0.3, "reg": 1e-4}

x_tr, y_tr, x_val, y_val, x_test, y_test = load_data()
rng = np.random.default_rng(S)
model = Model(3072, H, 43, rng, p_drop=params["p_drop"])
opt = Adam(model.params(), lr=params["lr"])

history = {"train_loss": [], "train_acc": [], "val_acc": []}
start = time.time()

for epoch in range(params["epochs"]):
    opt.lr = step_decay(params["lr"], epoch, drop=0.5, every=8)
    order = rng.permutation(len(x_tr))
    losses = []
    for i in range(0, len(x_tr), params["batch"]):
        idx = order[i:i + params["batch"]]
        opt.zero_grad()
        loss, dscores = softmax_with_cross_entropy(model.forward(x_tr[idx]), y_tr[idx])
        loss += l2_regularization(model.params(), params["reg"])
        model.backward(dscores)
        opt.step()
        losses.append(loss)

    train_acc = (model.predict(x_tr) == y_tr).mean()
    val_acc = (model.predict(x_val) == y_val).mean()
    history["train_loss"].append(np.mean(losses))
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)
    print(f"epoch {epoch + 1}: loss {np.mean(losses):.4f}, "
          f"train {train_acc:.4f}, val {val_acc:.4f}, lr {opt.lr:.5f}")

seconds = time.time() - start
log_run("B1 MLP", params, val_acc, seconds)

test_acc = (model.predict(x_test) == y_test).mean()
print(f"test accuracy: {test_acc:.4f}, time {seconds:.0f} s")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
epochs = range(1, params["epochs"] + 1)
ax1.plot(epochs, history["train_loss"], label="train loss")
ax1.set_title("B1: loss")
ax1.set_xlabel("epoch")
ax1.set_ylabel("cross-entropy loss")
ax1.legend()
ax2.plot(epochs, history["train_acc"], label="train")
ax2.plot(epochs, history["val_acc"], label="validation")
ax2.set_title("B1: accuracy")
ax2.set_xlabel("epoch")
ax2.set_ylabel("accuracy")
ax2.legend()
plt.tight_layout()
plt.savefig("b1_curves.png")
print("saved b1_curves.png")