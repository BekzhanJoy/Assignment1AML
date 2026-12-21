import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from config import S
from layers import FullyConnected, ReLU, softmax_with_cross_entropy
from optimizers import Adam

X, y = make_moons(n_samples=1000, noise=0.2, random_state=S)

xs = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 400)
ys = np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 400)
gx, gy = np.meshgrid(xs, ys)
grid = np.column_stack([gx.ravel(), gy.ravel()])


def make_mlp(widths, rng):
    layers = []
    n_in = 2
    for w in widths:
        layers += [FullyConnected(n_in, w, rng), ReLU()]
        n_in = w
    layers.append(FullyConnected(n_in, 2, rng))
    return layers


def forward(layers, data):
    for layer in layers:
        data = layer.forward(data)
    return data


def params(layers):
    return [p for l in layers if isinstance(l, FullyConnected) for p in (l.W, l.b)]


def patterns(layers, data):
    forward(layers, data)
    masks = [l.mask for l in layers if isinstance(l, ReLU)]
    return np.hstack(masks)


def count_regions(layers):
    pat = patterns(layers, grid)
    _, region_id = np.unique(pat, axis=0, return_inverse=True)
    return int(region_id.max()) + 1, region_id.reshape(gx.shape)


def train(widths, epochs=200, lr=0.01, batch=50):
    rng = np.random.default_rng(S)
    layers = make_mlp(widths, rng)
    opt = Adam(params(layers), lr=lr)
    counts = {0: count_regions(layers)[0]}
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            _, d = softmax_with_cross_entropy(forward(layers, X[idx]), y[idx])
            for layer in reversed(layers):
                d = layer.backward(d)
            opt.step()
        if epoch in (1, 5, 20, epochs):
            counts[epoch] = count_regions(layers)[0]
    acc = (forward(layers, X).argmax(axis=1) == y).mean()
    return layers, counts, acc


def affine_map(layers, point):
    forward(layers, point[None, :])
    A = np.eye(2)
    c = np.zeros(2)
    for layer in layers:
        if isinstance(layer, FullyConnected):
            A = A @ layer.W.value
            c = c @ layer.W.value + layer.b.value
        else:
            A = A * layer.mask[0]
            c = c * layer.mask[0]
    return A, c


if __name__ == "__main__":
    configs = {"1x8": [8], "1x32": [32], "1x128": [128], "2x16": [16, 16]}
    results = {}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, (name, widths) in zip(axes, configs.items()):
        layers, counts, acc = train(widths)
        results[name] = (layers, counts)
        n, region_map = count_regions(layers)
        ax.imshow(region_map % 20, extent=(xs[0], xs[-1], ys[0], ys[-1]),
                  origin="lower", cmap="tab20", alpha=0.6)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="bwr", s=4)
        ax.set_title(f"{name}: {n} regions, train acc {acc:.3f}")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        print(name, "regions by epoch:", counts, "accuracy:", acc)
    plt.tight_layout()
    plt.savefig("b4_regions.png")

    plt.figure(figsize=(6, 4))
    for name, (_, counts) in results.items():
        plt.plot(list(counts.keys()), list(counts.values()), marker="o", label=name)
    plt.xscale("symlog")
    plt.title("Number of linear regions during training")
    plt.xlabel("epoch")
    plt.ylabel("regions on 400x400 grid")
    plt.legend()
    plt.tight_layout()
    plt.savefig("b4_regions_by_epoch.png")

    layers = results["1x8"][0]
    point = np.array([0.5, 0.25])
    A, c = affine_map(layers, point)
    by_map = point @ A + c
    by_net = forward(layers, point[None, :])[0]
    print("affine map: A =", A.round(4).tolist(), "c =", c.round(4).tolist())
    print("from affine map:", by_map, "from network:", by_net,
          "match:", np.allclose(by_map, by_net))