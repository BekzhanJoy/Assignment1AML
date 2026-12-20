import numpy as np
from torchvision.datasets import GTSRB


def load(split):
    ds = GTSRB(root="data", split=split, download=True)
    images, labels = [], []

    for img, label in ds:
        img = img.convert("RGB").resize((32, 32))
        images.append(np.array(img))
        labels.append(label)

    return np.stack(images), np.array(labels)


if __name__ == "__main__":

    for split in ["train", "test"]:
        x, y = load(split)
        print(split, x.shape, y.shape)
        np.save(f"data/{split}_x.npy", x)
        np.save(f"data/{split}_y.npy", y)