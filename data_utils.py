import numpy as np
from split import get_tracks, split_by_track


def load_data():
    x_train = np.load("data/train_x.npy").reshape(-1, 32 * 32 * 3).astype(np.float32) / 255.0
    y_train = np.load("data/train_y.npy")
    x_test = np.load("data/test_x.npy").reshape(-1, 32 * 32 * 3).astype(np.float32) / 255.0
    y_test = np.load("data/test_y.npy")

    train_mask, val_mask = split_by_track(get_tracks())
    x_tr, y_tr = x_train[train_mask], y_train[train_mask]
    x_val, y_val = x_train[val_mask], y_train[val_mask]

    mean = x_tr.mean(axis=0)
    std = x_tr.std(axis=0) + 1e-8
    x_tr = (x_tr - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std
    return x_tr, y_tr, x_val, y_val, x_test, y_test