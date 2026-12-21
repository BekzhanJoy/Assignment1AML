import numpy as np
from split import get_tracks, split_by_track

train_mask, val_mask = split_by_track(get_tracks())
np.savez_compressed(
    "gtsrb_32.npz",
    x_train=np.load("data/train_x.npy"),
    y_train=np.load("data/train_y.npy"),
    x_test=np.load("data/test_x.npy"),
    y_test=np.load("data/test_y.npy"),
    train_mask=train_mask,
    val_mask=val_mask,
)
print("saved gtsrb_32.npz")