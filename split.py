import os
import numpy as np
from torchvision.datasets import GTSRB
from config import S


def get_tracks():
    ds = GTSRB(root="data", split="train", download=False)
    tracks = []
    for path, label in ds._samples:
        filename = os.path.basename(path)
        track_number = filename.split("_")[0]
        tracks.append(f"{label}_{track_number}")
    return np.array(tracks)


def split_by_track(tracks, val_share=0.2):
    rng = np.random.default_rng(S)
    names = np.unique(tracks)
    rng.shuffle(names)
    n_val = int(len(names) * val_share)
    is_val = np.isin(tracks, names[:n_val])
    return ~is_val, is_val


if __name__ == "__main__":
    tracks = get_tracks()
    train_mask, val_mask = split_by_track(tracks)
    print("tracks:", len(np.unique(tracks)))
    print("train:", train_mask.sum(), "val:", val_mask.sum())
    print("common:", len(set(tracks[train_mask]) & set(tracks[val_mask])))