import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from layers import Param


class Conv2d:
    def __init__(self, in_channels, out_channels, kernel_size, rng, stride=1, padding=0):
        k = kernel_size
        scale = np.sqrt(2 / (in_channels * k * k))
        self.W = Param(scale * rng.normal(size=(out_channels, in_channels, k, k)))
        self.b = Param(np.zeros(out_channels))
        self.k = k
        self.stride = stride
        self.padding = padding

    def forward(self, X):
        N, C, H, W = X.shape
        k, s, p = self.k, self.stride, self.padding
        Xp = np.pad(X, ((0, 0), (0, 0), (p, p), (p, p)))
        windows = sliding_window_view(Xp, (k, k), axis=(2, 3))[:, :, ::s, ::s]
        OH, OW = windows.shape[2], windows.shape[3]
        self.cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(N * OH * OW, C * k * k)
        self.X_shape = X.shape
        self.Xp_shape = Xp.shape
        F = self.W.value.shape[0]
        out = self.cols @ self.W.value.reshape(F, -1).T + self.b.value
        return out.reshape(N, OH, OW, F).transpose(0, 3, 1, 2)

    def backward(self, dout):
        N, F, OH, OW = dout.shape
        C = self.X_shape[1]
        k, s, p = self.k, self.stride, self.padding
        d = dout.transpose(0, 2, 3, 1).reshape(-1, F)
        self.W.grad += (d.T @ self.cols).reshape(self.W.value.shape)
        self.b.grad += d.sum(axis=0)
        dcols = (d @ self.W.value.reshape(F, -1)).reshape(N, OH, OW, C, k, k)
        dXp = np.zeros(self.Xp_shape, dtype=dout.dtype)
        for i in range(k):
            for j in range(k):
                dXp[:, :, i:i + s * OH:s, j:j + s * OW:s] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
        H, W = self.X_shape[2], self.X_shape[3]
        return dXp[:, :, p:p + H, p:p + W]


class MaxPool2d:
    def forward(self, X):
        N, C, H, W = X.shape
        self.X_shape = X.shape
        blocks = X.reshape(N, C, H // 2, 2, W // 2, 2).transpose(0, 1, 2, 4, 3, 5)
        blocks = blocks.reshape(N, C, H // 2, W // 2, 4)
        self.idx = blocks.argmax(axis=-1)
        return np.take_along_axis(blocks, self.idx[..., None], axis=-1)[..., 0]

    def backward(self, dout):
        N, C, H, W = self.X_shape
        dblocks = np.zeros((N, C, H // 2, W // 2, 4), dtype=dout.dtype)
        np.put_along_axis(dblocks, self.idx[..., None], dout[..., None], axis=-1)
        dblocks = dblocks.reshape(N, C, H // 2, W // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5)
        return dblocks.reshape(N, C, H, W)


class Flatten:
    def forward(self, X):
        self.shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)