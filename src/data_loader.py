# src/data_loader.py
import os
import math
import numpy as np
import cv2
from tensorflow.keras.utils import Sequence
from src.feature_extraction import residual_map
import random

def _resize_residual_map(rmap, target_size):
    """
    Resize but channel-wise to reduce memory. Default: keep original if target_size is None.
    target_size: (h,w)
    """
    if target_size is None:
        return rmap.astype(np.float32)
    h_out, w_out = target_size
    out = []
    for c in range(rmap.shape[-1]):
        ch = rmap[..., c].astype(np.float32)
        if ch.shape[0] != h_out or ch.shape[1] != w_out:
            ch = cv2.resize(ch, (w_out, h_out), interpolation=cv2.INTER_AREA)
        out.append(ch)
    return np.stack(out, axis=-1).astype(np.float32)


def _augment_lsb(img, prob_flip=0.01):
    """
    Augment image by randomly flipping LSB of some pixels (in-memory) with small probability.
    This simulates slight stego/noise and helps generalization.
    img: uint8 grayscale
    prob_flip: probability per pixel of flipping the LSB
    """
    if prob_flip <= 0:
        return img
    mask = np.random.rand(*img.shape) < prob_flip
    # flip LSB where mask True
    out = img.copy()
    out[mask] = (out[mask] ^ 1).astype(np.uint8)
    return out


def get_image_generators(dataset_root, img_size=None, batch_size=4, mode="residual", augment=False):
    """
    Returns train, val, test generators.
    img_size: if None -> don't resize (recommended to preserve LSB). If tuple (h,w) or int (square), will resize.
    augment: enable LSB flips on train
    """
    dataset_root = os.path.abspath(dataset_root)
    if isinstance(img_size, int):
        img_size = (img_size, img_size)

    class ResidualDataGenerator(Sequence):
        def __init__(self, folder, batch_size, img_size, shuffle=True, augment=False):
            self.folder = os.path.abspath(folder)
            self.batch_size = batch_size
            self.img_size = img_size
            self.shuffle = shuffle
            self.augment = augment

            self.paths = []
            self.labels = []

            classes = sorted([d for d in os.listdir(self.folder) if os.path.isdir(os.path.join(self.folder, d))])
            for idx, cls in enumerate(classes):
                cpath = os.path.join(self.folder, cls)
                for f in sorted(os.listdir(cpath)):
                    self.paths.append(os.path.join(cpath, f))
                    self.labels.append(idx)

            self.indices = np.arange(len(self.paths))
            if self.shuffle:
                np.random.shuffle(self.indices)

        def __len__(self):
            return int(math.ceil(len(self.paths) / self.batch_size))

        def on_epoch_end(self):
            if self.shuffle:
                np.random.shuffle(self.indices)

        def __getitem__(self, index):
            idxs = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
            X = []
            Y = []
            for i in idxs:
                p = self.paths[i]
                img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                if img.dtype != np.uint8:
                    img = img.astype(np.uint8)

                # augmentation: small random LSB flips (only for training)
                if self.augment and random.random() < 0.5:
                    img = _augment_lsb(img, prob_flip=0.01)

                r = residual_map(img)  # HxWxc

                # resize if requested
                r = _resize_residual_map(r, self.img_size)
                # TLU normalization: clip residuals to [-3,3] then scale to [-1,1]
                r = np.clip(r, -3.0, 3.0).astype(np.float32) / 3.0
                X.append(r)
                Y.append(self.labels[i])

            if len(X) == 0:
                # avoid returning empty arrays
                return np.zeros((0, (self.img_size[0] if self.img_size else 0),
                                 (self.img_size[1] if self.img_size else 0), 0)), np.array([], dtype=np.int32)
            return np.array(X, dtype=np.float32), np.array(Y, dtype=np.int32)

    train = ResidualDataGenerator(os.path.join(dataset_root, "train"), batch_size, img_size, shuffle=True, augment=augment)
    val = ResidualDataGenerator(os.path.join(dataset_root, "val"), batch_size, img_size, shuffle=False, augment=False)
    test = ResidualDataGenerator(os.path.join(dataset_root, "test"), batch_size, img_size, shuffle=False, augment=False)
    return train, val, test
