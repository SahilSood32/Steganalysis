# src/feature_extraction.py
import cv2
import os
import numpy as np
from scipy import stats
from tqdm import tqdm
import joblib

def _srm_base_kernels():
    """
    A richer SRM-like filter bank (constructed from several base patterns).
    Not exhaustive SRM but significantly larger than the original small set.
    Returns a list of numpy kernels.
    """
    bases = [
        # 5x5 filtered center strong
        [[0,0,0,0,0],
         [0,-1,2,-1,0],
         [0,2,-4,2,0],
         [0,-1,2,-1,0],
         [0,0,0,0,0]],
        # vertical emphasis
        [[0,0,0,0,0],
         [0,0,-1,2,-1],
         [0,0,2,-4,2],
         [0,0,-1,2,-1],
         [0,0,0,0,0]],
        # 3x3 laplacian like
        [[-1,2,-1],
         [2,-4,2],
         [-1,2,-1]],
        # second-order differences
        [[1,-2,1],
         [-2,4,-2],
         [1,-2,1]],
        # simple laplace
        [[0,1,0],
         [1,-4,1],
         [0,1,0]],
        # edge detectors
        [[-1,0,1],
         [-2,0,2],
         [-1,0,1]],
        [[0,0,0],
         [1,-2,1],
         [0,0,0]],
        [[0,1,0],
         [0,-2,0],
         [0,1,0]],
        # some diagonal emphasis
        [[0,-1,0],
         [-1,4,-1],
         [0,-1,0]]
    ]

    filters = []
    for k in bases:
        k = np.array(k, dtype=np.float32)
        filters.append(k)
        filters.append(np.flip(k, 0))
        filters.append(np.flip(k, 1))
        filters.append(np.rot90(k))
    # unique by shape+values (dedupe)
    uniq = []
    seen = set()
    for f in filters:
        key = (f.shape, tuple(f.ravel().tolist()))
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    # if we have <30, pad by small variations
    while len(uniq) < 30:
        # create small scaled versions
        f = uniq[len(uniq) % len(uniq)] * (1 + 0.05 * (len(uniq) % 5))
        uniq.append(f)
    return uniq[:30]

KERNELS = _srm_base_kernels()


def lsb_residual(img):
    """
    Compute an LSB-sensitive residual map.
    img: uint8 grayscale
    returns float32 residual emphasizing least significant bits.
    """
    bit0 = (img & 1).astype(np.float32)
    bit1 = ((img >> 1) & 1).astype(np.float32)
    # focus on 1-bit-plane differences and local neighbors
    m0 = bit0 - bit1
    return m0


def extract_features(img, quantize_bins=16):
    """
    Handcrafted features:
     - For each SRM-like kernel: mean,std,skew,kurt and histogram (quantized)
     - LSB residual: stats + histogram
    Returns 1D float32 feature vector.
    """
    feats = []
    # SRM residual stats
    for k in KERNELS:
        r = cv2.filter2D(img.astype(np.float32), -1, k)
        r = np.nan_to_num(r)
        feats.append(np.mean(r))
        feats.append(np.std(r))
        feats.append(stats.skew(r.ravel(), nan_policy='omit'))
        # kurtosis disabled to avoid RAM spikes
        feats.append(0.0)
        # quantized histogram around small range
        h, _ = np.histogram(np.clip(r, -8, 8).ravel(), bins=quantize_bins, range=(-8, 8), density=True)
        feats.extend(h.tolist())
    # LSB residual features
    l = lsb_residual(img)
    feats.append(np.mean(l))
    feats.append(np.std(l))
    feats.append(stats.skew(l.ravel(), nan_policy='omit'))
    feats.append(stats.kurtosis(l.ravel(), nan_policy='omit'))
    h, _ = np.histogram(l.ravel(), bins=quantize_bins, range=(-1, 1), density=True)
    feats.extend(h.tolist())

    feats = np.nan_to_num(np.array(feats, dtype=np.float32))
    return feats


def residual_map(img):
    """
    Build a multi-channel residual map intended for CNN input.
    Will combine some SRM responses + LSB residual.
    Returns H x W x C float32
    """
    maps = []
    # take first 6 SRM responses (or up to available)
    for k in KERNELS[:6]:
        r = cv2.filter2D(img.astype(np.float32), -1, k)
        maps.append(r)
    l = lsb_residual(img)
    maps.append(l)
    return np.stack(maps, axis=-1).astype(np.float32)


def build_feature_dataset(root, split, img_size=None, save_path=None):
    """
    Walks root/split/<class> and extracts features for each image.
    img_size: if provided -> image will be resized; recommended to keep None to preserve LSB
    save_path: joblib path to cache
    """
    path = os.path.join(root, split)
    classes = sorted([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))])
    X = []
    y = []
    for idx, cls in enumerate(classes):
        folder = os.path.join(path, cls)
        for f in tqdm(sorted(os.listdir(folder)), desc=f"{split} {cls}"):
            p = os.path.join(folder, f)
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)
            if img_size:
                img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
            feats = extract_features(img)
            X.append(feats)
            y.append(idx)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump((X, y), save_path, compress=3)
    return X, y
