# src/data_prep.py
import os
import shutil
import random
from pathlib import Path

def prepare_dataset(root_in, root_out, train_ratio=0.75, val_ratio=0.125, test_ratio=0.125, seed=42):
    """
    root_in: raw dataset folder (either contains subfolders or mixed files)
    root_out: prepared folder with train/val/test / clean / stego
    """
    random.seed(seed)
    os.makedirs(root_out, exist_ok=True)

    # detect if already structured
    children = [p for p in Path(root_in).iterdir() if p.is_dir()]
    if children and len(children) >= 2:
        # assume subfolders correspond to classes
        classes = [c.name for c in children]
        print("Detected class folders:", classes)
        filemap = {}
        for c in classes:
            files = [str(p) for p in (Path(root_in)/c).glob('*') if p.is_file()]
            filemap[c] = files
    else:
        # detect by filename pattern (stego vs cover)
        files = [str(p) for p in Path(root_in).glob('*') if p.is_file()]
        stego = [f for f in files if 'stego' in f.lower() or 'steg' in f.lower()]
        cover = [f for f in files if f not in stego]
        # fallback: if equal split not found, assume half cover half stego by ordering
        if not stego or not cover:
            half = len(files)//2
            cover = files[:half]
            stego = files[half:]
        filemap = {'clean': cover, 'stego': stego}
        print(f"Detected {len(cover)} covers, {len(stego)} stego by filename heuristics.")

    # normalize class names to clean/stego
    if set(filemap.keys()) != {'clean','stego'}:
        # pick two classes and map first->clean, second->stego
        ks = list(filemap.keys())
        filemap = {'clean': filemap[ks[0]], 'stego': filemap[ks[1]]}

    # shuffle and split
    for cls, files in filemap.items():
        random.shuffle(files)
        n = len(files)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val
        splits = {
            'train': files[:n_train],
            'val': files[n_train:n_train+n_val],
            'test': files[n_train+n_val:]
        }
        for split_name, flist in splits.items():
            out_dir = Path(root_out)/split_name/cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in flist:
                fname = Path(f).name
                dst = out_dir / fname
                if not dst.exists():
                    shutil.copy(f, dst)
    print("Dataset prepared at:", root_out)

if __name__ == "__main__":
    # example usage
    # prepare_dataset(r'D:/stegodataset', r'D:/archiveee')
    pass
