# src/utils.py
import numpy as np
import os
import joblib

def save_joblib(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path, compress=3)

def load_joblib(path):
    return joblib.load(path)
