import os

def ensure_folders():
    os.makedirs('results/models', exist_ok=True)
    os.makedirs('results/features', exist_ok=True)
    os.makedirs('results/logs', exist_ok=True)
