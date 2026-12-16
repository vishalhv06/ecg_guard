
import numpy as np
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "mitbih_beats.npz"

print("ECG-GUARD DATASET VERIFICATION")
print("=" * 45)

data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]
groups = data["groups"]

print("ECG data shape:", X.shape)
print("Label shape:", y.shape)
print("Record groups shape:", groups.shape)

print("\nClass distribution:")
counts = Counter(y.tolist())

print("Normal (0):", counts.get(0, 0))
print("PVC (1):", counts.get(1, 0))

print("\nNumber of unique records:", len(np.unique(groups)))
print("Unique labels:", np.unique(y))
print("Missing values:", np.isnan(X).sum())

print("\nDataset verification completed.")
