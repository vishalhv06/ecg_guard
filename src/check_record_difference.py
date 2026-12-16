
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

raw = np.load(DATA_DIR / "mitbih_beats.npz")
filtered = np.load(DATA_DIR / "mitbih_beats_filtered.npz")

raw_groups = set(raw["groups"].astype(str))
filtered_groups = set(filtered["groups"].astype(str))

print("RECORD COMPARISON")
print("=" * 40)

print("Original records:", len(raw_groups))
print("Filtered records:", len(filtered_groups))

print("\nMissing from filtered dataset:")

for record in sorted(raw_groups - filtered_groups):
    print("Record:", record)

print("\nExtra records in filtered dataset:")

for record in sorted(filtered_groups - raw_groups):
    print("Record:", record)

print("\nComparison completed.")
