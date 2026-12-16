
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
FIGURE_DIR = BASE_DIR / "results" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

raw = np.load(DATA_DIR / "mitbih_beats.npz")
filtered = np.load(DATA_DIR / "mitbih_beats_filtered.npz")

raw_X = raw["X"]
raw_y = raw["y"]
raw_groups = raw["groups"]

filtered_X = filtered["X"]
filtered_y = filtered["y"]
filtered_groups = filtered["groups"]

# Select a common Normal beat from the same record
record_id = "100"

raw_indices = np.where(
    (raw_groups == record_id) & (raw_y == 0)
)[0]

filtered_indices = np.where(
    (filtered_groups == record_id) & (filtered_y == 0)
)[0]

if len(raw_indices) == 0 or len(filtered_indices) == 0:
    raise RuntimeError("Could not find matching beats.")

# Match by order within record and class
raw_beat = raw_X[raw_indices[0]]
filtered_beat = filtered_X[filtered_indices[0]]

time_ms = np.arange(216) / 360 * 1000

plt.figure(figsize=(12, 6))

plt.plot(time_ms, raw_beat, label="Original ECG", alpha=0.8)
plt.plot(time_ms, filtered_beat, label="Filtered ECG", linewidth=1.5)

plt.axvline(
    72 / 360 * 1000,
    linestyle="--",
    label="Annotation point"
)

plt.title("ECG-Guard: Raw vs Butterworth Filtered ECG")
plt.xlabel("Time (ms)")
plt.ylabel("Amplitude (mV)")
plt.legend()
plt.grid(True)
plt.tight_layout()

output = FIGURE_DIR / "raw_vs_filtered.png"
plt.savefig(output, dpi=300)
plt.show()

print("Raw vs filtered comparison saved:", output)
