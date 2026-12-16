
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

print("Loading MIT-BIH Record 100...")

# Load ECG recording
record = wfdb.read_record(
    "physionet://mitdb/1.0.0/100",
    layout="uniform"
)

# Extract physical ECG signals
ecg = record.signals.values[:, 0]

fs = record.metadata.fs

# Load heartbeat annotations
annotation = wfdb.read_annotations(
    "physionet://mitdb/1.0.0/100.atr"
)

samples = np.asarray(annotation.sample)
symbols = np.asarray(annotation.symbol)

# Count annotation symbols
counts = Counter(symbols.tolist())

print("\nECG-GUARD ANNOTATION ANALYSIS")
print("=" * 40)

for symbol, count in counts.most_common():
    print(f"{symbol}: {count}")

normal_count = counts.get("N", 0)
pvc_count = counts.get("V", 0)

print("\nTARGET CLASS COUNTS")
print("-" * 40)
print("Normal beats (N):", normal_count)
print("PVC beats (V):", pvc_count)

# Plot annotated ECG
seconds = 10
stop = seconds * fs

time = np.arange(stop) / fs

plt.figure(figsize=(15, 5))

plt.plot(time, ecg[:stop],
         label="ECG Signal", linewidth=1)

normal_mask = (symbols == "N") & (samples < stop)
pvc_mask = (symbols == "V") & (samples < stop)

plt.scatter(
    samples[normal_mask] / fs,
    ecg[samples[normal_mask]],
    label="Normal (N)",
    marker="o",
    s=35
)

plt.scatter(
    samples[pvc_mask] / fs,
    ecg[samples[pvc_mask]],
    label="PVC (V)",
    marker="x",
    s=60
)

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (mV)")
plt.title("MIT-BIH Record 100 - Annotated ECG")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
