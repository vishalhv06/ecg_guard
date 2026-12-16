
import wfdb
import numpy as np
from scipy.signal import butter, sosfiltfilt

print("CHECKING MIT-BIH RECORD 121")
print("=" * 45)

record_url = "physionet://mitdb/1.0.0/121"

# Load ECG recording
record = wfdb.read_record(
    record_url,
    layout="uniform"
)

ecg = record.signals.values[:, 0]
fs = record.metadata.fs

print("ECG shape:", ecg.shape)
print("Sampling frequency:", fs)

# Design Butterworth filter
sos = butter(
    4,
    [0.5, 40],
    btype="bandpass",
    fs=fs,
    output="sos"
)

# Filter continuous ECG
filtered_ecg = sosfiltfilt(sos, ecg)

print("Filtered ECG shape:", filtered_ecg.shape)
print("NaN values:", np.isnan(filtered_ecg).sum())

# Load annotations
annotation = wfdb.read_annotations(record_url + ".atr")

samples = np.asarray(annotation.sample)
symbols = np.asarray(annotation.symbol)

normal = 0
pvc = 0

for sample, symbol in zip(samples, symbols):

    if symbol not in ["N", "V"]:
        continue

    start = int(sample) - 72
    end = int(sample) + 144

    if start < 0 or end > len(filtered_ecg):
        continue

    if symbol == "N":
        normal += 1
    elif symbol == "V":
        pvc += 1

print("\nVALID FILTERED BEATS")
print("Normal:", normal)
print("PVC:", pvc)
print("Total:", normal + pvc)
