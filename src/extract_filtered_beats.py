
import wfdb
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter
from scipy.signal import butter, sosfiltfilt

# --------------------------------------------------
# ECG-GUARD: FILTERED BEAT EXTRACTION
# --------------------------------------------------

print("ECG-GUARD FILTERED BEAT EXTRACTION")
print("=" * 50)

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RECORDS = [
    "100", "101", "102", "103", "104", "105",
    "106", "107", "108", "109", "111", "112",
    "113", "114", "115", "116", "117", "118",
    "119", "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207",
    "208", "209", "210", "212", "213", "214",
    "215", "217", "219", "220", "221", "222",
    "223", "228", "230", "231", "232", "233",
    "234"
]

FS = 360
BEFORE = 72
AFTER = 144
WINDOW_SIZE = BEFORE + AFTER

# Butterworth filter configuration
LOW_CUTOFF = 0.5
HIGH_CUTOFF = 40
FILTER_ORDER = 4

sos = butter(
    FILTER_ORDER,
    [LOW_CUTOFF, HIGH_CUTOFF],
    btype="bandpass",
    fs=FS,
    output="sos"
)

LABELS = {"N": 0, "V": 1}

all_beats = []
all_labels = []
all_groups = []
record_summary = []

# --------------------------------------------------
# PROCESS RECORDS
# --------------------------------------------------

for record_id in RECORDS:

    print(f"\nProcessing Record {record_id}...")

    try:
        record_url = f"physionet://mitdb/1.0.0/{record_id}"

        record = wfdb.read_record(
            record_url,
            layout="uniform"
        )

        ecg = record.signals.values[:, 0]
        fs = record.metadata.fs

        if fs != FS:
            print(f"Skipping: unexpected sampling rate {fs}")
            continue

        # Filter the complete continuous ECG recording
        filtered_ecg = sosfiltfilt(sos, ecg)

        # Load annotations
        annotation = wfdb.read_annotations(
            record_url + ".atr"
        )

        samples = np.asarray(annotation.sample)
        symbols = np.asarray(annotation.symbol)

        record_beats = []
        record_labels = []

        # Extract labelled beats from filtered signal
        for sample, symbol in zip(samples, symbols):

            if symbol not in LABELS:
                continue

            start = int(sample) - BEFORE
            end = int(sample) + AFTER

            if start < 0 or end > len(filtered_ecg):
                continue

            beat = filtered_ecg[start:end]

            if len(beat) != WINDOW_SIZE:
                continue

            record_beats.append(beat)
            record_labels.append(LABELS[symbol])

        if not record_beats:
            print("No target beats found.")
            continue

        all_beats.extend(record_beats)
        all_labels.extend(record_labels)
        all_groups.extend([record_id] * len(record_labels))

        counts = Counter(record_labels)

        normal = counts.get(0, 0)
        pvc = counts.get(1, 0)

        record_summary.append({
            "Record": record_id,
            "Normal": normal,
            "PVC": pvc,
            "Total": len(record_labels)
        })

        print(f"Normal: {normal}")
        print(f"PVC: {pvc}")
        print(f"Total: {len(record_labels)}")

    except Exception as error:
        print(f"Error processing record {record_id}: {error}")


# --------------------------------------------------
# SAVE FILTERED DATASET
# --------------------------------------------------

X_filtered = np.asarray(all_beats, dtype=np.float32)
y = np.asarray(all_labels, dtype=np.int64)
groups = np.asarray(all_groups)

if len(X_filtered) == 0:
    raise RuntimeError("No filtered beats were extracted.")

np.savez_compressed(
    OUTPUT_DIR / "mitbih_beats_filtered.npz",
    X=X_filtered,
    y=y,
    groups=groups
)

pd.DataFrame(record_summary).to_csv(
    OUTPUT_DIR / "filtered_extraction_summary.csv",
    index=False
)

print("\n" + "=" * 50)
print("FILTERED EXTRACTION COMPLETED")
print("=" * 50)

print("Filtered dataset shape:", X_filtered.shape)
print("Normal beats:", np.sum(y == 0))
print("PVC beats:", np.sum(y == 1))
print("Total beats:", len(y))
print("Unique records:", len(np.unique(groups)))

print("\nSaved:")
print(OUTPUT_DIR / "mitbih_beats_filtered.npz")
print(OUTPUT_DIR / "filtered_extraction_summary.csv")
