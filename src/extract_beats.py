
import wfdb
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path

# --------------------------------------------------
# ECG-GUARD: MIT-BIH BEAT EXTRACTION
# --------------------------------------------------

print("ECG-GUARD BEAT EXTRACTION")
print("=" * 50)

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# MIT-BIH records
RECORDS = [
    "100", "101", "102", "103", "104", "105",
    "106", "107", "108", "109", "111", "112",
    "113", "114", "115", "116", "117", "118",
    "119", "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207",
    "208", "209", "210", "212", "213", "214",
    "215", "217", "219", "220", "221", "222",
    "223", "228", "230", "231", "232", "233", "234"
]

# Beat extraction settings
BEFORE = 72
AFTER = 144
WINDOW_SIZE = BEFORE + AFTER
EXPECTED_FS = 360

# Target labels
LABELS = {
    "N": 0,  # Normal
    "V": 1   # PVC
}

all_beats = []
all_labels = []
all_groups = []

record_summary = []

# --------------------------------------------------
# PROCESS EACH RECORD
# --------------------------------------------------

for record_id in RECORDS:

    print(f"\nProcessing Record {record_id}...")

    try:
        record_url = f"physionet://mitdb/1.0.0/{record_id}"

        # Load ECG signal
        record = wfdb.read_record(
            record_url,
            layout="uniform"
        )

        ecg = record.signals.values[:, 0]
        fs = record.metadata.fs

        if fs != EXPECTED_FS:
            print(f"Skipping: unexpected sampling frequency {fs}")
            continue

        # Load beat annotations
        annotation = wfdb.read_annotations(
            record_url + ".atr"
        )

        samples = np.asarray(annotation.sample)
        symbols = np.asarray(annotation.symbol)

        record_beats = []
        record_labels = []

        # Extract only N and V beats
        for sample, symbol in zip(samples, symbols):

            if symbol not in LABELS:
                continue

            start = int(sample) - BEFORE
            end = int(sample) + AFTER

            # Avoid incomplete windows at signal boundaries
            if start < 0 or end > len(ecg):
                continue

            beat = ecg[start:end]

            if len(beat) != WINDOW_SIZE:
                continue

            record_beats.append(beat)
            record_labels.append(LABELS[symbol])

        if len(record_beats) == 0:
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

        print(f"Normal beats: {normal}")
        print(f"PVC beats: {pvc}")
        print(f"Total extracted: {len(record_labels)}")

    except Exception as error:
        print(f"Could not process record {record_id}: {error}")


# --------------------------------------------------
# SAVE PROCESSED DATASET
# --------------------------------------------------

X = np.asarray(all_beats, dtype=np.float32)
y = np.asarray(all_labels, dtype=np.int64)
groups = np.asarray(all_groups)

print("\n" + "=" * 50)
print("EXTRACTION COMPLETED")
print("=" * 50)

if len(X) == 0:
    raise RuntimeError("No beats were extracted. Check dataset access.")

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)

final_counts = Counter(y.tolist())

print("Normal beats (N):", final_counts.get(0, 0))
print("PVC beats (V):", final_counts.get(1, 0))
print("Total beats:", len(y))
print("Records processed:", len(record_summary))

# Save dataset
np.savez_compressed(
    OUTPUT_DIR / "mitbih_beats.npz",
    X=X,
    y=y,
    groups=groups
)

# Save record-wise summary
pd.DataFrame(record_summary).to_csv(
    OUTPUT_DIR / "extraction_summary.csv",
    index=False
)

print("\nSaved files:")
print(OUTPUT_DIR / "mitbih_beats.npz")
print(OUTPUT_DIR / "extraction_summary.csv")
