
from pathlib import Path
import soundfile as sf
import numpy as np

DATASET = Path("data/pcg_raw/training")

wav_files = list(DATASET.rglob("*.wav"))

print("ECG-GUARD PCG AUDIO INSPECTION")
print("-" * 40)
print("Total WAV recordings:", len(wav_files))

valid = 0
invalid = 0

for file in wav_files:
    try:
        audio, sample_rate = sf.read(file)

        if audio.size == 0 or not np.isfinite(audio).all():
            invalid += 1
            continue

        valid += 1

    except Exception as error:
        invalid += 1
        print("Error:", file.name, error)

print("\nINSPECTION SUMMARY")
print("Valid recordings:", valid)
print("Invalid recordings:", invalid)
print("Sample rate:", sample_rate)
print("Channels:", audio.ndim)
print("Duration of last recording:", len(audio) / sample_rate, "seconds")
