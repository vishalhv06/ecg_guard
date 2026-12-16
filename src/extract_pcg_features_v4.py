from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import soundfile as sf

from scipy.signal import butter, sosfiltfilt

DATASET = Path("data/pcg_raw/training")
OUTPUT = Path("data/processed/pcg_features_v4.csv")

SR = 2000
LOWCUT = 25
HIGHCUT = 400

features = []
errors = []

# Fourth-order Butterworth bandpass filter
sos = butter(
    4,
    [LOWCUT, HIGHCUT],
    btype="bandpass",
    fs=SR,
    output="sos"
)

print("PCG V4 FILTERED FEATURE EXTRACTION")
print("=" * 55)

for folder in sorted(DATASET.glob("training-*")):

    labels = pd.read_csv(
        folder / "REFERENCE.csv",
        header=None,
        names=["recording", "label"]
    )

    for _, row in labels.iterrows():

        recording = str(row["recording"])
        raw_label = int(row["label"])

        if raw_label not in (-1, 1):
            errors.append(f"{recording}: Invalid label")
            continue

        label = 0 if raw_label == -1 else 1
        wav_path = folder / f"{recording}.wav"

        try:
            audio, sr = sf.read(
                wav_path,
                dtype="float32"
            )

            if sr != SR:
                raise ValueError(f"Unexpected sample rate: {sr}")

            if audio.ndim == 2:
                audio = audio.mean(axis=1)

            if audio.ndim != 1 or len(audio) <= 100:
                raise ValueError("Invalid audio length")

            if not np.isfinite(audio).all():
                raise ValueError("Invalid audio values")

            # Remove DC offset
            audio = audio - np.mean(audio)

            # Apply bandpass filter
            filtered = sosfiltfilt(sos, audio)

            # MFCC extraction
            mfcc = librosa.feature.mfcc(
                y=filtered,
                sr=sr,
                n_mfcc=20,
                n_fft=512,
                hop_length=256
            )

            centroid = librosa.feature.spectral_centroid(
                y=filtered,
                sr=sr,
                n_fft=512,
                hop_length=256
            )

            bandwidth = librosa.feature.spectral_bandwidth(
                y=filtered,
                sr=sr,
                n_fft=512,
                hop_length=256
            )

            zcr = librosa.feature.zero_crossing_rate(
                filtered,
                frame_length=512,
                hop_length=256
            )

            rms = librosa.feature.rms(
                y=filtered,
                frame_length=512,
                hop_length=256
            )

            row_features = {}

            for i in range(20):
                row_features[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
                row_features[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

            for name, values in [
                ("centroid", centroid),
                ("bandwidth", bandwidth),
                ("zcr", zcr),
                ("rms", rms)
            ]:
                row_features[f"{name}_mean"] = float(np.mean(values))
                row_features[f"{name}_std"] = float(np.std(values))

            row_features["recording"] = recording
            row_features["source_database"] = folder.name
            row_features["label"] = label

            # Quality metadata, not model features
            row_features["original_rms"] = float(
                np.sqrt(np.mean(audio.astype(np.float64) ** 2))
            )

            row_features["filtered_rms"] = float(
                np.sqrt(np.mean(filtered.astype(np.float64) ** 2))
            )

            features.append(row_features)

        except Exception as error:
            errors.append(f"{recording}: {error}")

    print("Completed:", folder.name)

df = pd.DataFrame(features)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nPCG V4 EXTRACTION COMPLETE")
print("Processed:", len(df))
print("Errors:", len(errors))
print("Shape:", df.shape)

print("\nSOURCE DISTRIBUTION")
print(pd.crosstab(df["source_database"], df["label"]))

print("\nSaved:", OUTPUT)

if errors:
    print("\nERRORS:")
    for error in errors:
        print(error)