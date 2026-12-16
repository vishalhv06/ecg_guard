from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import soundfile as sf

DATASET = Path("data/pcg_raw/training")
OUTPUT = Path("data/processed/pcg_features_v3.csv")

EXPECTED_SR = 2000
TARGET_RMS = 0.1

features = []
errors = []

print("PCG V3 FEATURE EXTRACTION")
print("=" * 50)

for folder in sorted(DATASET.glob("training-*")):

    label_file = folder / "REFERENCE.csv"

    labels = pd.read_csv(
        label_file,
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

            if sr != EXPECTED_SR:
                raise ValueError(
                    f"Unexpected sampling rate: {sr}"
                )

            if audio.ndim == 2:
                audio = np.mean(audio, axis=1)

            if audio.ndim != 1 or len(audio) == 0:
                raise ValueError("Invalid audio")

            if not np.isfinite(audio).all():
                raise ValueError("Non-finite audio values")

            # Calculate original RMS
            original_rms = float(
                np.sqrt(np.mean(audio.astype(np.float64) ** 2))
            )

            if original_rms < 1e-8:
                raise ValueError("Silent recording")

            # Per-recording RMS normalization
            gain = TARGET_RMS / original_rms
            normalized_audio = audio * gain

            # Extract 20 MFCCs
            mfcc = librosa.feature.mfcc(
                y=normalized_audio,
                sr=sr,
                n_mfcc=20,
                n_fft=512,
                hop_length=256
            )

            centroid = librosa.feature.spectral_centroid(
                y=normalized_audio,
                sr=sr,
                n_fft=512,
                hop_length=256
            )

            bandwidth = librosa.feature.spectral_bandwidth(
                y=normalized_audio,
                sr=sr,
                n_fft=512,
                hop_length=256
            )

            zcr = librosa.feature.zero_crossing_rate(
                normalized_audio,
                frame_length=512,
                hop_length=256
            )

            rms = librosa.feature.rms(
                y=normalized_audio,
                frame_length=512,
                hop_length=256
            )

            row_features = {}

            for i in range(20):
                row_features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
                row_features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

            for name, values in [
                ("centroid", centroid),
                ("bandwidth", bandwidth),
                ("zcr", zcr),
                ("rms", rms)
            ]:
                row_features[f"{name}_mean"] = np.mean(values)
                row_features[f"{name}_std"] = np.std(values)

            # Preserve metadata for analysis
            row_features["recording"] = recording
            row_features["source_database"] = folder.name
            row_features["label"] = label
            row_features["original_rms"] = original_rms
            row_features["normalization_gain"] = gain

            features.append(row_features)

        except Exception as error:
            errors.append(f"{recording}: {error}")

    print("Completed:", folder.name)

df = pd.DataFrame(features)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nPCG V3 FEATURE EXTRACTION COMPLETE")
print("Total processed:", len(df))
print("Total errors:", len(errors))
print("Feature shape:", df.shape)

print("\nNORMALIZATION CHECK")
print("Median normalized RMS:",
      df["rms_mean"].median())

print("\nSOURCE-WISE DISTRIBUTION")
print(pd.crosstab(
    df["source_database"],
    df["label"]
))

print("\nSaved to:", OUTPUT)

if errors:
    print("\nERRORS:")
    for error in errors:
        print(error)