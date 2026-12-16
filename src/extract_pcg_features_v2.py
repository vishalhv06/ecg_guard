from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import soundfile as sf

DATASET = Path("data/pcg_raw/training")
OUTPUT = Path("data/processed/pcg_features_v2.csv")

EXPECTED_SR = 2000
features = []
errors = []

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
            audio, sr = sf.read(wav_path, dtype="float32")

            if sr != EXPECTED_SR:
                raise ValueError(f"Unexpected sample rate: {sr}")

            # Convert stereo to mono if necessary
            if audio.ndim == 2:
                audio = np.mean(audio, axis=1)

            if audio.ndim != 1 or len(audio) == 0:
                raise ValueError("Invalid audio signal")

            # MFCC features
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=20,
                n_fft=512,
                hop_length=256
            )

            centroid = librosa.feature.spectral_centroid(
                y=audio, sr=sr, n_fft=512, hop_length=256
            )

            bandwidth = librosa.feature.spectral_bandwidth(
                y=audio, sr=sr, n_fft=512, hop_length=256
            )

            zcr = librosa.feature.zero_crossing_rate(
                audio, frame_length=512, hop_length=256
            )

            rms = librosa.feature.rms(
                y=audio, frame_length=512, hop_length=256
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

            # Preserve source metadata
            row_features["recording"] = recording
            row_features["source_database"] = folder.name
            row_features["label"] = label

            features.append(row_features)

        except Exception as error:
            errors.append(f"{recording}: {error}")

    print(f"Completed: {folder.name}")

df = pd.DataFrame(features)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nPCG V2 FEATURE EXTRACTION COMPLETE")
print("Total processed:", len(df))
print("Total errors:", len(errors))
print("Feature shape:", df.shape)

print("\nSOURCE-WISE DISTRIBUTION")
print(pd.crosstab(df["source_database"], df["label"]))

print("\nSaved to:", OUTPUT)

if errors:
    print("\nERRORS:")
    for error in errors:
        print(error)