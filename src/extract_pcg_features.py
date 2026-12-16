
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import soundfile as sf

DATASET = Path("data/pcg_raw/training")
OUTPUT = Path("data/processed/pcg_features.csv")

features = []

for folder in sorted(DATASET.glob("training-*")):
    label_file = folder / "REFERENCE.csv"

    labels = pd.read_csv(
        label_file,
        header=None,
        names=["recording", "label"]
    )

    for _, row in labels.iterrows():
        recording = row["recording"]
        label = 0 if row["label"] == -1 else 1

        wav_path = folder / f"{recording}.wav"

        try:
            audio, sr = sf.read(wav_path, dtype="float32")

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

            row_features["recording"] = recording
            row_features["label"] = label

            features.append(row_features)

        except Exception as error:
            print(f"Error processing {recording}: {error}")

    print(f"Completed folder: {folder.name}")

df = pd.DataFrame(features)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nPCG FEATURE EXTRACTION COMPLETE")
print("Total processed:", len(df))
print("Normal:", (df["label"] == 0).sum())
print("Abnormal:", (df["label"] == 1).sum())
print("Feature shape:", df.shape)
print("Saved to:", OUTPUT)

