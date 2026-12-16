from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

DATASET = Path("data/pcg_raw/training")
results = []

print("Starting PCG audio quality analysis...")

for folder in sorted(DATASET.glob("training-*")):
    labels = pd.read_csv(
        folder / "REFERENCE.csv",
        header=None,
        names=["recording", "label"]
    )

    for _, row in labels.iterrows():
        wav_path = folder / f"{row['recording']}.wav"

        try:
            audio, sr = sf.read(wav_path, dtype="float32")

            if audio.ndim == 2:
                audio = audio.mean(axis=1)

            results.append({
                "source": folder.name,
                "label": int(row["label"]),
                "sample_rate": sr,
                "duration": len(audio) / sr,
                "rms": float(np.sqrt(np.mean(audio ** 2))),
                "peak": float(np.max(np.abs(audio))),
                "near_silence": float(np.mean(np.abs(audio) < 1e-6)),
                "clipping": float(np.mean(np.abs(audio) >= 0.999))
            })

        except Exception as error:
            print(f"Error: {wav_path}: {error}")

    print("Completed:", folder.name)

df = pd.DataFrame(results)

print("\nPCG RAW AUDIO QUALITY ANALYSIS")
print("=" * 60)

print("\nRECORDING COUNTS")
print(df.groupby("source").size())

print("\nSIGNAL STATISTICS BY SOURCE AND CLASS")

columns = [
    "sample_rate", "duration", "rms",
    "peak", "near_silence", "clipping"
]

print(
    df.groupby(["source", "label"])[columns]
    .median()
    .round(5)
    .to_string()
)

print("\nTOTAL RECORDINGS:", len(df))
print("ANALYSIS COMPLETE")
