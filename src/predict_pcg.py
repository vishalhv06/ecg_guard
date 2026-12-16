
from pathlib import Path
import sys
import joblib
import numpy as np
import librosa
import soundfile as sf
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "ecg_guard_pcg_rf.pkl"

def extract_features(wav_path):
    audio, sr = sf.read(wav_path, dtype="float32")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("Invalid or empty audio recording")

    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=20,
        n_fft=512, hop_length=256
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

    features = {}

    for i in range(20):
        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    for name, values in [
        ("centroid", centroid),
        ("bandwidth", bandwidth),
        ("zcr", zcr),
        ("rms", rms)
    ]:
        features[f"{name}_mean"] = np.mean(values)
        features[f"{name}_std"] = np.std(values)

    return pd.DataFrame([features])


if len(sys.argv) != 2:
    print("Usage: python predict_pcg.py path_to_audio.wav")
    sys.exit(1)

wav_path = Path(sys.argv[1])

model = joblib.load(MODEL_PATH)
X = extract_features(wav_path)

prediction = model.predict(X)[0]
probabilities = model.predict_proba(X)[0]

print("\nECG-GUARD PCG PREDICTION")
print("-" * 35)
print("Recording:", wav_path.name)
print("Classification:",
      "Abnormal" if prediction == 1 else "Normal")
print(f"Normal model score: {probabilities[0]:.2%}")
print(f"Abnormal model score: {probabilities[1]:.2%}")
