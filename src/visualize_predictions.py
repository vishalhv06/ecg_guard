
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix

# --------------------------------------------------
# ECG-GUARD: VISUALIZE MODEL PREDICTIONS
# --------------------------------------------------

print("ECG-GUARD PREDICTION VISUALIZATION")
print("=" * 50)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "mitbih_beats.npz"
MODEL_PATH = BASE_DIR / "models" / "ecg_guard_rf.pkl"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# STEP 1: LOAD DATA AND MODEL
# --------------------------------------------------

print("\nLoading dataset and trained model...")

data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]
groups = data["groups"]

model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# STEP 2: RECREATE THE ORIGINAL TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_test = X[test_indices]
y_test = y[test_indices]

print("Test samples:", len(X_test))

# --------------------------------------------------
# STEP 3: GENERATE PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

# --------------------------------------------------
# STEP 4: IDENTIFY FOUR CLASSIFICATION CATEGORIES
# --------------------------------------------------

categories = [
    {
        "name": "Correct Normal",
        "mask": (y_test == 0) & (y_pred == 0)
    },
    {
        "name": "Correct PVC",
        "mask": (y_test == 1) & (y_pred == 1)
    },
    {
        "name": "Normal predicted as PVC",
        "mask": (y_test == 0) & (y_pred == 1)
    },
    {
        "name": "PVC predicted as Normal",
        "mask": (y_test == 1) & (y_pred == 0)
    }
]

# --------------------------------------------------
# STEP 5: PLOT EXAMPLE ECG BEATS
# --------------------------------------------------

fig, axes = plt.subplots(
    4, 2,
    figsize=(14, 12)
)

for row, category in enumerate(categories):

    indices = np.where(category["mask"])[0]

    print(f"{category['name']}: {len(indices)} beats")

    # Display up to two examples
    selected = indices[:2]

    for col in range(2):

        ax = axes[row, col]

        if col >= len(selected):
            ax.text(
                0.5, 0.5,
                "No example available",
                ha="center",
                va="center"
            )
            ax.axis("off")
            continue

        idx = selected[col]

        beat = X_test[idx]
        actual = int(y_test[idx])
        predicted = int(y_pred[idx])

        time_ms = np.arange(len(beat)) / 360 * 1000

        ax.plot(time_ms, beat, linewidth=1.2)

        # Annotation location: 72 samples before R peak
        ax.axvline(
            x=72 / 360 * 1000,
            linestyle="--",
            label="Annotation point"
        )

        ax.set_title(
            f"{category['name']} | Actual: {actual}, Predicted: {predicted}"
        )

        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude (mV)")
        ax.grid(True)
        ax.legend()

plt.suptitle(
    "ECG-Guard: Actual vs Predicted Heartbeat Classification",
    fontsize=15
)

plt.tight_layout()

# Save figure
output_path = OUTPUT_DIR / "prediction_analysis.png"

plt.savefig(output_path, dpi=300)
plt.show()

print("\nVisualization saved:")
print(output_path)

print("\nPrediction visualization completed!")
