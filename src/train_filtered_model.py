
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# ECG-GUARD: FILTERED RANDOM FOREST MODEL
# --------------------------------------------------

print("ECG-GUARD FILTERED MODEL TRAINING")
print("=" * 50)

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "data" / "processed" / "mitbih_beats.npz"
FILTERED_PATH = BASE_DIR / "data" / "processed" / "mitbih_beats_filtered.npz"

MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "results" / "metrics"
FIGURES_DIR = BASE_DIR / "results" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# STEP 1: LOAD DATASETS
# --------------------------------------------------

print("\nLoading original and filtered datasets...")

raw = np.load(RAW_PATH)
filtered = np.load(FILTERED_PATH)

X_raw = raw["X"]
y_raw = raw["y"]
groups_raw = raw["groups"]

X = filtered["X"]
y = filtered["y"]
groups = filtered["groups"]

print("Original dataset:", X_raw.shape)
print("Filtered dataset:", X.shape)

# --------------------------------------------------
# STEP 2: CREATE COMMON RECORD-WISE SPLIT
# --------------------------------------------------

print("\nCreating common record-wise train/test split...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

raw_train_idx, raw_test_idx = next(
    splitter.split(X_raw, y_raw, groups_raw)
)

train_records = set(groups_raw[raw_train_idx])
test_records = set(groups_raw[raw_test_idx])

# Apply the original record split to filtered data
train_mask = np.isin(groups, list(train_records))
test_mask = np.isin(groups, list(test_records))

X_train = X[train_mask]
y_train = y[train_mask]

X_test = X[test_mask]
y_test = y[test_mask]

filtered_train_records = set(groups[train_mask])
filtered_test_records = set(groups[test_mask])

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training records:", len(filtered_train_records))
print("Testing records:", len(filtered_test_records))

overlap = filtered_train_records & filtered_test_records

print("Overlapping records:", len(overlap))

if overlap:
    raise RuntimeError("Record overlap detected!")

if len(X_train) == 0 or len(X_test) == 0:
    raise RuntimeError("Training or testing dataset is empty.")

if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
    raise RuntimeError("Both classes must be present in train and test.")

# --------------------------------------------------
# STEP 3: TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining filtered Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed.")

# --------------------------------------------------
# STEP 4: PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

# --------------------------------------------------
# STEP 5: EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, pos_label=1, zero_division=0
)

sensitivity = recall_score(
    y_test, y_pred, pos_label=1, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, pos_label=1, zero_division=0
)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0

print("\n" + "=" * 50)
print("FILTERED MODEL PERFORMANCE")
print("=" * 50)

print(f"Accuracy:     {accuracy:.4f}")
print(f"Precision:    {precision:.4f}")
print(f"Sensitivity:  {sensitivity:.4f}")
print(f"Specificity:  {specificity:.4f}")
print(f"F1 Score:     {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "PVC"],
        zero_division=0
    )
)

# --------------------------------------------------
# STEP 6: SAVE MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "ecg_guard_rf_filtered.pkl"

joblib.dump(model, model_path)

print("\nFiltered model saved:", model_path)

# --------------------------------------------------
# STEP 7: SAVE METRICS
# --------------------------------------------------

metrics = {
    "model": "Random Forest - Filtered ECG",
    "accuracy": float(accuracy),
    "precision": float(precision),
    "sensitivity": float(sensitivity),
    "specificity": float(specificity),
    "f1_score": float(f1),
    "confusion_matrix": cm.tolist(),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "training_records": len(filtered_train_records),
    "testing_records": len(filtered_test_records),
    "overlapping_records": len(overlap)
}

metrics_path = METRICS_DIR / "filtered_model_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)

# --------------------------------------------------
# STEP 8: SAVE CONFUSION MATRIX
# --------------------------------------------------

plt.figure(figsize=(6, 5))

plt.imshow(cm, interpolation="nearest")
plt.title("ECG-Guard Filtered Model Confusion Matrix")
plt.colorbar()

plt.xticks([0, 1], ["Normal", "PVC"])
plt.yticks([0, 1], ["Normal", "PVC"])

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black"
        )

plt.tight_layout()

figure_path = FIGURES_DIR / "filtered_confusion_matrix.png"

plt.savefig(figure_path, dpi=300)
plt.close()

print("\nSaved results:")
print("Model:", model_path)
print("Metrics:", metrics_path)
print("Confusion matrix:", figure_path)

print("\nFILTERED MODEL TRAINING COMPLETED!")
