
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# ECG-GUARD: RANDOM FOREST MODEL TRAINING
# --------------------------------------------------

print("ECG-GUARD MODEL TRAINING")
print("=" * 50)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "mitbih_beats.npz"
MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "results" / "metrics"
FIGURES_DIR = BASE_DIR / "results" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# STEP 1: LOAD DATASET
# --------------------------------------------------

print("\nLoading processed ECG dataset...")

data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]
groups = data["groups"]

print("ECG samples:", X.shape)
print("Labels:", y.shape)
print("Unique records:", len(np.unique(groups)))

# --------------------------------------------------
# STEP 2: RECORD-WISE TRAIN/TEST SPLIT
# --------------------------------------------------

print("\nSplitting dataset by record...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

train_groups = groups[train_indices]
test_groups = groups[test_indices]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training records:", len(np.unique(train_groups)))
print("Testing records:", len(np.unique(test_groups)))

# Confirm there is no record overlap
overlap = set(train_groups) & set(test_groups)

print("Overlapping records:", len(overlap))

if overlap:
    raise RuntimeError("Data leakage detected: records overlap!")

if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
    raise RuntimeError(
        "One class is missing from training or testing. "
        "Try a different random_state."
    )

# --------------------------------------------------
# STEP 3: TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining Random Forest classifier...")

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed.")

# --------------------------------------------------
# STEP 4: PREDICTION
# --------------------------------------------------

print("\nEvaluating model...")

y_pred = model.predict(X_test)

# --------------------------------------------------
# STEP 5: PERFORMANCE METRICS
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
print("ECG-GUARD MODEL PERFORMANCE")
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

model_path = MODEL_DIR / "ecg_guard_rf.pkl"

joblib.dump(model, model_path)

print("\nModel saved:", model_path)

# --------------------------------------------------
# STEP 7: SAVE METRICS
# --------------------------------------------------

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "sensitivity": float(sensitivity),
    "specificity": float(specificity),
    "f1_score": float(f1),
    "confusion_matrix": cm.tolist(),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "training_records": int(len(np.unique(train_groups))),
    "testing_records": int(len(np.unique(test_groups))),
    "overlapping_records": int(len(overlap))
}

metrics_path = METRICS_DIR / "model_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)

# --------------------------------------------------
# STEP 8: SAVE CONFUSION MATRIX FIGURE
# --------------------------------------------------

plt.figure(figsize=(6, 5))

plt.imshow(cm, interpolation="nearest")
plt.title("ECG-Guard Confusion Matrix")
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

figure_path = FIGURES_DIR / "confusion_matrix.png"
plt.savefig(figure_path, dpi=300)
plt.close()

print("\nSaved results:")
print("Model:", model_path)
print("Metrics:", metrics_path)
print("Confusion matrix:", figure_path)

print("\nECG-GUARD TRAINING COMPLETED!")
