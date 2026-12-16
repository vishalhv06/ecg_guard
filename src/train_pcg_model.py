
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

DATA_PATH = Path("data/processed/pcg_features.csv")
MODEL_PATH = Path("models/ecg_guard_pcg_rf.pkl")
METRICS_PATH = Path("results/metrics/pcg_model_metrics.json")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["recording", "label"])
y = df["label"]

# Stratified split preserves the class proportions.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("PCG MODEL TRAINING")
print("-" * 40)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training normal:", (y_train == 0).sum())
print("Training abnormal:", (y_train == 1).sum())

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
sensitivity = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

cm = confusion_matrix(y_test, predictions, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0

print("\nPCG MODEL PERFORMANCE")
print("-" * 40)
print(f"Accuracy:     {accuracy:.4f}")
print(f"Precision:    {precision:.4f}")
print(f"Sensitivity:  {sensitivity:.4f}")
print(f"Specificity:  {specificity:.4f}")
print(f"F1 Score:     {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "sensitivity": sensitivity,
    "specificity": specificity,
    "f1_score": f1,
    "confusion_matrix": cm.tolist(),
    "training_samples": len(X_train),
    "testing_samples": len(X_test)
}

with open(METRICS_PATH, "w") as file:
    json.dump(metrics, file, indent=4)

print("\nModel saved:", MODEL_PATH)
print("Metrics saved:", METRICS_PATH)
