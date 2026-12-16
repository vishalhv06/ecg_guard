from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/processed/pcg_features_v2.csv")
df = pd.read_csv(DATA_PATH)

metadata = ["recording", "source_database", "label"]
features = [c for c in df.columns if c not in metadata]

print("\nPCG DOMAIN SHIFT ANALYSIS")
print("=" * 60)

print("\nCLASS DISTRIBUTION")
print(pd.crosstab(df["source_database"], df["label"]))

for label, name in [(0, "NORMAL"), (1, "ABNORMAL")]:
    subset = df[df["label"] == label]

    means = subset.groupby("source_database")[features].mean()
    overall_mean = subset[features].mean()
    overall_std = subset[features].std().replace(0, float("nan"))

    shift = (
        means.sub(overall_mean)
        .div(overall_std)
        .abs()
        .mean()
        .sort_values(ascending=False)
    )

    print(f"\nTOP 15 FEATURE DIFFERENCES: {name}")
    print(shift.head(15).to_string())

    print("\nFEATURE MEANS BY SOURCE")
    print(means[shift.head(10).index].round(3).to_string())

print("\nANALYSIS COMPLETE")
