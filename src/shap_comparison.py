import matplotlib.pyplot as plt
import pandas as pd
import os


def compare_shap_features(ids_features, ransomware_features):

    os.makedirs("results/comparison", exist_ok=True)

    ids_top = ids_features.head(10).copy()
    ids_top["Model"] = "Intrusion Detection"

    ransomware_top = ransomware_features.head(10).copy()
    ransomware_top["Model"] = "Ransomware Detection"

    combined = pd.concat([ids_top, ransomware_top])

    plt.figure(figsize=(12,8))

    for model in combined["Model"].unique():

        subset = combined[combined["Model"] == model]

        plt.barh(
            subset["Feature"],
            subset["Importance"],
            alpha=0.6,
            label=model
        )

    plt.xlabel("Feature Importance")
    plt.title("Top Features Comparison: IDS vs Ransomware")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "results/comparison/feature_importance_comparison.png",
        dpi=300
    )

    plt.close()