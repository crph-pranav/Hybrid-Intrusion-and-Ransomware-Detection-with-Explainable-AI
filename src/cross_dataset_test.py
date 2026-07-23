from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def test_on_cross_dataset(model, X_train_columns, ton_df):

    # Use correct label column
    if 'label' not in ton_df.columns:
        raise ValueError("ToN-IoT dataset does not contain 'label' column.")

    y_test = ton_df['label']

    # Drop label + type columns
    X_test = ton_df.drop(columns=['label', 'type'], errors='ignore')

    # Keep numeric columns only
    X_test = X_test.select_dtypes(include=['float64', 'int64'])

    # Align features with CIC training columns
    X_test = X_test.reindex(columns=X_train_columns, fill_value=0)

    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    cm = confusion_matrix(y_test, predictions)

    print("\n" + "-" * 60)
    print("2. CROSS-DATASET GENERALIZATION RESULTS (ToN-IoT)")
    print("-" * 60)
    print(f"\nAccuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(report)
    print("Confusion Matrix:")
    print(np.array(cm))
    print("-" * 60)

    os.makedirs("results/metrics", exist_ok=True)

    with open("results/metrics/cross_dataset_results.txt", "w") as f:
        f.write("CROSS-DATASET GENERALIZATION RESULTS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))

    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Cross Dataset Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    os.makedirs("results/plots", exist_ok=True)
    plt.savefig("results/plots/cross_dataset_confusion_matrix.png")
    plt.close()

    print("\nToN-IoT cross dataset testing completed.\n")
    print("=" * 60)

def test_on_cic2018(model, X_train_columns, cic2018_df):

    from src.preprocessing import clean_dataset

    print("Preprocessing CIC-IDS2018 dataset...")

    # Apply same preprocessing
    cic2018_df = clean_dataset(cic2018_df, "Label")

    # Convert label to binary
    cic2018_df["Label"] = cic2018_df["Label"].apply(
        lambda x: 0 if x == "BENIGN" else 1
    )

    y_test = cic2018_df["Label"]

    # Remove label column
    X_test = cic2018_df.drop(columns=["Label"], errors="ignore")

    # Keep only numeric columns
    X_test = X_test.select_dtypes(include=["float64", "int64"])

    # Align features with training dataset
    X_test = X_test.reindex(columns=X_train_columns, fill_value=0)

    print("Testing on cross-dataset (CIC-IDS2018)...")

    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    cm = confusion_matrix(y_test, predictions)

    print("\n" + "-" * 60)
    print("1. CROSS-DATASET GENERALIZATION RESULTS (CIC-IDS2018)")
    print("-" * 60)
    print(f"\nAccuracy: {acc:.4f}\n")
    print(report)
    print("Confusion Matrix:")
    print(np.array(cm))
    print("-" * 60)


    os.makedirs("results/metrics", exist_ok=True)

    with open("results/metrics/cross_dataset_cic2018.txt", "w") as f:
        f.write("CROSS DATASET RESULTS (CIC-IDS2018)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Cross Dataset Confusion Matrix (CIC-IDS2018)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    os.makedirs("results/plots", exist_ok=True)

    plt.savefig("results/plots/cross_dataset_cic2018.png")
    plt.close()

    print("\nCIC-IDS2018 cross dataset testing completed.\n")
    print("=" * 60)