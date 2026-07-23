def train_ransomware_model(X, y):

    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.metrics import roc_curve, auc
    import time
    import numpy as np
    import pandas as pd
    import os
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    import shap

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=30,
        max_depth=15,
        n_jobs=-1,
        random_state=42
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    cm = confusion_matrix(y_test, predictions)

    feature_importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    print("\n" + "-" * 60)
    print("RANSOMWARE DETECTION MODEL RESULTS (UGRansome)")
    print("-" * 60)
    print(f"\nTraining Time: {training_time:.2f} seconds")
    print(f"Accuracy: {acc:.4f}\n")
    print(report)
    print("Confusion Matrix:")
    print(cm)
    print("\nImportant Features:")
    print(feature_importance_df.head(10))
    print("-" * 60)

    os.makedirs("results/metrics", exist_ok=True)

    with open("results/metrics/ransomware_results.txt", "w") as f:

        f.write("RANSOMWARE DETECTION MODEL RESULTS (UGRansome)\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Training Time: {training_time:.2f} seconds\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")

        f.write("Classification Report:\n")
        f.write(report)

        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))

        f.write("\n\nTop 10 Important Features:\n")
        f.write(feature_importance_df.head(10).to_string(index=False))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/ransomware_rf.pkl")



    os.makedirs("results/plots", exist_ok=True)

    # Confusion Matrix
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Ransomware Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("results/plots/ransomware_confusion_matrix.png", dpi=300)
    plt.close()

    # Feature Importance
    plt.figure(figsize=(10,6))
    top_features = feature_importance_df.head(10)

    sns.barplot(
        x='Importance',
        y='Feature',
        data=top_features
    )

    plt.title("Important Features (Ransomware)")
    plt.tight_layout()
    plt.savefig("results/plots/ransomware_feature_importance.png", dpi=300)
    plt.close()

    # ROC Curve
    y_prob = model.predict_proba(X_test)[:,1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1],[0,1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Ransomware Detection")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("results/plots/ransomware_roc_curve.png", dpi=300)
    plt.close()

    # ==========================
    # SHAP EXPLANATIONS
    # ==========================

    print("\nGenerating SHAP explanations for UGRansome...")

    os.makedirs("results/shap", exist_ok=True)

    explainer = shap.TreeExplainer(model)

    # Sample data for faster SHAP
    X_sample = X_test.sample(min(200, len(X_test)), random_state=42)

    shap_values = explainer.shap_values(X_sample)

    # Handle SHAP format
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
        base_value = explainer.expected_value[1]
    else:
        shap_vals = shap_values[:, :, 1]
        base_value = explainer.expected_value[1]

    # Shorten long feature names
    X_sample.columns = [c[:25] for c in X_sample.columns]

    # SHAP Summary Plot
    plt.figure(figsize=(14,10))
    shap.summary_plot(
        shap_vals,
        X_sample,
        max_display=15,
        show=False
    )
    plt.tight_layout()
    plt.savefig(
        "results/shap/ransomware_shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # SHAP Bar Plot
    plt.figure(figsize=(14,10))
    shap.summary_plot(
        shap_vals,
        X_sample,
        plot_type="bar",
        max_display=15,
        show=False
    )
    plt.tight_layout()
    plt.savefig(
        "results/shap/ransomware_shap_bar.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # SHAP Dependence Plot
    top_feature = feature_importance_df.iloc[0]['Feature']

    plt.figure(figsize=(10,6))

    shap.dependence_plot(
        top_feature,
        shap_vals,
        X_sample,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        "results/shap/ransomware_shap_dependence.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # SHAP Force Plot
    sample_index = 0
    shap_single = shap_vals[sample_index]

    force_plot = shap.plots.force(
        base_value,
        shap_single,
        X_sample.iloc[sample_index]
    )

    shap.save_html(
        "results/shap/ransomware_force_plot.html",
        force_plot
    )

    print("SHAP plots saved in results/shap/")
    print("=" * 60)

    return model, feature_importance_df