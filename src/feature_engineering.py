from sklearn.feature_selection import VarianceThreshold
import pandas as pd
import numpy as np


def select_features(df, label_column, corr_threshold=0.90):

    y = df[label_column]
    X = df.drop(label_column, axis=1)

    # Keep numeric features only
    X = X.select_dtypes(include=['float64', 'int64'])

    # Remove constant / near-constant features
    selector = VarianceThreshold(threshold=0.01)
    X_var = selector.fit_transform(X)

    selected_features = X.columns[selector.get_support()]
    X_var = pd.DataFrame(X_var, columns=selected_features)

    # Remove highly correlated features
    corr_matrix = X_var.corr().abs()

    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    to_drop = [
        column for column in upper_triangle.columns
        if any(upper_triangle[column] > corr_threshold)
    ]

    X_final = X_var.drop(columns=to_drop)

    return X_final, y