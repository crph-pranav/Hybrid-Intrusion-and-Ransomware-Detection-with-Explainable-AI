import os

from src.data_loader import (
    load_cic_ids_data,
    load_cic_ids_2018_data,
    load_ton_iot_data,
    load_ransomware_data
)

from src.preprocessing import clean_dataset
from src.feature_engineering import select_features

from src.intrusion_model import train_intrusion_model
from src.cross_dataset_test import test_on_cross_dataset, test_on_cic2018
from src.ransomware_model import train_ransomware_model
from src.shap_comparison import compare_shap_features


if __name__ == "__main__":

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # ============================================================
    # 1️⃣ INTRUSION DETECTION (CIC-IDS)
    # ============================================================

    cic_path = os.path.join(BASE_DIR, "data", "raw", "CIC_IDS")

    print("Loading CIC-IDS dataset...")
    df_cic = load_cic_ids_data(cic_path)

    print("Preprocessing CIC dataset...")
    df_cic = clean_dataset(df_cic, "Label")

    # Convert Label to binary
    df_cic['Label'] = df_cic['Label'].apply(
        lambda x: 0 if x == "BENIGN" else 1
    )

    print("Selecting features for CIC...")
    X_cic, y_cic = select_features(df_cic, "Label")

    print("Training intrusion model...")
    intrusion_model, ids_features = train_intrusion_model(X_cic, y_cic)

    # ============================================================
    # 2️⃣ RANSOMWARE DETECTION (UGRansome)
    # ============================================================

    ransom_path = os.path.join(
        BASE_DIR,
        "data",
        "raw",
        "UGRANSOME",
        "final(2).csv"
    )

    print("\nLoading Ransomware dataset...")
    df_ransom = load_ransomware_data(ransom_path)

    print("Preprocessing Ransomware dataset...")
    df_ransom = clean_dataset(df_ransom, "Prediction")

    # Convert to binary: A = 1, S & SS = 0
    df_ransom['Prediction'] = df_ransom['Prediction'].apply(
        lambda x: 1 if x == "A" else 0
    )

    # Drop non-useful categorical columns
    df_ransom = df_ransom.drop(columns=[
        'Time',
        'IPaddress',
        'SeddAddress',
        'ExpAddress',
        'Family',
        'Protcol',
        'Flag'
    ], errors='ignore')

    print("Selecting features for Ransomware...")
    X_ransom, y_ransom = select_features(df_ransom, "Prediction")

    print("Training ransomware detection model...")
    ransomware_model, ransomware_features = train_ransomware_model(
        X_ransom,
        y_ransom
    )

    #SHAP Comparison
    compare_shap_features(ids_features, ransomware_features)

    # ============================================================
    # 3️⃣ CROSS-DATASET TESTING (CIC-IDS2018)
    # ============================================================

    cic2018_path = os.path.join(
        BASE_DIR,
        "data",
        "raw",
        "CIC_IDS_2018",
        "cic2018.csv"
    )

    print("\nLoading CIC-IDS2018 dataset...")

    df_cic2018 = load_cic_ids_2018_data(cic2018_path)

    test_on_cic2018(
        intrusion_model,
        X_cic.columns,
        df_cic2018
    )

    # ============================================================
    # 4️⃣ CROSS-DATASET TESTING (ToN-IoT)
    # ============================================================

    ton_path = os.path.join(
        BASE_DIR,
        "data",
        "raw",
        "TON_IOT",
        "train_test_network.csv"
    )

    print("\nLoading ToN-IoT dataset...")
    df_ton = load_ton_iot_data(ton_path)

    print("Testing on cross-dataset (ToN-IoT)...")
    test_on_cross_dataset(intrusion_model, X_cic.columns, df_ton)



