import os
import pandas as pd


def load_cic_ids_data(folder_path):

    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    dfs = []
    files_loaded = []

    for file in os.listdir(folder_path):
        if file.endswith(".parquet"):
            file_path = os.path.join(folder_path, file)
            print(f"Loading file: {file}")
            df = pd.read_parquet(file_path)
            dfs.append(df)
            files_loaded.append(file)

    if not dfs:
        raise ValueError("No parquet files found in the folder.")

    final_df = pd.concat(dfs, ignore_index=True)

    print(f"\nTotal files loaded: {len(files_loaded)}")
    print(f"Final dataset shape: {final_df.shape}")

    return final_df

def load_ton_iot_data(file_path):
    import pandas as pd
    df = pd.read_csv(file_path)
    print(f"ToN-IoT dataset shape: {df.shape}")
    return df

def load_ransomware_data(file_path):
    import pandas as pd
    df = pd.read_csv(file_path)
    print(f"UGRansome dataset shape: {df.shape}")
    return df

def load_cic_ids_2018_data(file_path):

    import pandas as pd

    df = pd.read_csv(file_path)

    print(f"CIC-IDS2018 dataset shape: {df.shape}")

    return df