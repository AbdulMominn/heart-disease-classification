import numpy as np
import pandas as pd
from pathlib import Path

def process_data(base_path = "../../heart+disease", save_dir = ".."):
    print("Starting heart disease data processing pipeline...\n")

    # -------------------------------
    # Define column names and file list
    # -------------------------------
    columns = [
        "age", "sex", "chest_pain", "rest_bp", "s_cholesterol", "fbs",
        "rest_ecg", "max_hr", "exang", "st_depression", "st_slope",
        "#_major_vessels", "thalassemia", "target"
    ]

    files = [
        "processed.cleveland.data",
        "processed.hungarian.data",
        "reprocessed.hungarian.data",
        "processed.va.data",
        "processed.switzerland.data"
    ]

    # -------------------------------
    # Load and combine all datasets
    # -------------------------------
    frames = []

    for f in files:
        path = Path(base_path) / f
        if path.exists():
            df = pd.read_csv(path, header=None, names=columns, na_values=['?', '-9'],
                             sep=r"[,|\s]+", engine="python")
            print(f"Loaded {f} with {df.shape[0]} rows")
            frames.append(df)
        else:
            print(f"File not found: {f}")

    df = pd.concat(frames, ignore_index=True)
    print("\nCombined dataset shape:", df.shape)

    # -------------------------------
    # Save the initial data
    # -------------------------------
    df.to_csv(Path(save_dir) / "heart_disease_processed_combined.csv", index=False)
    print("Saved file as: heart_disease_processed_combined.csv")

    # -------------------------------
    # Remove duplicates
    # -------------------------------
    before = df.shape[0]
    df = df.drop_duplicates()
    print(f"Removed {before - df.shape[0]} duplicate rows — now {df.shape[0]} remain")

    # -------------------------------
    # Remove the outliers
    # -------------------------------
    print("\nReplacing outliers with NaN...")

    df_cleaned = df.copy()

    # Replace lower outliers with NaN
    for col in ['rest_bp']:
        Q1 = df_cleaned[col].quantile(0.25)
        IQR = df_cleaned[col].quantile(0.75) - Q1
        lower_bound = Q1 - 1.5 * IQR
        df_cleaned.loc[df_cleaned[col] < lower_bound, col] = np.nan

    # Replace lower and upper outliers with NaN
    for col in ['max_hr', 'st_depression', 'age', 's_cholesterol']:
        Q1 = df_cleaned[col].quantile(0.25)
        Q3 = df_cleaned[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df_cleaned.loc[(df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound), col] = np.nan

    # -------------------------------
    # Manage the NaNs
    # -------------------------------
    print("\nChecking rows with >70% NaN values...")

    # check how many rows have more than 70% nan
    nan_per_row = df_cleaned.isna().sum(axis=1)

    # Find rows with more than 70% NaN
    threshold = 0.7 * df_cleaned.shape[1]  # 0.7 * 14 ≈ 9.8
    rows_to_drop = df_cleaned[nan_per_row > threshold]

    print(f"Rows with >70% NaN: {rows_to_drop.shape[0]}")

    # drop them
    df_cleaned = df_cleaned.drop(rows_to_drop.index)
    print("Shape after dropping rows with >70% NaN:", df_cleaned.shape)

    # Drop rows where target is missing
    df_cleaned = df_cleaned.dropna(subset=['target'])
    print("\nDropped rows with missing target variable.")

    # -------------------------------
    # Shaffle so the data will be evenly distributed
    # -------------------------------
    print("Shuffling datasets...")

    df_cleaned = df_cleaned.sample(frac=1, random_state=42).reset_index(drop=True)

    # -------------------------------
    # Save Processed data
    # -------------------------------
    df_cleaned.to_csv(Path(save_dir) / "heart_disease_cleaned.csv", index=False)
    print("Saved: heart_disease_cleaned.csv")

    print("\nSaved:")
    print(" - heart_disease_cleaned.csv")

    print("\nProcessing complete.")
    return df_cleaned