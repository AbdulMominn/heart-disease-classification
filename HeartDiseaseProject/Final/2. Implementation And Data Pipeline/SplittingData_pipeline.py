from sklearn.model_selection import train_test_split
from pathlib import Path
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.utils import resample

def split_data(base_path = "..",
               target_var = "target",
               features = ["age", "sex", "chest_pain", "rest_bp", "s_cholesterol", "fbs",
                        "rest_ecg", "max_hr", "exang", "st_depression", "st_slope",
                        "#_major_vessels", "thalassemia"],
               test_size = 0.2,
               random_state = 42,
               females_upscaled = True,
               one_hot_encoding=False
               ):
    print("Starting heart disease data splitting pipeline...\n")

    # -------------------------------
    # Load the cleaned dataset
    # -------------------------------
    file_path = Path(base_path) / "heart_disease_cleaned.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path)

    # -------------------------------
    # Separate features and target
    # -------------------------------
    X = df[features]
    y = df[target_var]

    # -------------------------------
    # Separate features and target
    # -------------------------------
    # Perform stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # preserves target class distribution
    )

    # -------------------------------
    # Fill the NaNs
    # -------------------------------
    # Fill numeric columns with mean
    print("\nFilling missing values...")

    numeric_cols = ['age', 'rest_bp', 's_cholesterol', 'max_hr', 'st_depression', 'st_slope']
    numeric_imputer = SimpleImputer(strategy='mean')

    # Fit numeric imputer on training data
    X_train[numeric_cols] = numeric_imputer.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = numeric_imputer.transform(X_test[numeric_cols])

    # Fill categorical columns with mode
    categorical_cols = ['sex', 'chest_pain', 'fbs', 'rest_ecg', 'exang', '#_major_vessels', 'thalassemia']
    categorical_imputer = SimpleImputer(strategy='most_frequent')

    # Fit categorical imputer on training data
    X_train[categorical_cols] = categorical_imputer.fit_transform(X_train[categorical_cols])
    X_test[categorical_cols] = categorical_imputer.transform(X_test[categorical_cols])

    print("\nMissing values handled.")

    # -------------------------------
    # Make sure the columns are the right type
    # -------------------------------
    print("Converting columns to correct data types...")

    # Categorical columns as int
    categorical_cols = ['sex', 'chest_pain', 'fbs', 'rest_ecg', 'exang', '#_major_vessels', 'thalassemia']
    X_train[categorical_cols] = X_train[categorical_cols].astype(int)
    X_test[categorical_cols] = X_test[categorical_cols].astype(int)

    # Numeric columns as float
    numeric_cols = ['age', 'rest_bp', 's_cholesterol', 'max_hr', 'st_depression', 'st_slope']
    X_train[numeric_cols] = X_train[numeric_cols].astype(float)
    X_test[numeric_cols] = X_test[numeric_cols].astype(float)

    # Target as int
    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    # -------------------------------
    # Upscale females (only on training set)
    # -------------------------------
    if females_upscaled:
        print("\nUpsampling female samples in training set to balance dataset...")

        # Combine X_train and y_train temporarily
        train_data = X_train.copy()
        train_data['target'] = y_train

        # Separate male and female samples
        df_female = train_data[train_data['sex'] == 0]
        df_male = train_data[train_data['sex'] == 1]

        # Upsample females to match the number of males
        df_female_upsampled = resample(
            df_female,
            replace=True,
            n_samples=len(df_male),
            random_state=random_state
        )

        # Combine back
        train_upsampled = pd.concat([df_male, df_female_upsampled])

        # Shuffle the training set
        train_upsampled = train_upsampled.sample(frac=1, random_state=random_state).reset_index(drop=True)

        # Separate X_train and y_train again
        X_train = train_upsampled.drop(columns=['target'])
        y_train = train_upsampled['target']

        print(f"After upsampling, training set shape: {X_train.shape}")
        print(f"Target distribution in training set:\n{y_train.value_counts(normalize=True)}")

    # -------------------------------
    # One-hot encoding
    # -------------------------------
    if one_hot_encoding:
        X_train = pd.get_dummies(X_train, columns=categorical_cols, drop_first=False)
        X_test = pd.get_dummies(X_test, columns=categorical_cols, drop_first=False)

        # Align columns in case some categories are missing in test
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

        print("\nOne-hot encoding applied.")

    # -------------------------------
    # Return the data
    # -------------------------------

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Target distribution in train:\n{y_train.value_counts(normalize=True)}")
    print(f"Target distribution in test:\n{y_test.value_counts(normalize=True)}")

    return X_train, X_test, y_train, y_test