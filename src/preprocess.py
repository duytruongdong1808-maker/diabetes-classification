from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ZERO_INVALID_COLS = ['Glucose', 'BloodPressure', 'SkinfoldThickness', 'Insulin', 'BMI']


def replace_zeros_with_nan(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    cleaned_df = df.copy()
    # These clinical measurements cannot be physiologically valid at zero in
    # this dataset, so zero is treated as a missing-value marker before impute.
    cleaned_df[cols] = cleaned_df[cols].replace(0, pd.NA)
    return cleaned_df


def impute_grouped_median(df: pd.DataFrame, target_col: str = 'Outcome') -> pd.DataFrame:
    imputed_df = df.copy()
    feature_cols = [col for col in ZERO_INVALID_COLS if col in imputed_df.columns]

    for col in feature_cols:
        grouped_median = imputed_df.groupby(target_col)[col].transform('median')
        overall_median = imputed_df[col].median()
        imputed_df[col] = imputed_df[col].fillna(grouped_median)
        imputed_df[col] = imputed_df[col].fillna(overall_median)

    return imputed_df


def split_and_scale(
    df: pd.DataFrame,
    target: str = 'Outcome',
    test_size: float = 0.2,
    random_state: int = 42,
):
    features = df.drop(columns=[target])
    labels = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
