from __future__ import annotations
from typing import Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(path: str = "bank-additional-full.csv") -> pd.DataFrame:
    """Load the bank marketing dataset.

    Args:
        path: Path to CSV file (semicolon-separated).

    Returns:
        Raw DataFrame.
    """
    df = pd.read_csv(path, sep=";")
    return df


def select_input_columns(
    raw_df: pd.DataFrame,
    target_col: str = "y",
    drop_cols: Optional[list[str]] = None,
) -> list[str]:
    """Return feature columns used for model training.

    Args:
        raw_df: Raw dataset containing features and target.
        target_col: Name of the target column to exclude.
        drop_cols: Columns to drop (leakage, IDs, etc.).
            If None, defaults to ["duration"].

    Returns:
        A list of column names to be used as model features.
    """
    if drop_cols is None:
        drop_cols = ["duration"]

    return [col for col in raw_df.columns if col not in set(drop_cols + [target_col])]


def encode_target(series: pd.Series) -> pd.Series:
    """Encode target variable y: 'yes' -> 1, 'no' -> 0.

    Args:
        series: Target Series with string values.

    Returns:
        Integer-encoded Series.
    """
    return series.map({"yes": 1, "no": 0}).astype(int)


def group_education(df: pd.DataFrame) -> pd.DataFrame:
    """Group education levels into broader categories.

    Args:
        df: DataFrame with 'education' column.

    Returns:
        DataFrame with grouped education column.
    """
    df = df.copy()
    edu_map = {
        "basic.4y": "basic",
        "basic.6y": "basic",
        "basic.9y": "basic",
        "high.school": "high.school",
        "professional.course": "professional.course",
        "university.degree": "university.degree",
        "illiterate": "illiterate",
        "unknown": "unknown",
    }
    df["education"] = df["education"].map(edu_map)
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features for the bank marketing dataset.

    Args:
        df: DataFrame with original columns.

    Returns:
        DataFrame with new engineered features added.
    """
    df = df.copy()

    # pdays_clean інтерпретується разом із was_contacted_before, а саме:
    # pdays_clean замінюємо 999 на 0 для кращої інтерпретації
    df["pdays_clean"] = df["pdays"].replace(999, 0)
    # Чи контактувався клієнт у попередній кампанії
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)

    # Чи були попередні контакти з клієнтом
    df["had_previous_contacts"] = (df["previous"] > 0).astype(int)

    # Логарифм campaign (зменшує вплив outliers)
    df["campaign_log"] = np.log1p(df["campaign"])

    return df


def split_train_val_data(
    raw_df: pd.DataFrame,
    target_col: str = "y",
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split raw data into train and validation subsets.

    Args:
        raw_df: Raw dataset that includes target_col.
        target_col: Name of the target column.
        test_size: Fraction of data for validation.
        random_state: Random seed.
        stratify: If True, stratifies by target.

    Returns:
        A tuple (train_df, val_df).
    """
    stratify_values = raw_df[target_col] if stratify else None
    train_df, val_df = train_test_split(
        raw_df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values,
    )
    return train_df, val_df


def get_feature_types(inputs_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numeric and categorical feature names.

    Args:
        inputs_df: DataFrame containing only feature columns.

    Returns:
        A tuple (numeric_cols, categorical_cols).
    """
    numeric_cols = inputs_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = inputs_df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    return numeric_cols, categorical_cols


def scale_numeric_features(
    train_inputs: pd.DataFrame,
    val_inputs: pd.DataFrame,
    numeric_cols: list[str],
    scaler_numeric: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, Optional[StandardScaler]]:
    """Scale numeric columns with StandardScaler. Binary 0/1 columns are not scaled.

    Args:
        train_inputs: Training features.
        val_inputs: Validation features.
        numeric_cols: Numeric column names.
        scaler_numeric: If True, apply StandardScaler.

    Returns:
        (train_processed, val_processed, scaler).
    """
    train_processed = train_inputs.copy()
    val_processed = val_inputs.copy()

    if not scaler_numeric or not numeric_cols:
        return train_processed, val_processed, None

    def _is_binary_01(series: pd.Series) -> bool:
        uniques = set(series.dropna().unique().tolist())
        return len(uniques) > 0 and uniques.issubset({0, 1, True, False})

    binary_cols = [c for c in numeric_cols if _is_binary_01(train_processed[c])]
    scale_cols = [c for c in numeric_cols if c not in set(binary_cols)]

    if not scale_cols:
        return train_processed, val_processed, None

    # Конвертуємо int стовпці у float перед скейлінгом
    for col in scale_cols:
        train_processed[col] = train_processed[col].astype(float)
        val_processed[col] = val_processed[col].astype(float)

    scaler = StandardScaler().fit(train_processed[scale_cols])
    train_processed.loc[:, scale_cols] = scaler.transform(train_processed[scale_cols])
    val_processed.loc[:, scale_cols] = scaler.transform(val_processed[scale_cols])

    return train_processed, val_processed, scaler


def encode_categorical_features(
    train_inputs: pd.DataFrame,
    val_inputs: pd.DataFrame,
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, OneHotEncoder]:
    """One-hot encode categorical columns.

    Args:
        train_inputs: Training features.
        val_inputs: Validation features.
        categorical_cols: Categorical column names.

    Returns:
        (train_processed, val_processed, encoder).
    """
    train_processed = train_inputs.copy()
    val_processed = val_inputs.copy()

    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(train_processed[categorical_cols])

    encoded_cols = encoder.get_feature_names_out(categorical_cols).tolist()

    train_encoded = pd.DataFrame(
        encoder.transform(train_processed[categorical_cols]),
        columns=encoded_cols,
        index=train_processed.index,
    )
    val_encoded = pd.DataFrame(
        encoder.transform(val_processed[categorical_cols]),
        columns=encoded_cols,
        index=val_processed.index,
    )

    train_processed = pd.concat(
        [train_processed.drop(columns=categorical_cols), train_encoded], axis=1
    )
    val_processed = pd.concat(
        [val_processed.drop(columns=categorical_cols), val_encoded], axis=1
    )

    return train_processed, val_processed, encoder


def preprocess_data(
    raw_df: pd.DataFrame,
    target_col: str = "y",
    drop_cols: Optional[list[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
    scaler_numeric: bool = False,
    group_edu: bool = True,
    add_features: bool = True,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    list[str],
    Optional[StandardScaler],
    OneHotEncoder,
]:
    """Full preprocessing pipeline for the bank marketing dataset.

    Args:
        raw_df: Raw dataset.
        target_col: Target column name.
        drop_cols: Columns to drop. Defaults to ["duration"].
        test_size: Validation fraction.
        random_state: Random seed.
        stratify: Stratified split.
        scaler_numeric: Scale numeric features.
        group_edu: Group education categories.
        add_features: Create engineered features.

    Returns:
        (train_inputs, train_targets, val_inputs, val_targets, input_cols, scaler, encoder).
    """
    df = raw_df.copy()

    # Кодуємо таргет
    df[target_col] = encode_target(df[target_col])

    # Групування освіти (безпечно до split — детерміноване перетворення)
    if group_edu:
        df = group_education(df)

    # --- SPLIT FIRST, потім data-dependent transforms ---
    train_df, val_df = split_train_val_data(
        df,
        target_col=target_col,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    # Feature engineering після split
    if add_features:
        train_df = create_features(train_df)
        val_df = create_features(val_df)

    input_cols = select_input_columns(train_df, target_col=target_col, drop_cols=drop_cols)

    train_inputs = train_df[input_cols].copy()
    val_inputs = val_df[input_cols].copy()
    train_targets = train_df[target_col].copy()
    val_targets = val_df[target_col].copy()

    numeric_cols, categorical_cols = get_feature_types(train_inputs)

    train_inputs, val_inputs, scaler = scale_numeric_features(
        train_inputs,
        val_inputs,
        numeric_cols=numeric_cols,
        scaler_numeric=scaler_numeric,
    )

    train_inputs, val_inputs, encoder = encode_categorical_features(
        train_inputs,
        val_inputs,
        categorical_cols=categorical_cols,
    )

    return (
        train_inputs,
        train_targets,
        val_inputs,
        val_targets,
        input_cols,
        scaler,
        encoder,
    )
