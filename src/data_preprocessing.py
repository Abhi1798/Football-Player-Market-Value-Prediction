import pandas as pd


def load_data(file_path: str) -> pd.DataFrame:
    """Load raw player dataset."""
    try:
        return pd.read_csv(file_path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="latin-1")


def clean_target(df: pd.DataFrame, target_col: str = "value") -> pd.DataFrame:
    """Convert currency-formatted target column to integer."""
    df = df.copy()
    df[target_col] = (
        df[target_col]
        .str.replace("$", "", regex=False)
        .str.replace(".", "", regex=False)
        .astype(int)
    )
    return df


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that are not useful for modeling."""
    df = df.copy()
    cols_to_drop = ["player", "club", "marking"]
    existing_cols = [c for c in cols_to_drop if c in df.columns]
    return df.drop(columns=existing_cols)


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns."""
    df = df.copy()
    if "country" in df.columns:
        df = pd.get_dummies(df, columns=["country"], drop_first=True)
    return df


def prepare_features_and_target(
    df: pd.DataFrame, target_col: str = "value"
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare X and y for modeling."""
    df = clean_target(df, target_col=target_col)
    y = df[target_col]
    X = df.drop(columns=[target_col])
    X = drop_unused_columns(X)
    X = encode_categoricals(X)
    return X, y