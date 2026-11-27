"""Shared helpers for loading the data and model and building prediction inputs."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "house_prices.csv"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "final_model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"
TARGET = "SalePrice"
SEED = 116


def load_features(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Read the dataset and return (X, y) with text columns as categoricals,
    matching the dtypes the model was trained on."""
    df = pd.read_csv(path)
    y = df.pop(TARGET)
    cat_cols = df.select_dtypes(exclude="number").columns
    df[cat_cols] = df[cat_cols].astype("category")
    return df, y


def split(X: pd.DataFrame, y: pd.Series):
    """The same stratified 80/20 split used in training."""
    y_bins = pd.qcut(y, q=10, labels=False)
    stratify = y_bins if y_bins.value_counts().min() >= 2 else None
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=stratify)


def load_model(path: Path = MODEL_PATH):
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {path}. "
            "Run `uv run house-price-prediction` first."
        )
    try:
        return joblib.load(path)
    except (AttributeError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "The saved model is incompatible with the current training code. "
            "Regenerate it with `uv run house-price-prediction`."
        ) from exc


def load_or_train_model(path: Path = MODEL_PATH):
    """Load the saved model, training it first if it does not exist yet."""
    if not path.is_file():
        from house_price_prediction import train

        train.main()
    return load_model(path)


def load_metadata(path: Path = METADATA_PATH) -> dict:
    return json.loads(path.read_text())


def typical_house(X: pd.DataFrame) -> pd.DataFrame:
    """A one-row frame describing a typical house: the median of every numeric
    column and the most common value of every categorical column."""
    row = {}
    for col in X.columns:
        s = X[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            row[col] = pd.Categorical([s.mode().iloc[0]], categories=s.cat.categories)
        else:
            row[col] = [s.median()]
    return pd.DataFrame(row, columns=X.columns)


def build_input(X: pd.DataFrame, **overrides) -> pd.DataFrame:
    """A typical house with the given columns overridden.

    Derived columns are kept consistent: `GrLivArea` follows the floor areas and
    `GarageArea` follows `GarageCars` unless they are given explicitly."""
    unknown = set(overrides) - set(X.columns)
    if unknown:
        raise KeyError(f"Unknown columns: {sorted(unknown)}")

    row = typical_house(X)
    for col, value in overrides.items():
        if isinstance(row[col].dtype, pd.CategoricalDtype):
            row[col] = pd.Categorical([value], categories=row[col].cat.categories)
        else:
            row[col] = [value]

    if "GrLivArea" not in overrides and {"1stFlrSF", "2ndFlrSF"} & set(overrides):
        row["GrLivArea"] = row["1stFlrSF"] + row["2ndFlrSF"] + row["LowQualFinSF"]
    if "GarageArea" not in overrides and "GarageCars" in overrides:
        cars = overrides["GarageCars"]
        same = X.loc[X["GarageCars"] == cars, "GarageArea"]
        row["GarageArea"] = [same.median() if len(same) else 0.0]
    return row
