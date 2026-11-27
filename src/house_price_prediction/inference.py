"""Shared helpers for loading the data and model and building prediction inputs."""

import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

# The project root holds data/ and model/. It defaults to the source checkout;
# set HPP_PROJECT_ROOT to point elsewhere (the Streamlit app sets it to its own
# folder so it works however the package was installed).
PROJECT_ROOT = Path(os.environ.get("HPP_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
DATA_PATH = PROJECT_ROOT / "data" / "house_prices.csv"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "final_model.joblib"
FINGERPRINT_PATH = MODEL_DIR / "final_model.fingerprint"
METADATA_PATH = MODEL_DIR / "metadata.json"
TARGET = "SalePrice"
SEED = 116

GARAGE_CATEGORIES = ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]
BASEMENT_CATEGORIES = ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]


def load_features(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Read the dataset and return (X, y) with text columns as categoricals,
    matching the dtypes the model was trained on."""
    df = pd.read_csv(path)
    y = df.pop(TARGET)
    cat_cols = df.select_dtypes(exclude="number").columns
    df[cat_cols] = df[cat_cols].astype("category")
    return df, y


def split(X: pd.DataFrame, y: pd.Series):
    """The stratified 80/20 train/test split used in training."""
    y_bins = pd.qcut(y, q=10, labels=False)
    stratify = y_bins if y_bins.value_counts().min() >= 2 else None
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=stratify)


# ---------------------------------------------------------------- model files
def model_fingerprint() -> str:
    """Identifies what a saved model was built from: the training code, the
    recorded metadata (model choice and hyperparameters) and the sklearn
    version. A saved model with a different fingerprint is stale."""
    h = hashlib.sha256()
    h.update((Path(__file__).parent / "train.py").read_bytes())
    meta = load_metadata()
    h.update(json.dumps([meta["model"], meta["best_params"]], sort_keys=True).encode())
    h.update(sklearn.__version__.encode())
    return h.hexdigest()


def write_fingerprint() -> None:
    FINGERPRINT_PATH.write_text(model_fingerprint())


def model_is_current() -> bool:
    return (MODEL_PATH.is_file() and FINGERPRINT_PATH.is_file()
            and FINGERPRINT_PATH.read_text().strip() == model_fingerprint())


def load_model(path: Path = MODEL_PATH):
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {path}. "
            "Run `uv run house-price-prediction` first."
        )
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the saved model ({exc}). "
            "Regenerate it with `uv run house-price-prediction`."
        ) from exc


def load_or_train_model():
    """Load the saved model, refitting it first if it is missing or stale.

    Refitting uses the model choice and hyperparameters recorded in
    `model/metadata.json`, so it takes seconds and never rewrites that file."""
    if not model_is_current():
        from house_price_prediction.train import fit_final_model

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(fit_final_model(load_metadata()), MODEL_PATH)
        write_fingerprint()
    return load_model(MODEL_PATH)


def load_metadata(path: Path | None = None) -> dict:
    return json.loads((path or METADATA_PATH).read_text())


# ---------------------------------------------------------------- app inputs
def _most_common(s: pd.Series, dropna: bool):
    mode = s.mode(dropna=dropna)
    return mode.iloc[0] if len(mode) else np.nan


def typical_house(X: pd.DataFrame) -> pd.DataFrame:
    """A one-row frame describing a typical house: the median of every numeric
    column and the most common value of every categorical column, where
    "missing" counts as a value (most houses have no pool, so PoolQC is NaN)."""
    row = {}
    for col in X.columns:
        s = X[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            row[col] = pd.Categorical([_most_common(s, dropna=False)], categories=s.cat.categories)
        else:
            row[col] = [s.median()]
    return pd.DataFrame(row, columns=X.columns)


def _set(row: pd.DataFrame, col: str, value) -> None:
    if isinstance(row[col].dtype, pd.CategoricalDtype):
        row[col] = pd.Categorical([value], categories=row[col].cat.categories)
    else:
        row[col] = [value]


def _fill_if_missing(row: pd.DataFrame, X: pd.DataFrame, col: str) -> None:
    if pd.isna(row[col].iloc[0]):
        _set(row, col, _most_common(X[col], dropna=True))


def build_input(X: pd.DataFrame, **overrides) -> pd.DataFrame:
    """A typical house with the given columns overridden.

    Columns that describe the same thing are kept consistent with the
    overrides, unless they are overridden explicitly too:
    floor areas -> GrLivArea; GarageCars -> garage area, type, finish, quality
    and year; Fireplaces -> FireplaceQu; TotalBsmtSF -> basement areas, baths
    and quality; YearBuilt -> YearRemodAdd, GarageYrBlt and YrSold."""
    unknown = set(overrides) - set(X.columns)
    if unknown:
        raise KeyError(f"Unknown columns: {sorted(unknown)}")

    row = typical_house(X)
    for col, value in overrides.items():
        _set(row, col, value)

    def given(col: str) -> bool:
        return col in overrides

    def val(col: str):
        return row[col].iloc[0]

    if not given("GrLivArea") and (given("1stFlrSF") or given("2ndFlrSF")):
        _set(row, "GrLivArea", val("1stFlrSF") + val("2ndFlrSF") + val("LowQualFinSF"))

    if given("YearBuilt"):
        if not given("YearRemodAdd"):
            _set(row, "YearRemodAdd", max(val("YearRemodAdd"), val("YearBuilt")))
        if not given("GarageYrBlt"):
            _set(row, "GarageYrBlt", val("YearBuilt"))
    if not given("YrSold"):
        _set(row, "YrSold", max(val("YrSold"), val("YearBuilt"), val("YearRemodAdd")))

    if given("GarageCars"):
        cars = val("GarageCars")
        if cars == 0:
            for col in GARAGE_CATEGORIES + ["GarageYrBlt"]:
                if not given(col):
                    _set(row, col, np.nan)
            if not given("GarageArea"):
                _set(row, "GarageArea", 0)
        else:
            for col in GARAGE_CATEGORIES:
                if not given(col):
                    _fill_if_missing(row, X, col)
            if pd.isna(val("GarageYrBlt")) and not given("GarageYrBlt"):
                _set(row, "GarageYrBlt", val("YearBuilt"))
            if not given("GarageArea"):
                same = X.loc[X["GarageCars"] == cars, "GarageArea"]
                _set(row, "GarageArea", same.median() if len(same) else 0.0)

    if given("Fireplaces") and not given("FireplaceQu"):
        if val("Fireplaces") == 0:
            _set(row, "FireplaceQu", np.nan)
        else:
            _fill_if_missing(row, X, "FireplaceQu")

    if given("TotalBsmtSF"):
        total = val("TotalBsmtSF")
        if total == 0:
            for col in BASEMENT_CATEGORIES:
                if not given(col):
                    _set(row, col, np.nan)
            for col in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "BsmtFullBath", "BsmtHalfBath"]:
                if not given(col):
                    _set(row, col, 0)
        else:
            for col in BASEMENT_CATEGORIES:
                if not given(col):
                    _fill_if_missing(row, X, col)
            if not any(given(c) for c in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF"]):
                fin1 = min(val("BsmtFinSF1"), total)
                fin2 = min(val("BsmtFinSF2"), total - fin1)
                _set(row, "BsmtFinSF1", fin1)
                _set(row, "BsmtFinSF2", fin2)
                _set(row, "BsmtUnfSF", total - fin1 - fin2)
    return row
