import pandas as pd
import pytest

from house_price_prediction.inference import (
    build_input,
    load_features,
    split,
    typical_house,
)


@pytest.fixture(scope="module")
def data():
    return load_features()


def test_load_features_matches_training_dtypes(data):
    X, y = data
    assert "SalePrice" not in X.columns
    assert len(X) == len(y) == 1460
    assert isinstance(X["Neighborhood"].dtype, pd.CategoricalDtype)


def test_split_is_80_20(data):
    X_train, X_test, _, _ = split(*data)
    assert (len(X_train), len(X_test)) == (1168, 292)


def test_typical_house_has_all_columns_and_dtypes(data):
    X, _ = data
    row = typical_house(X)
    assert list(row.columns) == list(X.columns)
    assert len(row) == 1
    assert row["Neighborhood"].dtype == X["Neighborhood"].dtype
    assert row["GrLivArea"].iloc[0] == X["GrLivArea"].median()


def test_build_input_overrides_and_keeps_derived_columns_consistent(data):
    X, _ = data
    row = build_input(X, Neighborhood="StoneBr", GarageCars=3,
                      **{"1stFlrSF": 1200, "2ndFlrSF": 800})
    assert row["Neighborhood"].iloc[0] == "StoneBr"
    assert row["Neighborhood"].dtype == X["Neighborhood"].dtype
    assert row["GrLivArea"].iloc[0] == 2000 + row["LowQualFinSF"].iloc[0]
    assert row["GarageArea"].iloc[0] == X.loc[X["GarageCars"] == 3, "GarageArea"].median()


def test_build_input_rejects_unknown_columns(data):
    with pytest.raises(KeyError):
        build_input(data[0], NotAColumn=1)
