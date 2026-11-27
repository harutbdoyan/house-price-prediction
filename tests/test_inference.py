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


def _val(row, col):
    return row[col].iloc[0]


def test_typical_house_treats_missing_as_a_value(data):
    X, _ = data
    row = typical_house(X)
    for col in ["PoolQC", "MiscFeature", "Alley", "Fence"]:
        assert pd.isna(_val(row, col)), col


def test_no_garage_clears_garage_columns(data):
    X, _ = data
    row = build_input(X, GarageCars=0)
    assert _val(row, "GarageArea") == 0
    for col in ["GarageType", "GarageFinish", "GarageQual", "GarageCond", "GarageYrBlt"]:
        assert pd.isna(_val(row, col)), col


def test_garage_gets_type_and_year_when_present(data):
    X, _ = data
    row = build_input(X, GarageCars=2, YearBuilt=2005)
    assert _val(row, "GarageType") == "Attchd"
    assert _val(row, "GarageYrBlt") == 2005


def test_fireplaces_control_fireplace_quality(data):
    X, _ = data
    assert pd.isna(_val(build_input(X, Fireplaces=0), "FireplaceQu"))
    assert not pd.isna(_val(build_input(X, Fireplaces=2), "FireplaceQu"))


def test_basement_columns_follow_total_area(data):
    X, _ = data
    none = build_input(X, TotalBsmtSF=0)
    for col in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "BsmtFullBath", "BsmtHalfBath"]:
        assert _val(none, col) == 0, col
    assert pd.isna(_val(none, "BsmtQual"))

    small = build_input(X, TotalBsmtSF=200)
    parts = sum(_val(small, c) for c in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF"])
    assert parts == 200
    assert min(_val(small, c) for c in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF"]) >= 0


def test_new_houses_are_not_sold_before_they_are_built(data):
    X, _ = data
    row = build_input(X, YearBuilt=2010)
    assert _val(row, "YearRemodAdd") == 2010
    assert _val(row, "YrSold") >= 2010
