import numpy as np
import pandas as pd

from house_price_prediction.train import add_domain_features


def test_add_domain_features_creates_engineered_columns():
    X = pd.DataFrame(
        {
            "TotalBsmtSF": [800.0, np.nan],
            "1stFlrSF": [1000.0, 900.0],
            "2ndFlrSF": [500.0, 0.0],
            "YrSold": [2010, 2008],
            "YearBuilt": [2000, 1950],
            "YearRemodAdd": [2005, 1990],
            "FullBath": [2, 1],
            "HalfBath": [1, 0],
            "BsmtFullBath": [1.0, np.nan],
            "BsmtHalfBath": [0.0, np.nan],
        }
    )

    out = add_domain_features(X)

    assert out["TotalSF"].tolist() == [2300.0, 900.0]
    assert out["HouseAge"].tolist() == [10, 58]
    assert out["YearsSinceRemod"].tolist() == [5, 18]
    assert out["TotalBath"].tolist() == [3.5, 1.0]
    assert "TotalSF" not in X.columns  # input is not mutated


def test_add_domain_features_skips_missing_inputs():
    X = pd.DataFrame({"LotArea": [8450]})
    out = add_domain_features(X)
    assert list(out.columns) == ["LotArea"]
