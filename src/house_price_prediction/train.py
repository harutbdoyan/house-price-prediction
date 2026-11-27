import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.stats as st
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import (
    ColumnTransformer,
    TransformedTargetRegressor,
    make_column_selector,
)
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LinearRegression, Ridge
from sklearn.metrics import (
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def add_domain_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    have = set(X.columns)
    if {"TotalBsmtSF", "1stFlrSF", "2ndFlrSF"} <= have:
        X["TotalSF"] = X[["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]].sum(axis=1, min_count=1)
    if {"YrSold", "YearBuilt"} <= have:
        X["HouseAge"] = X["YrSold"] - X["YearBuilt"]
    if {"YrSold", "YearRemodAdd"} <= have:
        X["YearsSinceRemod"] = X["YrSold"] - X["YearRemodAdd"]
    if {"FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"} <= have:
        X["TotalBath"] = (X["FullBath"] + 0.5 * X["HalfBath"]
                          + X["BsmtFullBath"].fillna(0) + 0.5 * X["BsmtHalfBath"].fillna(0))
    return X


def _domain_names(transformer, input_features):
    sample = pd.DataFrame(columns=input_features, dtype=float)
    return np.asarray(add_domain_features(sample).columns, dtype=object)


def main() -> None:
    SEED = 116
    OUT = PROJECT_ROOT / "model"; OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    @dataclass
    class ProblemSpec:
        target: str = "SalePrice"
        unit: str = "USD"
        primary_metric: str = "RMSE"
        secondary_metrics: tuple = ("MAE", "R2")
        min_improvement: float = 0.5
        validation: str = "KFold"
    
    df = pd.read_csv(PROJECT_ROOT / "data" / "house_prices.csv")

    cat_cols = df.select_dtypes(exclude="number").columns
    df[cat_cols] = df[cat_cols].astype("category")

    X = df.drop(columns=[ProblemSpec.target])
    y = df[ProblemSpec.target]
    y_bins = pd.qcut(y, q=10, labels=False)
    stratify = y_bins if y_bins.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=stratify)

    cat = X_train.select_dtypes("category")

    skew = float(y_train.skew())

    def features() -> FunctionTransformer:
        return FunctionTransformer(add_domain_features, feature_names_out=_domain_names)

    num_sel = make_column_selector(dtype_include="number")
    cat_sel = make_column_selector(dtype_include="category")

    def linear_preprocessor() -> ColumnTransformer:
        num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
        cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                min_frequency=10, sparse_output=False))])
        return ColumnTransformer([("num", num, num_sel), ("cat", cat, cat_sel)],
                                verbose_feature_names_out=False)
    
    def tree_preprocessor() -> ColumnTransformer:
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                            encoded_missing_value=np.nan)
        return ColumnTransformer([("num", "passthrough", num_sel), ("cat", cat, cat_sel)],
                                verbose_feature_names_out=False)
    
    def log_target(model, use_log: bool = True):
        if not use_log:
            return model
        return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)

    use_log = skew > 1 and bool((y_train > -1).all())
    cat_cols = list(cat.columns)

    def make_pipeline_for(model, family: str, use_log: bool):
        prep = linear_preprocessor() if family == "linear" else tree_preprocessor()
        return log_target(Pipeline([("features", features()), ("prep", prep), ("model", model)]), use_log)

    tree_columns = add_domain_features(X_train)
    tree_cat_mask = np.array(
        [False] * len(num_sel(tree_columns)) + [True] * len(cat_sel(tree_columns)),
        dtype=bool,
    )
    hgb = HistGradientBoostingRegressor(categorical_features=tree_cat_mask, random_state=SEED)
    models = {
        "dummy_median":  DummyRegressor(strategy="median"),
        "linear":        make_pipeline_for(LinearRegression(), "linear", use_log),
        "ridge":         make_pipeline_for(Ridge(alpha=10.0), "linear", use_log),
        "lasso_cv":      make_pipeline_for(LassoCV(cv=5, random_state=SEED, max_iter=20_000), "linear", use_log),
        "random_forest": make_pipeline_for(RandomForestRegressor(n_estimators=300, random_state=SEED), "tree", use_log),
        "hist_gb":       make_pipeline_for(hgb, "tree", use_log),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    SCORING = {
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
            "mape": "neg_mean_absolute_percentage_error"
            }

    rows = []
    for name, model in models.items():
            res = cross_validate(model, X_train, y_train, cv=cv, scoring=SCORING,
                            return_train_score=True, n_jobs=-1)
            rows.append({"model": name,
                    "cv_rmse": -res["test_rmse"].mean(), "cv_rmse_std": res["test_rmse"].std(),
                    "train_rmse": -res["train_rmse"].mean(),
                    "cv_mae": -res["test_mae"].mean(), "cv_r2": res["test_r2"].mean(),
                    "mape": -res["test_mape"].mean() * 100,
                    "fit_time_s": res["fit_time"].mean()})
        
    cv_table = pd.DataFrame(rows).sort_values("cv_rmse").round(3)
    cv_table["gap_train_cv"] = (cv_table["cv_rmse"] - cv_table["train_rmse"]).round(1)
        
    p = "regressor__model__" if use_log else "model__"
    tuned = {}

    grid = np.logspace(-3, 3, 25)
    ridge_search = GridSearchCV(models["ridge"], {p + "alpha": grid}, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    ridge_search.fit(X_train, y_train)

    tuned["ridge_tuned"] = {"estimator": ridge_search.best_estimator_,
                            "cv_rmse": -ridge_search.best_score_, "params": ridge_search.best_params_}

    space = {p + "learning_rate": loguniform(0.01, 0.3),
            p + "max_leaf_nodes": randint(8, 65),
            p + "min_samples_leaf": randint(5, 101),
            p + "l2_regularization": loguniform(1e-4, 10),
            p + "max_features": uniform(0.3, 0.7),
            p + "max_iter": randint(200, 1001)}
    hgb_search = RandomizedSearchCV(models["hist_gb"], space, n_iter=8, cv=cv, scoring="neg_root_mean_squared_error",
                                    random_state=SEED, n_jobs=-1, return_train_score=True)
    hgb_search.fit(X_train, y_train)
    tuned["hgb_random"] = {"estimator": hgb_search.best_estimator_,
                        "cv_rmse": -hgb_search.best_score_, "params": hgb_search.best_params_}

    def regression_report(y_true, y_pred) -> dict:
        return {"RMSE": root_mean_squared_error(y_true, y_pred),
                "MAE": mean_absolute_error(y_true, y_pred),
                "MedAE": median_absolute_error(y_true, y_pred),
                "MAPE": mean_absolute_percentage_error(y_true, y_pred),
                "MaxError": max_error(y_true, y_pred),
                "R2": r2_score(y_true, y_pred),
                "Spearman": st.spearmanr(y_true, y_pred).statistic if np.ptp(y_pred) > 0 else float("nan")}

    best_name = min(tuned, key=lambda k: tuned[k]["cv_rmse"])
    final = tuned[best_name]["estimator"]
    y_pred = final.predict(X_test)

    test = regression_report(y_test, y_pred)
    base = regression_report(y_test, DummyRegressor(strategy="median").fit(X_train, y_train).predict(X_test))
    base["Spearman"] = None if not np.isfinite(base["Spearman"]) else base["Spearman"]
    improvement = 1 - test["RMSE"] / base["RMSE"]
    success = improvement >= ProblemSpec.min_improvement

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "final_model.joblib"
    joblib.dump(final, path)
    reloaded = joblib.load(path)
    sample = X_test.head(5)
    assert np.allclose(reloaded.predict(sample), final.predict(sample)), "reload mismatch!"

    def _json_default(o):
        return o.item() if isinstance(o, (np.integer, np.floating)) else str(o)

    meta = {"problem": asdict(ProblemSpec()), "seed": SEED, "n_iter": 8,
            "n_train": len(X_train), "n_test": len(X_test), "log_target": bool(use_log),
            "model": best_name, "best_params": tuned[best_name]["params"],
            "cv_rmse_by_candidate": {k: v["cv_rmse"] for k, v in tuned.items()},
            "test_metrics": test, "baseline_test_metrics": base,
            "rmse_improvement_over_baseline": improvement, "success": success,
            "cv_table": cv_table.to_dict(orient="records"),
            "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__}}
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2, default=_json_default, allow_nan=False))
    print(f"Saved model (reload check passed) and reports to {OUT.resolve()}")
    print(f"Final: {best_name} | test RMSE {test['RMSE']:,.0f} USD | R2 {test['R2']:.3f} | "
            f"{improvement:.0%} better than baseline")

if __name__ == "__main__":
    main()
