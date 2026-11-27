"""Streamlit front end for the Ames house-price model.

Run locally with `uv run streamlit run streamlit_app.py`.
"""

import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# Use this checkout's code, data and model however (or whether) the package is
# installed, so hosting platforms that only install dependencies still work.
APP_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HPP_PROJECT_ROOT", str(APP_DIR))
sys.path.insert(0, str(APP_DIR / "src"))

from house_price_prediction.inference import (
    build_input,
    load_features,
    load_metadata,
    load_or_train_model,
)

st.set_page_config(page_title="Ames House Price Estimator", page_icon="🏠", layout="wide")

QUALITY = {"Ex": "Excellent", "Gd": "Good", "TA": "Average", "Fa": "Fair", "Po": "Poor"}
NEIGHBORHOODS = {
    "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
    "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
    "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT and Rail Road", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
    "NAmes": "North Ames", "NPkVill": "Northpark Villa", "NWAmes": "Northwest Ames",
    "NoRidge": "Northridge", "NridgHt": "Northridge Heights", "OldTown": "Old Town",
    "SWISU": "South & West of Iowa State University", "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West", "Somerst": "Somerset", "StoneBr": "Stone Brook",
    "Timber": "Timberland", "Veenker": "Veenker",
}


@st.cache_data
def get_data():
    return load_features()


@st.cache_resource(show_spinner="Preparing the model (a few seconds on first start)...")
def get_model():
    return load_or_train_model()


@st.cache_data
def get_metadata():
    return load_metadata()


X, y = get_data()
model = get_model()
meta = get_metadata()
test = meta["test_metrics"]

TUNED_MODELS = {
    "hgb_random": ("HistGradientBoosting", "HistGradientBoostingRegressor", "randomized search"),
    "ridge_tuned": ("Ridge regression", "Ridge", "grid search over alpha"),
}
model_label, model_class, model_search = TUNED_MODELS.get(
    meta["model"], (meta["model"], meta["model"], "hyperparameter search"))


def options(col: str, labels: dict) -> list[str]:
    present = set(X[col].cat.categories)
    return [k for k in labels if k in present]


def median_int(col: str) -> int:
    return int(X[col].median())


# ---------------------------------------------------------------- sidebar inputs
with st.sidebar:
    st.header("Describe the house")
    st.caption("Anything not listed here is set to a typical Ames house.")

    neighborhood = st.selectbox(
        "Neighborhood",
        options("Neighborhood", NEIGHBORHOODS),
        index=options("Neighborhood", NEIGHBORHOODS).index(X["Neighborhood"].mode()[0]),
        format_func=NEIGHBORHOODS.get,
    )
    overall_qual = st.slider("Overall quality (1 = very poor, 10 = excellent)", 1, 10,
                             median_int("OverallQual"))
    kitchen_qual = st.select_slider(
        "Kitchen quality", options=["Fa", "TA", "Gd", "Ex"],
        value=X["KitchenQual"].mode()[0], format_func=QUALITY.get,
    )

    st.subheader("Size")
    first_flr = st.number_input("First floor area (sq ft)", 300, 5000, median_int("1stFlrSF"), step=50)
    second_flr = st.number_input("Second floor area (sq ft)", 0, 2500, 0, step=50)
    basement = st.number_input("Basement area (sq ft)", 0, 6000, median_int("TotalBsmtSF"), step=50)
    lot_area = st.number_input("Lot area (sq ft)", 1000, 250000, median_int("LotArea"), step=500)

    st.subheader("Rooms and garage")
    full_bath = st.slider("Full bathrooms", 0, 4, median_int("FullBath"))
    half_bath = st.slider("Half bathrooms", 0, 2, median_int("HalfBath"))
    bedrooms = st.slider("Bedrooms", 0, 8, median_int("BedroomAbvGr"))
    garage_cars = st.slider("Garage capacity (cars)", 0, 4, median_int("GarageCars"))
    fireplaces = st.slider("Fireplaces", 0, 3, median_int("Fireplaces"))

    st.subheader("Age")
    year_built = st.slider("Year built", 1870, 2010, median_int("YearBuilt"), key="year_built")
    year_remod = st.slider("Year last remodeled", 1950, 2010, median_int("YearRemodAdd"),
                           key="year_remod",
                           help="The dataset records 1950 for houses never remodeled before then.")
    if year_remod < year_built:
        year_remod = year_built
        st.caption(f"Remodel year can't be before the build year, so {year_built} is used.")

house = build_input(
    X,
    Neighborhood=neighborhood,
    OverallQual=overall_qual,
    KitchenQual=kitchen_qual,
    **{"1stFlrSF": first_flr, "2ndFlrSF": second_flr},
    TotalBsmtSF=basement,
    LotArea=lot_area,
    FullBath=full_bath,
    HalfBath=half_bath,
    BedroomAbvGr=bedrooms,
    GarageCars=garage_cars,
    Fireplaces=fireplaces,
    YearBuilt=year_built,
    YearRemodAdd=year_remod,
)
price = float(model.predict(house)[0])
mae = test["MAE"]

# ---------------------------------------------------------------- main page
st.title("🏠 Ames House Price Estimator")
st.write(
    f"Estimate the sale price of a house in Ames, Iowa, with a {model_label} model trained "
    f"on {meta['n_train']:,} home sales from 2006–2010 and tested on {meta['n_test']} more."
)

estimate_tab, model_tab, about_tab = st.tabs(["Estimate", "Model performance", "About"])

with estimate_tab:
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated sale price", f"${price:,.0f}")
    c2.metric("Typical error (MAE)", f"± ${mae:,.0f}")
    pct = (y < price).mean()
    c3.metric("Pricier than", f"{pct:.0%}", help=f"Share of the {len(y):,} Ames sales in the dataset "
              "that sold for less than this estimate.")

    st.caption(
        f"On the test set, half of the errors were under ${test['MedAE']:,.0f} and the "
        f"average error was ${mae:,.0f}. In relative terms, estimates were off by "
        f"{test['MAPE']:.0%} of the sale price on average (MAPE)."
    )

    hist = (
        alt.Chart(pd.DataFrame({"SalePrice": y}))
        .mark_bar(opacity=0.75)
        .encode(
            x=alt.X("SalePrice:Q", bin=alt.Bin(maxbins=60), title="Sale price (USD)",
                    axis=alt.Axis(format="$,.0f")),
            y=alt.Y("count()", title="Number of sales"),
        )
    )
    marker = (
        alt.Chart(pd.DataFrame({"SalePrice": [price]}))
        .mark_rule(color="#e4572e", strokeWidth=3)
        .encode(x="SalePrice:Q", tooltip=[alt.Tooltip("SalePrice:Q", format="$,.0f",
                                                       title="Estimate")])
    )
    st.subheader("Where this house sits among Ames sales")
    st.altair_chart(hist + marker, width="stretch")

with model_tab:
    base = meta["baseline_test_metrics"]
    st.write(
        f"Held-out test set of {meta['n_test']} houses. The final model "
        f"cuts RMSE by **{meta['rmse_improvement_over_baseline']:.0%}** compared with "
        "always predicting the median price."
    )
    scores = pd.DataFrame(
        {
            "Final model": [test["RMSE"], test["MAE"], test["MedAE"], test["R2"], test["MAPE"]],
            "Median baseline": [base["RMSE"], base["MAE"], base["MedAE"], base["R2"], base["MAPE"]],
        },
        index=["RMSE (USD)", "MAE (USD)", "Median abs. error (USD)", "R²", "MAPE"],
    )
    st.dataframe(
        scores.style.format("{:,.0f}", subset=pd.IndexSlice[scores.index[:3], :])
        .format("{:.3f}", subset=pd.IndexSlice[["R²"], :])
        .format("{:.1%}", subset=pd.IndexSlice[["MAPE"], :]),
        width="stretch",
    )

    st.subheader("Cross-validation comparison (5-fold, training set)")
    cv = pd.DataFrame(meta["cv_table"])[["model", "cv_rmse", "cv_rmse_std", "cv_mae", "cv_r2"]]
    cv.columns = ["Model", "CV RMSE", "± std", "CV MAE", "CV R²"]
    st.dataframe(
        cv.style.format({"CV RMSE": "{:,.0f}", "± std": "{:,.0f}", "CV MAE": "{:,.0f}",
                         "CV R²": "{:.3f}"}),
        hide_index=True, width="stretch",
    )
    tuned = meta["cv_rmse_by_candidate"]
    st.caption(
        "Ridge (grid search over alpha) and HistGradientBoosting (randomized search) were "
        "then tuned. Tuned CV RMSE: "
        + ", ".join(f"{TUNED_MODELS.get(k, (k,))[0]} {v:,.0f}" for k, v in tuned.items())
        + f". The lower one, {model_label}, is the model used here."
    )

with about_tab:
    target = "log-transformed prices" if meta["log_target"] else "prices"
    st.markdown(
        f"""
**How it works.** The model is a scikit-learn pipeline: a few engineered features
(total floor area, house age, years since remodel, total bathrooms), encoding of
categorical columns, and a `{model_class}` trained on {target}. Hyperparameters were
chosen with {model_search} and 5-fold cross-validation on the {meta['n_train']:,}
training houses.

**Inputs.** The dataset has 79 descriptive columns. The sidebar exposes the ones
that matter most. Every other column is set to its median (numbers) or most common
value (categories, where "none" counts, so the typical house has no pool or fence).
Related columns follow your inputs: for example, no garage also means no garage type
or quality, and no basement means no finished basement area.

**Limits.** Prices are from 2006–2010 sales in Ames, Iowa, and are not adjusted for
inflation. Estimates for houses unlike anything in the data (for example, very large
or very old homes) are less reliable.

Data: Ames Housing dataset (Dean De Cock, 2011), via the Kaggle competition
*House Prices: Advanced Regression Techniques*.
"""
    )
