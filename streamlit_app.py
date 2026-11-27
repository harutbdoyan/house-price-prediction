"""Streamlit front end for the Ames house-price model.

Run locally with `uv run streamlit run streamlit_app.py`.
"""

import altair as alt
import pandas as pd
import streamlit as st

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


@st.cache_resource(show_spinner="Training the model for the first time (about a minute)...")
def get_model():
    return load_or_train_model()


@st.cache_data
def get_metadata():
    return load_metadata()


X, y = get_data()
model = get_model()
meta = get_metadata()
test = meta["test_metrics"]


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
    year_built = st.slider("Year built", 1870, 2010, median_int("YearBuilt"))
    year_remod = st.slider("Year last remodeled", max(1950, year_built), 2010,
                           max(median_int("YearRemodAdd"), year_built, 1950))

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
    "Estimate the sale price of a house in Ames, Iowa, with a gradient-boosting model "
    "trained on 1,460 home sales from 2006–2010."
)

estimate_tab, model_tab, about_tab = st.tabs(["Estimate", "Model performance", "About"])

with estimate_tab:
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated sale price", f"${price:,.0f}")
    c2.metric("Typical error (MAE)", f"± ${mae:,.0f}")
    pct = (y < price).mean()
    c3.metric("Pricier than", f"{pct:.0%}", help="Share of the 1,460 Ames sales in the dataset "
              "that sold for less than this estimate.")

    st.caption(
        f"Half of the model's test-set errors were under ${test['MedAE']:,.0f}; "
        f"the average error was ${mae:,.0f} ({test['MAPE']:.0%} of the price)."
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
    st.caption("The two strongest families were then tuned; the tuned HistGradientBoosting "
               "model won and is the one used here.")

with about_tab:
    st.markdown(
        """
**How it works.** The model is a scikit-learn pipeline: a few engineered features
(total floor area, house age, years since remodel, total bathrooms), ordinal
encoding of categorical columns, and a `HistGradientBoostingRegressor` trained on
log-transformed prices. Hyperparameters were chosen with randomized search and
5-fold cross-validation.

**Inputs.** The dataset has 79 descriptive columns. The sidebar exposes the ones
that matter most; every other column is set to its median (numbers) or most common
value (categories) across the dataset.

**Limits.** Prices are from 2006–2010 sales in Ames, Iowa, and are not adjusted for
inflation. Estimates for houses unlike anything in the data (for example, very large
or very old homes) are less reliable.

Data: Ames Housing dataset (Dean De Cock, 2011), via the Kaggle competition
*House Prices: Advanced Regression Techniques*.
"""
    )
