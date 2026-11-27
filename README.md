# House Price Prediction

[![CI](https://github.com/harutbdoyan/house-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/harutbdoyan/house-price-prediction/actions/workflows/ci.yml)

Predict house sale prices in Ames, Iowa, with a tuned gradient-boosting model, and
try it in an interactive Streamlit app.

![Streamlit app: house inputs in the sidebar, the estimated price, and where it falls among Ames sales](docs/app-screenshot.jpg)

## Results

Held-out test set (292 houses, 20% stratified split, seed 116):

| Model | RMSE (USD) | MAE (USD) | R² | MAPE |
|---|---:|---:|---:|---:|
| Tuned HistGradientBoosting (log target) | 27,890 | 16,350 | 0.891 | 10.1% |
| Baseline (median) | 86,603 | 57,425 | −0.05 | 33.7% |

The final model cuts RMSE by **68%** compared with the median baseline. Full
cross-validation results and hyperparameters are in
[`model/metadata.json`](model/metadata.json).

## How it works

1. **Features.** Starts from the dataset's 79 columns and adds total floor area,
   house age, years since remodel, and total bathrooms.
2. **Model comparison.** Median baseline, linear regression, Ridge, LassoCV, random
   forest, and HistGradientBoosting, each scored with 5-fold cross-validation. Prices
   are right-skewed, so models are trained on `log1p(price)`.
3. **Tuning.** Ridge (grid search over alpha) and HistGradientBoosting (randomized
   search) are tuned; the one with the lower CV RMSE is evaluated once on the test set
   and saved.

## Streamlit app

The app lets you describe a house (neighborhood, quality, floor areas, rooms, garage,
age) and returns an estimated price, the model's typical error, and where that price
sits among all Ames sales. A second tab shows test-set and cross-validation metrics.

Columns not shown in the sidebar are set to their median or most common value, where
"none" counts as a value (the typical house has no pool or fence). Related columns
follow the inputs: choosing no garage also clears garage type, finish, quality and
year; no fireplaces clears fireplace quality; the basement area sets the finished and
unfinished basement areas; and the sale year is never before the build year.

Run it locally:

```bash
uv run streamlit run streamlit_app.py
```

If there is no saved model, or it was built from different training code,
hyperparameters or scikit-learn version, the app refits the final model with the
hyperparameters recorded in `model/metadata.json`. That takes a few seconds, gives
exactly the same model as a full training run, and never rewrites the metadata.

### Deploy to Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Click **Create app** and pick this repository, branch `main`, and main file
   `streamlit_app.py`.
3. Under **Advanced settings**, choose Python 3.14 if it's offered (it matches
   `.python-version`); otherwise 3.12 or 3.13. The lockfile supports all three.
4. Click **Deploy**. Dependencies are installed from `uv.lock`, and the first start
   fits the model in a few seconds.

Every push to `main` redeploys the app.

## Command-line usage

Requires [uv](https://docs.astral.sh/uv/). From the project root:

```bash
uv sync
uv run house-price-prediction   # train, evaluate, save model + metadata to model/
uv run house-price-predict      # predict one held-out house with the saved model
```

## Project layout

```
streamlit_app.py                   Streamlit app
src/house_price_prediction/
    train.py                       feature engineering, model comparison, tuning, refit
    inference.py                   data/model loading and building app inputs
    predict.py                     CLI: predict a held-out example
data/house_prices.csv              Ames housing data (1,460 rows)
model/metadata.json                metrics from the last training run
main.ipynb                         exploratory analysis
tests/                             unit tests and a headless app test
.github/workflows/ci.yml           lint + tests on every push and PR
```

The trained model (`model/final_model.joblib`) is not committed. Training is
deterministic, so it can always be rebuilt from the code: run the full experiment
with `uv run house-price-prediction`, or let the app refit just the final model.

## Development

```bash
uv run ruff check .
uv run pytest
```

CI runs both on Python 3.12 and 3.14 for every push and pull request. The tests
cover feature engineering, the app's input handling, refitting stale or missing
models, and the full Streamlit app run headlessly.

## Data

Ames Housing dataset (Dean De Cock, 2011), as distributed in the Kaggle competition
*House Prices: Advanced Regression Techniques*. Prices are 2006–2010 sales and are
not adjusted for inflation.
