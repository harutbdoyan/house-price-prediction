# House Price Prediction

[![CI](https://github.com/harutbdoyan/house-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/harutbdoyan/house-price-prediction/actions/workflows/ci.yml)

Train and evaluate regression models for the Ames housing dataset.

## Results

Held-out test set (292 houses, 20% stratified split, seed 116):

| Model | RMSE (USD) | MAE (USD) | R² | MAPE |
|---|---:|---:|---:|---:|
| Tuned HistGradientBoosting (log target) | 27,890 | 16,350 | 0.891 | 10.1% |
| Baseline (median) | 86,603 | 57,425 | −0.05 | 33.7% |

The final model cuts RMSE by **68%** compared with the median baseline. Full
cross-validation results and hyperparameters are in
[`model/metadata.json`](model/metadata.json).

## Project layout

```
data/house_prices.csv              Ames housing data (1,460 rows)
src/house_price_prediction/
    train.py                       feature engineering, model comparison, tuning
    predict.py                     predicts a held-out example with the saved model
main.ipynb                         exploratory analysis
model/metadata.json                metrics from the last training run
tests/                             unit tests
```

## Run

Requires [uv](https://docs.astral.sh/uv/). From the project root:

```bash
uv sync
uv run house-price-prediction
uv run house-price-predict
```

The training command reads `data/house_prices.csv` and writes the trained model
(`model/final_model.joblib`, not committed) and evaluation metadata to `model/`.
Run it before the sample prediction command; the latter predicts a held-out
example from the dataset.

## Development

```bash
uv run ruff check src tests
uv run pytest
```

CI runs both on every push and pull request.

## Data

Based on the Ames Housing dataset (Dean De Cock, 2011), as distributed in the
Kaggle competition *House Prices: Advanced Regression Techniques*.
