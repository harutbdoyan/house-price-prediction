from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "model" / "final_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "house_prices.csv"
TARGET = "SalePrice"
SEED = 116


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run `uv run house-price-prediction` first."
        )

    df = pd.read_csv(DATA_PATH)
    y = df.pop(TARGET)
    cat_cols = df.select_dtypes(exclude="number").columns
    df[cat_cols] = df[cat_cols].astype("category")

    y_bins = pd.qcut(y, q=10, labels=False)
    stratify = y_bins if y_bins.value_counts().min() >= 2 else None
    _, X_test, _, y_test = train_test_split(
        df, y, test_size=0.2, random_state=SEED, stratify=stratify
    )
    sample = X_test.iloc[[0]]
    actual = float(y_test.iloc[0])

    try:
        model = joblib.load(MODEL_PATH)
    except (AttributeError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "The saved model is incompatible with the current training code. "
            "Regenerate it with `uv run house-price-prediction`."
        ) from exc

    prediction = float(model.predict(sample)[0])
    print("Sample held-out house")
    print(f"Predicted SalePrice: ${prediction:,.0f}")
    print(f"Actual SalePrice:    ${actual:,.0f}")
    print(f"Absolute error:      ${abs(prediction - actual):,.0f}")


if __name__ == "__main__":
    main()
