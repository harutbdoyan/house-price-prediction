from house_price_prediction.inference import load_features, load_model, split


def main() -> None:
    X, y = load_features()
    _, X_test, _, y_test = split(X, y)
    sample = X_test.iloc[[0]]
    actual = float(y_test.iloc[0])

    model = load_model()
    prediction = float(model.predict(sample)[0])
    print("Sample held-out house")
    print(f"Predicted SalePrice: ${prediction:,.0f}")
    print(f"Actual SalePrice:    ${actual:,.0f}")
    print(f"Absolute error:      ${abs(prediction - actual):,.0f}")


if __name__ == "__main__":
    main()
