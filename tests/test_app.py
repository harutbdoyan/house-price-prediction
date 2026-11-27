from streamlit.testing.v1 import AppTest

from house_price_prediction.inference import PROJECT_ROOT


def test_streamlit_app_renders_an_estimate():
    """Runs the whole app headlessly. If no saved model exists (as in CI), this
    also exercises the train-on-first-start path used by the hosted app."""
    at = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=600)
    at.run()
    assert not at.exception
    price = at.metric[0]
    assert price.label == "Estimated sale price"
    assert price.value.startswith("$")

    at.sidebar.slider[0].set_value(9).run()  # overall quality
    assert not at.exception
    assert at.metric[0].value != price.value
