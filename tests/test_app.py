from streamlit.testing.v1 import AppTest

from house_price_prediction.inference import PROJECT_ROOT

APP = str(PROJECT_ROOT / "streamlit_app.py")


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    return at


def slider(at: AppTest, key: str):
    return next(s for s in at.sidebar.slider if s.key == key)


def test_streamlit_app_renders_an_estimate():
    """Runs the whole app headlessly, including building the model if needed."""
    at = run_app()
    price = at.metric[0]
    assert price.label == "Estimated sale price"
    assert price.value.startswith("$")

    at.sidebar.slider[0].set_value(9).run()  # overall quality
    assert not at.exception
    assert at.metric[0].value != price.value


def test_year_built_2010_does_not_crash():
    at = run_app()
    slider(at, "year_built").set_value(2010).run()
    assert not at.exception
    assert at.metric[0].value.startswith("$")


def test_remodel_year_survives_changing_year_built():
    at = run_app()
    slider(at, "year_remod").set_value(2005).run()
    slider(at, "year_built").set_value(1995).run()
    assert not at.exception
    assert slider(at, "year_remod").value == 2005
