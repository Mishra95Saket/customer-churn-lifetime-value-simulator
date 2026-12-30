"""Opens the Streamlit app without a browser and changes one input."""

from simulate import ROOT


def test_the_app_runs_and_reacts():
    testing = __import__("streamlit.testing.v1", fromlist=["AppTest"])
    app = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    before = app.metric[0].value
    app.sidebar.selectbox[0].set_value("two-year").run()
    assert not app.exception
    assert float(app.metric[0].value.strip("%")) < float(before.strip("%"))
