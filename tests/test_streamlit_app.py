import pytest

pytest.importorskip("streamlit")

from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_streamlit_pages_load_and_use_the_selected_filters():
    entrypoint = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(entrypoint, default_timeout=90).run()

    assert not app.exception, "\n".join(str(item.value) for item in app.exception)
    assert any("AirPulse India" in str(item.value) for item in app.title)
    assert any("A quick look at AirPulse India" in str(item.value) for item in app.header)
    assert any("Where the readings come from" in str(item.value) for item in app.header)

    # Open every page without starting a fresh model fit.
    for page_name in [
        "Look at a station's past readings",
        "Estimate future PM2.5 levels",
        "Which methods made the most accurate forecasts?",
        "How we built and tested the forecasts",
        "Overview",
    ]:
        app.radio[0].set_value(page_name).run()
        assert not app.exception, (
            f"Page '{page_name}' raised an exception: "
            + "\n".join(str(item.value) for item in app.exception)
        )
