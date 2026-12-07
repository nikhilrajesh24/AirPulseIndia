import pytest

pytest.importorskip("streamlit")

from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_streamlit_pages_load_and_use_the_selected_filters():
    entrypoint = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(entrypoint, default_timeout=90).run()

    assert not app.exception, "\n".join(str(item.value) for item in app.exception)
    assert any("AirPulse India" in str(item.value) for item in app.title)
    assert any("What this project does" in str(item.value) for item in app.header)
    assert any("The data used in this project" in str(item.value) for item in app.header)

    # Exercise every page without triggering a new model fit.
    for page_name in [
        "Explore a station",
        "Forecast future PM2.5",
        "Compare models",
        "How the project works",
        "Overview",
    ]:
        app.radio[0].set_value(page_name).run()
        assert not app.exception, (
            f"Page '{page_name}' raised an exception: "
            + "\n".join(str(item.value) for item in app.exception)
        )
