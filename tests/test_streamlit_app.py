import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest


def test_streamlit_homepage_loads_from_committed_panels():
    from pathlib import Path

    entrypoint = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(entrypoint, default_timeout=60).run()

    assert not app.exception, "\n".join(str(item.value) for item in app.exception)
    assert any("AirPulse India" in str(item.value) for item in app.title)
    assert any("National panel coverage" in str(item.value) for item in app.subheader)
