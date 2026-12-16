from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_chat_interface():
    project_root = Path(__file__).resolve().parents[2]
    app_path = project_root / "frontend" / "web.py"

    app = AppTest.from_file(str(app_path)).run(timeout=15)

    assert not app.exception
    assert app.title[0].value == "Knowledge & Action Agent"
    assert app.chat_input[0].placeholder == "Pose ta question"
