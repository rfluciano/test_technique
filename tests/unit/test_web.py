from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_chat_interface():
    project_root = Path(__file__).resolve().parents[2]
    app_path = project_root / "frontend" / "web.py"

    app = AppTest.from_file(str(app_path)).run(timeout=15)

    assert not app.exception
    assert app.title[0].value == "Knowledge & Action Agent"
    assert app.chat_input[0].placeholder == "Pose ta question"


def test_streamlit_evaluation_page_loads_without_running_scenarios():
    project_root = Path(__file__).resolve().parents[2]
    page_path = project_root / "frontend" / "pages" / "1_evaluation.py"

    app = AppTest.from_file(str(page_path)).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "Évaluation de l'agent"
    assert app.button[0].label == "Lancer l'évaluation"
