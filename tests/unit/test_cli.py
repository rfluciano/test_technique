from pathlib import Path
from types import SimpleNamespace

import knowledge_agent.main as cli


def test_main_without_subcommand_checks_ollama(monkeypatch):
    monkeypatch.setattr(cli, "check_ollama", lambda: True)

    assert cli.main([]) == 0


def test_main_returns_failure_when_ollama_check_fails(monkeypatch):
    monkeypatch.setattr(cli, "check_ollama", lambda: False)

    assert cli.main(["check"]) == 1


def test_index_corpus_reports_when_no_pdf_is_available(
    tmp_path,
    monkeypatch,
    capsys,
):
    def fail_pipeline():
        raise AssertionError("Le pipeline ne doit pas démarrer.")

    monkeypatch.setattr(cli, "CORPUS_DIR", tmp_path)
    monkeypatch.setattr(cli, "RAGPipeline", fail_pipeline)

    result = cli.index_corpus()

    assert result == 1
    assert "Aucun fichier PDF trouvé" in capsys.readouterr().out


def test_index_corpus_indexes_pdf_files_case_insensitively(tmp_path, monkeypatch):
    pdf_files = [tmp_path / "b.PDF", tmp_path / "a.pdf"]
    for pdf_file in pdf_files:
        pdf_file.touch()
    (tmp_path / "ignore.txt").touch()

    class FakePipeline:
        def __init__(self):
            self.indexed_files: list[Path] = []

        def index_pdf(self, file_path):
            self.indexed_files.append(Path(file_path))
            return 2

    fake_pipeline = FakePipeline()
    monkeypatch.setattr(cli, "CORPUS_DIR", tmp_path)
    monkeypatch.setattr(cli, "RAGPipeline", lambda: fake_pipeline)

    result = cli.index_corpus()

    assert result == 0
    assert fake_pipeline.indexed_files == [
        tmp_path / "a.pdf",
        tmp_path / "b.PDF",
    ]


def test_answer_question_stops_if_ollama_is_unavailable(monkeypatch):
    def fail_pipeline():
        raise AssertionError("Le pipeline ne doit pas démarrer.")

    monkeypatch.setattr(cli, "check_ollama", lambda: False)
    monkeypatch.setattr(cli, "AgentOrchestrator", fail_pipeline)

    assert cli.answer_question("Question de test") == 1


def test_main_joins_question_words_and_prints_answer(monkeypatch, capsys):
    class FakeOrchestrator:
        async def ask(self, question):
            assert question == "Question de test"
            return SimpleNamespace(
                answer="Réponse de test.",
                strategy="mcp",
                tools_used=("search_clients",),
            )

    monkeypatch.setattr(cli, "check_ollama", lambda: True)
    monkeypatch.setattr(cli, "AgentOrchestrator", FakeOrchestrator)

    result = cli.main(["ask", "Question", "de", "test"])

    assert result == 0
    output = capsys.readouterr().out
    assert "Réponse de test." in output
    assert "Stratégie utilisée : mcp" in output
    assert "Outils utilisés : search_clients" in output


def test_evaluate_agent_reports_failure_when_scenarios_fail(
    monkeypatch,
    capsys,
):
    async def fake_run_evaluation():
        return SimpleNamespace(failed_count=1)

    monkeypatch.setattr(cli, "check_ollama", lambda: True)
    monkeypatch.setattr(
        cli,
        "run_evaluation",
        lambda: fake_run_evaluation(),
    )
    monkeypatch.setattr(
        cli,
        "format_evaluation_report",
        lambda report: "Score global : 9/10",
    )

    result = cli.main(["evaluate"])

    assert result == 1
    assert "Score global : 9/10" in capsys.readouterr().out


def test_evaluate_agent_stops_when_ollama_is_unavailable(monkeypatch):
    def fail_evaluation():
        raise AssertionError("L'évaluation ne doit pas démarrer.")

    monkeypatch.setattr(cli, "check_ollama", lambda: False)
    monkeypatch.setattr(cli, "run_evaluation", fail_evaluation)

    assert cli.main(["evaluate"]) == 1
