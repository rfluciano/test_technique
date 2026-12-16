import asyncio

from knowledge_agent.agent.orchestrator import AgentResponse, SourceReference
from knowledge_agent.evaluation import (
    EvaluationCase,
    load_evaluation_cases,
    run_evaluation,
    score_response,
)


def _case(
    identifier: str,
    question: str,
) -> EvaluationCase:
    return EvaluationCase(
        identifier=identifier,
        category="rag",
        question=question,
        expected_strategy="rag",
        expected_tools=("search_documents",),
        answer_contains_any=("dix jours ouvres",),
        expected_source_pages=(7,),
    )


def _matching_response() -> AgentResponse:
    return AgentResponse(
        answer="La note doit être soumise dans les dix jours ouvrés.",
        strategy="rag",
        tools_used=("search_documents",),
        sources=(SourceReference("manuel.pdf", 7),),
    )


def test_loads_ten_scenarios_for_all_routing_categories():
    cases = load_evaluation_cases()

    assert len(cases) == 10
    assert len({case.identifier for case in cases}) == 10
    assert {case.category for case in cases} == {
        "rag",
        "mcp",
        "hybrid",
        "abstention",
    }


def test_score_response_checks_strategy_tools_answer_and_source_page():
    case = _case("expense-deadline", "Quel est le délai ?")

    result = score_response(case, _matching_response())

    assert result.passed
    assert result.checks.strategy
    assert result.checks.tools
    assert result.checks.answer
    assert result.checks.sources


def test_score_response_fails_when_route_tools_or_citation_are_wrong():
    case = _case("expense-deadline", "Quel est le délai ?")
    response = AgentResponse(
        answer="La note doit être soumise dans les dix jours ouvrés.",
        strategy="mcp",
        tools_used=("calculate",),
        sources=(SourceReference("manuel.pdf", 4),),
    )

    result = score_response(case, response)

    assert not result.passed
    assert result.checks.answer
    assert not result.checks.strategy
    assert not result.checks.tools
    assert not result.checks.sources


def test_telework_abstention_accepts_specific_missing_information_answer():
    case = next(
        case
        for case in load_evaluation_cases()
        if case.identifier == "abstention-telework-policy"
    )
    response = AgentResponse(
        answer=(
            "Je n'ai trouvé aucune information spécifique concernant "
            "la politique de télétravail de l'entreprise."
        ),
        strategy="rag",
        tools_used=("search_documents",),
        sources=(),
    )

    result = score_response(case, response)

    assert result.passed


def test_run_evaluation_records_errors_and_reports_progress():
    class FakeAgent:
        async def ask(self, question):
            if question == "fail":
                raise RuntimeError("échec simulé")
            return _matching_response()

    cases = (
        _case("first", "fail"),
        _case("second", "success"),
    )
    progress: list[tuple[str, int, int]] = []

    report = asyncio.run(
        run_evaluation(
            cases,
            agent_factory=FakeAgent,
            on_progress=lambda result, completed, total: progress.append(
                (result.case.identifier, completed, total)
            ),
        )
    )

    assert report.total_count == 2
    assert report.passed_count == 1
    assert report.failed_count == 1
    assert report.results[0].error == "échec simulé"
    assert report.results[1].passed
    assert progress == [("first", 1, 2), ("second", 2, 2)]
