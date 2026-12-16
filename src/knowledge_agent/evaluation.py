import json
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from httpx import HTTPError
from ollama import ResponseError

from knowledge_agent.agent.orchestrator import (
    AgentOrchestrator,
    AgentResponse,
    AgentStrategy,
)
from knowledge_agent.config import ROOT_DIR

EvaluationCategory = Literal["rag", "mcp", "hybrid", "abstention"]
EVALUATION_CASES_PATH = ROOT_DIR / "evaluation" / "scenarios.json"
AgentFactory = Callable[[], AgentOrchestrator]
ProgressCallback = Callable[["EvaluationResult", int, int], None]


@dataclass(frozen=True)
class EvaluationCase:
    identifier: str
    category: EvaluationCategory
    question: str
    expected_strategy: AgentStrategy
    expected_tools: tuple[str, ...]
    answer_contains_any: tuple[str, ...]
    expected_source_pages: tuple[int, ...]


@dataclass(frozen=True)
class EvaluationChecks:
    strategy: bool
    tools: bool
    answer: bool
    sources: bool

    @property
    def passed(self) -> bool:
        return all((self.strategy, self.tools, self.answer, self.sources))


@dataclass(frozen=True)
class EvaluationResult:
    case: EvaluationCase
    response: AgentResponse | None
    checks: EvaluationChecks
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and self.checks.passed


@dataclass(frozen=True)
class EvaluationReport:
    results: tuple[EvaluationResult, ...]

    @property
    def total_count(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(result.passed for result in self.results)

    @property
    def failed_count(self) -> int:
        return self.total_count - self.passed_count


def _required_string(
    values: dict[str, object],
    field: str,
    case_number: int,
) -> str:
    value = values.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Le scénario {case_number} doit avoir un champ texte « {field} »."
        )
    return value.strip()


def _required_string_list(
    values: dict[str, object],
    field: str,
    case_number: int,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    value = values.get(field)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip()
        for item in value
    ):
        raise ValueError(
            f"Le champ « {field} » du scénario {case_number} "
            "doit être une liste de textes."
        )
    if not value and not allow_empty:
        raise ValueError(
            f"Le champ « {field} » du scénario {case_number} ne peut pas être vide."
        )
    return tuple(item.strip() for item in value)


def _parse_strategy(value: str, case_number: int) -> AgentStrategy:
    if value == "rag":
        return "rag"
    if value == "mcp":
        return "mcp"
    if value == "hybrid":
        return "hybrid"
    if value == "none":
        return "none"
    raise ValueError(
        f"Stratégie inconnue « {value} » dans le scénario {case_number}."
    )


def _parse_category(value: str, case_number: int) -> EvaluationCategory:
    if value == "rag":
        return "rag"
    if value == "mcp":
        return "mcp"
    if value == "hybrid":
        return "hybrid"
    if value == "abstention":
        return "abstention"
    raise ValueError(
        f"Catégorie inconnue « {value} » dans le scénario {case_number}."
    )


def _required_pages(
    values: dict[str, object],
    case_number: int,
) -> tuple[int, ...]:
    value = values.get("expected_source_pages")
    if not isinstance(value, list) or any(
        type(page) is not int or page < 1
        for page in value
    ):
        raise ValueError(
            f"Le champ « expected_source_pages » du scénario {case_number} "
            "doit être une liste de numéros de page positifs."
        )
    return tuple(value)


def load_evaluation_cases(
    path: Path = EVALUATION_CASES_PATH,
) -> tuple[EvaluationCase, ...]:
    """Charge et valide les scénarios d'évaluation depuis le fichier JSON."""

    raw_cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Le fichier d'évaluation doit contenir une liste non vide.")

    cases: list[EvaluationCase] = []
    seen_identifiers: set[str] = set()

    for case_number, raw_case in enumerate(raw_cases, start=1):
        if not isinstance(raw_case, dict):
            raise TypeError(
                f"Le scénario {case_number} doit être un objet JSON."
            )

        identifier = _required_string(raw_case, "id", case_number)
        if identifier in seen_identifiers:
            raise ValueError(f"Identifiant de scénario répété : {identifier}.")
        seen_identifiers.add(identifier)

        category = _parse_category(
            _required_string(raw_case, "category", case_number),
            case_number,
        )
        strategy = _parse_strategy(
            _required_string(raw_case, "expected_strategy", case_number),
            case_number,
        )

        cases.append(
            EvaluationCase(
                identifier=identifier,
                category=category,
                question=_required_string(raw_case, "question", case_number),
                expected_strategy=strategy,
                expected_tools=_required_string_list(
                    raw_case,
                    "expected_tools",
                    case_number,
                ),
                answer_contains_any=_required_string_list(
                    raw_case,
                    "answer_contains_any",
                    case_number,
                ),
                expected_source_pages=_required_pages(raw_case, case_number),
            )
        )

    return tuple(cases)


def _normalize_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    without_accents = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    return " ".join(without_accents.split())


def score_response(
    case: EvaluationCase,
    response: AgentResponse,
) -> EvaluationResult:
    """Compare une réponse aux critères déclarés du scénario."""

    normalized_answer = _normalize_text(response.answer)
    answer_passed = any(
        _normalize_text(expected) in normalized_answer
        for expected in case.answer_contains_any
    )
    expected_tools = set(case.expected_tools)
    actual_tools = set(response.tools_used)
    tools_passed = (
        expected_tools == actual_tools
        and len(response.tools_used) == len(case.expected_tools)
    )
    expected_pages = set(case.expected_source_pages)
    actual_pages = {source.page for source in response.sources}

    return EvaluationResult(
        case=case,
        response=response,
        checks=EvaluationChecks(
            strategy=response.strategy == case.expected_strategy,
            tools=tools_passed,
            answer=answer_passed,
            sources=not expected_pages or bool(expected_pages & actual_pages),
        ),
    )


async def run_evaluation(
    cases: Sequence[EvaluationCase] | None = None,
    *,
    agent_factory: AgentFactory = AgentOrchestrator,
    on_progress: ProgressCallback | None = None,
) -> EvaluationReport:
    """Exécute les scénarios en série avec une seule instance d'agent."""

    selected_cases = (
        load_evaluation_cases()
        if cases is None
        else tuple(cases)
    )
    if not selected_cases:
        raise ValueError("Il faut au moins un scénario à évaluer.")

    agent = agent_factory()
    results: list[EvaluationResult] = []

    for index, case in enumerate(selected_cases, start=1):
        try:
            response = await agent.ask(case.question)
        except (HTTPError, OSError, ResponseError, RuntimeError, TimeoutError) as error:
            result = EvaluationResult(
                case=case,
                response=None,
                checks=EvaluationChecks(
                    strategy=False,
                    tools=False,
                    answer=False,
                    sources=False,
                ),
                error=str(error),
            )
        else:
            result = score_response(case, response)

        results.append(result)
        if on_progress is not None:
            on_progress(result, index, len(selected_cases))

    return EvaluationReport(results=tuple(results))


def format_evaluation_report(report: EvaluationReport) -> str:
    """Formate un rapport lisible pour la commande CLI."""

    lines = ["Résultats de l'évaluation :"]
    for result in report.results:
        status = "PASS" if result.passed else "FAIL"
        lines.append(f"[{status}] {result.case.identifier} ({result.case.category})")

        if result.error is not None:
            lines.append(f"  Erreur : {result.error}")
            continue

        response = result.response
        if response is None:
            raise ValueError("Un résultat sans réponse doit préciser une erreur.")

        lines.extend(
            [
                (
                    f"  Stratégie : {response.strategy} "
                    f"({'OK' if result.checks.strategy else 'ÉCHEC'})"
                ),
                (
                    f"  Outils : {', '.join(response.tools_used)} "
                    f"({'OK' if result.checks.tools else 'ÉCHEC'})"
                ),
                (
                    f"  Faits attendus : "
                    f"{'OK' if result.checks.answer else 'ÉCHEC'}"
                ),
                (
                    f"  Pages sources : "
                    f"{'OK' if result.checks.sources else 'ÉCHEC'}"
                ),
                "  Réponse :",
            ]
        )
        lines.extend(f"    {line}" for line in response.answer.splitlines())

    lines.append(
        f"Score global : {report.passed_count}/{report.total_count} scénarios réussis."
    )
    return "\n".join(lines)
