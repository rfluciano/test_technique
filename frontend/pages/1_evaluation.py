import asyncio

import streamlit as st

from knowledge_agent.evaluation import (
    EvaluationReport,
    EvaluationResult,
    load_evaluation_cases,
    run_evaluation,
)

st.set_page_config(page_title="Évaluation de l'agent", layout="wide")
st.title("Évaluation de l'agent")
st.write(
    "Lance les scénarios RAG, MCP, hybrides et d'abstention. "
    "Chaque réponse est comparée aux faits, outils, stratégie et pages attendus."
)
st.info(
    "L'évaluation exécute 10 questions avec le modèle Ollama configuré. "
    "Le temps d'exécution dépend du modèle et de la machine."
)

cases = load_evaluation_cases()
st.caption(f"{len(cases)} scénarios chargés depuis evaluation/scenarios.json.")

if st.button("Lancer l'évaluation", type="primary"):
    progress_bar = st.progress(0.0, text="Préparation des scénarios...")
    latest_result = st.empty()

    def update_progress(
        result: EvaluationResult,
        completed: int,
        total: int,
    ) -> None:
        status = "PASS" if result.passed else "FAIL"
        progress_bar.progress(
            completed / total,
            text=f"{completed}/{total} — {result.case.identifier} — {status}",
        )
        latest_result.caption(
            f"Dernier scénario : {result.case.question}"
        )

    report = asyncio.run(run_evaluation(on_progress=update_progress))
    st.session_state["evaluation_report"] = report

report = st.session_state.get("evaluation_report")
if not isinstance(report, EvaluationReport):
    st.info("Lance l'évaluation pour afficher le rapport.")
else:
    first_metric, second_metric, third_metric = st.columns(3)
    first_metric.metric(
        "Scénarios réussis",
        f"{report.passed_count}/{report.total_count}",
    )
    second_metric.metric("Réussis", report.passed_count)
    third_metric.metric("Échoués", report.failed_count)

    summary = [
        {
            "Statut": "PASS" if result.passed else "FAIL",
            "Scénario": result.case.identifier,
            "Domaine": result.case.category,
            "Stratégie obtenue": (
                result.response.strategy
                if result.response is not None
                else "—"
            ),
        }
        for result in report.results
    ]
    st.dataframe(summary, hide_index=True)

    for result in report.results:
        status = "PASS" if result.passed else "FAIL"
        with st.expander(f"[{status}] {result.case.identifier}"):
            st.markdown(f"**Question :** {result.case.question}")
            if result.error is not None:
                st.error(result.error)
                continue

            response = result.response
            if response is None:
                raise ValueError(
                    "Un résultat sans réponse doit préciser une erreur."
                )

            st.markdown("**Réponse obtenue :**")
            st.markdown(response.answer)
            actual_tools = ", ".join(response.tools_used) or "aucun"
            actual_pages = ", ".join(
                str(source.page)
                for source in response.sources
            ) or "aucune"
            expected_pages = ", ".join(
                str(page)
                for page in result.case.expected_source_pages
            ) or "aucune exigence"
            st.table(
                [
                    {
                        "Contrôle": "Stratégie",
                        "Attendu": result.case.expected_strategy,
                        "Observé": response.strategy,
                        "Réussi": result.checks.strategy,
                    },
                    {
                        "Contrôle": "Outils",
                        "Attendu": ", ".join(result.case.expected_tools),
                        "Observé": actual_tools,
                        "Réussi": result.checks.tools,
                    },
                    {
                        "Contrôle": "Faits attendus",
                        "Attendu": " ou ".join(
                            result.case.answer_contains_any
                        ),
                        "Observé": "Conforme" if result.checks.answer else "Non conforme",
                        "Réussi": result.checks.answer,
                    },
                    {
                        "Contrôle": "Pages sources",
                        "Attendu": expected_pages,
                        "Observé": actual_pages,
                        "Réussi": result.checks.sources,
                    },
                ]
            )
