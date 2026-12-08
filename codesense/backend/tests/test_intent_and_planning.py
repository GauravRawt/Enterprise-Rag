"""Phase 3 tests: IntentClassifier, table-driven RetrievalPlanner, and QueryRewriter."""

from __future__ import annotations

import pytest

from app.services.retrieval.query_rewriter import QueryRewriter
from tests.conftest import ingest_repo


@pytest.mark.parametrize(
    "question,expected_intent,expected_strategy",
    [
        ("where is format_name defined", "symbol_lookup", "hybrid"),
        ("what calls helper", "architecture_dependency", "graph_first"),
        ("explain how User.greet works", "code_explanation", "hybrid"),
        ("what does the README say about setup", "doc_qa", "vector_only"),
        ("compare BaseClient and ApiClient", "comparative_multi_hop", "hybrid_plus_graph"),
    ],
)
def test_intent_and_strategy_routing_table(
    client, tokens, sample_repo, question, expected_intent, expected_strategy
):
    ingested = ingest_repo(client, tokens["developer"], sample_repo.url)
    source_id = ingested["source_id"]
    container = client.app.state.container
    tenant_id = "ten_default"

    intent_res = container.intent_classifier.classify(tenant_id, source_id, question)
    assert intent_res.intent == expected_intent, f"signals={intent_res.signals}"

    plan = container.retrieval_planner.plan(question, intent_res)
    assert plan.strategy == expected_strategy
    if expected_intent == "symbol_lookup":
        assert plan.alpha < 0.5  # BM25-leaning
        assert plan.symbol_boost is True
    if expected_intent == "comparative_multi_hop":
        assert len(plan.sub_queries) >= 2


def test_query_rewriter_resolves_followup_coreference_and_expands_identifiers():
    rewriter = QueryRewriter(llm_provider=None)
    recent = [
        {"role": "user", "content": "Where is `format_name` defined?"},
        {
            "role": "assistant",
            "content": "`format_name` is defined in `pkg/utils.py`.",
            "citations": [{"file_path": "pkg/utils.py", "scope": "def format_name(n)"}],
        },
    ]

    result = rewriter.rewrite("what about its callers?", recent_messages=recent)
    assert result.was_rewritten is True
    assert "format_name" in result.rewritten
    assert result.resolved_entity == "format_name"
    assert "format" in result.expansions or "name" in result.expansions

    # Standalone query without follow-up pronouns is left untouched
    standalone = rewriter.rewrite("explain BaseClient inheritance", recent_messages=recent)
    assert standalone.was_rewritten is False
    assert "base" in standalone.expansions
    assert "client" in standalone.expansions
