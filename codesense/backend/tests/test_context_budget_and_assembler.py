"""Phase 3 tests: TokenBudgetManager and ContextAssembler (merging, line-boundary truncation, dropping)."""

from __future__ import annotations

from app.services.context.context_assembler import TRUNCATION_MARKER, ContextAssembler
from app.services.context.token_budget import TokenBudgetManager, TokenCounter


def test_token_budget_never_exceeds_window_and_redistributes_surplus():
    counter = TokenCounter(use_tiktoken=False)
    mgr = TokenBudgetManager(counter=counter)

    for model in ("llama-3.3-70b-versatile", "gpt-4o-mini", "claude-3-5-sonnet", "ollama", "offline"):
        nominal = mgr.allocate(model)
        assert nominal.total_allocated <= nominal.context_window
        assert nominal.output_reserve > 0

        # When fixed sections use very few tokens, surplus is redistributed to retrieved_chunks
        tight = mgr.allocate(
            model,
            actual_usage={
                "system": 50,
                "guardrails": 0,
                "ltm": 10,
                "stm_summary": 0,
                "stm_turns": 0,
                "graph_context": 0,
            },
        )
        assert tight.total_allocated <= tight.context_window
        assert tight.redistributed_surplus > 0
        assert tight.retrieved_chunks > nominal.retrieved_chunks


def test_context_assembler_merges_overlapping_chunks_without_duplicating_lines():
    counter = TokenCounter(use_tiktoken=False)
    assembler = ContextAssembler(counter=counter)

    chunks = [
        {
            "id": "chk_a",
            "final_score": 0.9,
            "content": "line1\nline2\nline3\nline4",
            "metadata": {"file_path": "pkg/mod.py", "start_line": 1, "end_line": 4, "scope": "fn", "language": "python"},
        },
        {
            "id": "chk_b",
            "final_score": 0.8,
            "content": "line3\nline4\nline5\nline6",
            "metadata": {"file_path": "pkg/mod.py", "start_line": 3, "end_line": 6, "scope": "fn", "language": "python"},
        },
    ]

    ctx = assembler.assemble(chunks, token_budget=500)
    assert len(ctx.blocks) == 1
    blk = ctx.blocks[0]
    assert (blk.start_line, blk.end_line) == (1, 6)
    assert blk.content.splitlines() == ["line1", "line2", "line3", "line4", "line5", "line6"]
    assert "[pkg/mod.py:1-6]" in ctx.text
    assert set(blk.chunk_ids) == {"chk_a", "chk_b"}


def test_context_assembler_drops_lowest_ranked_first_and_truncates_at_line_boundary():
    counter = TokenCounter(use_tiktoken=False)
    assembler = ContextAssembler(counter=counter)

    high_lines = [f"high_importance_statement_{i:02d} = compute({i})" for i in range(1, 25)]
    low_lines = [f"low_importance_statement_{i:02d} = noop({i})" for i in range(1, 25)]

    chunks = [
        {
            "id": "chk_low",
            "final_score": 0.10,
            "content": "\n".join(low_lines),
            "metadata": {"file_path": "low.py", "start_line": 1, "end_line": 24, "scope": "low", "language": "python"},
        },
        {
            "id": "chk_high",
            "final_score": 0.95,
            "content": "\n".join(high_lines),
            "metadata": {"file_path": "high.py", "start_line": 1, "end_line": 24, "scope": "high", "language": "python"},
        },
    ]

    # Budget large enough for partial high_lines, too small for both
    ctx = assembler.assemble(chunks, token_budget=120)
    assert ctx.tokens_used <= 120
    assert len(ctx.blocks) == 1
    assert ctx.blocks[0].file_path == "high.py"
    assert ctx.dropped_count == 1
    assert ctx.blocks[0].truncated is True
    assert TRUNCATION_MARKER in ctx.blocks[0].content

    # Every line before the truncation marker must be an intact original line (no mid-line chop)
    body_lines = ctx.blocks[0].content.splitlines()
    assert body_lines[-1] == TRUNCATION_MARKER
    for line in body_lines[:-1]:
        assert line in high_lines
