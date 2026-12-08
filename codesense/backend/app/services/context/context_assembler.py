"""
ContextAssembler: deduplicates & merges overlapping file spans, orders by relevance grouped by file,
and trims strictly at line boundaries within the allocated token budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.services.context.token_budget import TokenCounter

TRUNCATION_MARKER = "… (truncated)"


@dataclass
class AssembledBlock:
    file_path: str
    start_line: int
    end_line: int
    scope: str
    language: str
    score: float
    content: str
    rendered: str
    tokens: int
    chunk_ids: List[str] = field(default_factory=list)
    graph_path: Optional[str] = None
    truncated: bool = False

    def to_citation(self, idx: int) -> Dict[str, Any]:
        return {
            "id": idx,
            "ref": f"[{self.file_path}:{self.start_line}-{self.end_line}]",
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "scope": self.scope,
            "language": self.language,
            "score": round(self.score, 6),
            "chunk_ids": list(self.chunk_ids),
            "graph_path": self.graph_path,
            "preview": self.content[:350],
        }


@dataclass
class AssembledContext:
    text: str
    blocks: List[AssembledBlock]
    citations: List[Dict[str, Any]]
    tokens_used: int
    budget: int
    dropped_count: int


def _merge_line_contents(
    base_content: str,
    base_start: int,
    base_end: int,
    other_content: str,
    other_start: int,
    other_end: int,
) -> tuple[str, int, int]:
    """
    Merge two overlapping or adjacent chunks from the same file without duplicating overlapping lines.
    Assumes `base_start <= other_start`.
    """
    base_lines = base_content.splitlines()
    other_lines = other_content.splitlines()

    if other_end <= base_end:
        return base_content, base_start, base_end

    overlap_lines = max(0, base_end - other_start + 1)
    if overlap_lines < len(other_lines):
        merged_lines = base_lines + other_lines[overlap_lines:]
    else:
        merged_lines = base_lines

    return "\n".join(merged_lines), base_start, max(base_end, other_end)


class ContextAssembler:
    """Merges overlapping chunks, formats `[file_path:start-end]` blocks, and trims to budget."""

    def __init__(self, counter: Optional[TokenCounter] = None):
        self.counter = counter or TokenCounter()

    def merge_overlapping_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Group chunks by `file_path` and merge overlapping or contiguous line spans (`s2 <= e1 + 1`).
        Preserves the highest relevance score, graph_path, and all contributing chunk IDs.
        """
        if not chunks:
            return []

        by_file: Dict[str, List[Dict[str, Any]]] = {}
        for c in chunks:
            meta = c.get("metadata") or {}
            fp = str(meta.get("file_path") or c.get("file_path") or "unknown")
            by_file.setdefault(fp, []).append(c)

        merged_all: List[Dict[str, Any]] = []
        for fp, file_chunks in by_file.items():
            # Sort by start_line ASC, then end_line DESC
            normalized = []
            for c in file_chunks:
                meta = dict(c.get("metadata") or {})
                start_line = int(meta.get("start_line") or c.get("start_line") or 1)
                end_line = int(meta.get("end_line") or c.get("end_line") or start_line)
                score = float(c.get("final_score", c.get("rrf_score", 0.0)))
                normalized.append(
                    {
                        "id": str(c.get("id", "")),
                        "file_path": fp,
                        "start_line": start_line,
                        "end_line": max(start_line, end_line),
                        "scope": str(meta.get("scope") or "module"),
                        "language": str(meta.get("language") or "text"),
                        "content": c.get("content") or "",
                        "score": score,
                        "chunk_ids": [str(c.get("id"))] if c.get("id") else [],
                        "graph_path": c.get("graph_path"),
                    }
                )
            normalized.sort(key=lambda x: (x["start_line"], -x["end_line"]))

            file_merged: List[Dict[str, Any]] = []
            for item in normalized:
                if not file_merged:
                    file_merged.append(item)
                    continue
                prev = file_merged[-1]
                # Exact duplicate or overlapping / adjacent lines
                if item["start_line"] <= prev["end_line"] + 1:
                    new_content, new_start, new_end = _merge_line_contents(
                        prev["content"],
                        prev["start_line"],
                        prev["end_line"],
                        item["content"],
                        item["start_line"],
                        item["end_line"],
                    )
                    prev["content"] = new_content
                    prev["start_line"] = new_start
                    prev["end_line"] = new_end
                    prev["score"] = max(prev["score"], item["score"])
                    for cid in item["chunk_ids"]:
                        if cid not in prev["chunk_ids"]:
                            prev["chunk_ids"].append(cid)
                    if not prev.get("graph_path") and item.get("graph_path"):
                        prev["graph_path"] = item["graph_path"]
                    if prev["scope"] == "module" and item["scope"] != "module":
                        prev["scope"] = item["scope"]
                else:
                    file_merged.append(item)

            merged_all.extend(file_merged)

        # Rank merged blocks by score DESC, keeping determinism on ties
        merged_all.sort(key=lambda b: (-b["score"], b["file_path"], b["start_line"]))
        return merged_all

    def _render_block(
        self,
        *,
        file_path: str,
        start_line: int,
        end_line: int,
        scope: str,
        language: str,
        content: str,
        graph_path: Optional[str] = None,
    ) -> str:
        header = f"[{file_path}:{start_line}-{end_line}] (scope: {scope})"
        if graph_path:
            header += f"\nGraph Path: {graph_path}"
        lang_tag = language if language and language != "text" else ""
        return f"{header}\n```{lang_tag}\n{content}\n```"

    def _fit_line_boundary(
        self,
        item: Dict[str, Any],
        max_tokens: int,
    ) -> Optional[AssembledBlock]:
        """Truncate a single block strictly at a line boundary so it fits within `max_tokens`."""
        lines = item["content"].splitlines()
        if not lines:
            return None

        # Binary search max number of lines that fit with header + truncation marker
        lo, hi = 1, len(lines)
        best_k = 0
        best_rendered = ""
        best_tokens = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate_body = "\n".join(lines[:mid]) + f"\n{TRUNCATION_MARKER}"
            cand_end = item["start_line"] + mid - 1
            rendered = self._render_block(
                file_path=item["file_path"],
                start_line=item["start_line"],
                end_line=cand_end,
                scope=item["scope"],
                language=item["language"],
                content=candidate_body,
                graph_path=item.get("graph_path"),
            )
            toks = self.counter.count(rendered)
            if toks <= max_tokens:
                best_k = mid
                best_rendered = rendered
                best_tokens = toks
                lo = mid + 1
            else:
                hi = mid - 1

        if best_k == 0:
            return None

        truncated_body = "\n".join(lines[:best_k]) + f"\n{TRUNCATION_MARKER}"
        return AssembledBlock(
            file_path=item["file_path"],
            start_line=item["start_line"],
            end_line=item["start_line"] + best_k - 1,
            scope=item["scope"],
            language=item["language"],
            score=item["score"],
            content=truncated_body,
            rendered=best_rendered,
            tokens=best_tokens,
            chunk_ids=list(item["chunk_ids"]),
            graph_path=item.get("graph_path"),
            truncated=True,
        )

    def assemble(
        self,
        chunks: List[Dict[str, Any]],
        *,
        token_budget: int,
    ) -> AssembledContext:
        """
        Merge overlapping chunks, select highest-ranked blocks that fit in `token_budget`
        (dropping lowest-ranked chunks first, truncating only at line boundaries if needed),
        and group final blocks by file while preserving top-file relevance order.
        """
        merged = self.merge_overlapping_chunks(chunks)
        if not merged or token_budget <= 0:
            return AssembledContext(
                text="",
                blocks=[],
                citations=[],
                tokens_used=0,
                budget=max(0, token_budget),
                dropped_count=len(merged),
            )

        selected: List[AssembledBlock] = []
        used_tokens = 0
        dropped = 0
        separator_tokens = 2

        for idx, item in enumerate(merged):
            rendered = self._render_block(
                file_path=item["file_path"],
                start_line=item["start_line"],
                end_line=item["end_line"],
                scope=item["scope"],
                language=item["language"],
                content=item["content"],
                graph_path=item.get("graph_path"),
            )
            block_tokens = self.counter.count(rendered)
            needed = block_tokens + (separator_tokens if selected else 0)

            if used_tokens + needed <= token_budget:
                selected.append(
                    AssembledBlock(
                        file_path=item["file_path"],
                        start_line=item["start_line"],
                        end_line=item["end_line"],
                        scope=item["scope"],
                        language=item["language"],
                        score=item["score"],
                        content=item["content"],
                        rendered=rendered,
                        tokens=block_tokens,
                        chunk_ids=list(item["chunk_ids"]),
                        graph_path=item.get("graph_path"),
                        truncated=False,
                    )
                )
                used_tokens += needed
            else:
                remaining = token_budget - used_tokens - (separator_tokens if selected else 0)
                if remaining >= 24:
                    fitted = self._fit_line_boundary(item, remaining)
                    if fitted is not None:
                        selected.append(fitted)
                        used_tokens += fitted.tokens + (separator_tokens if len(selected) > 1 else 0)
                        dropped += len(merged) - idx - 1
                        break
                dropped += len(merged) - idx
                break

        # Group selected blocks by file_path ordered by each file's max relevance score
        file_best_score: Dict[str, float] = {}
        for b in selected:
            file_best_score[b.file_path] = max(file_best_score.get(b.file_path, -1.0), b.score)

        selected.sort(key=lambda b: (-file_best_score[b.file_path], b.file_path, b.start_line))

        text = "\n\n".join(b.rendered for b in selected)
        actual_tokens = self.counter.count(text) if text else 0
        citations = [b.to_citation(i) for i, b in enumerate(selected, start=1)]

        return AssembledContext(
            text=text,
            blocks=selected,
            citations=citations,
            tokens_used=actual_tokens,
            budget=token_budget,
            dropped_count=dropped,
        )
