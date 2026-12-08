"""
Syntax-aware source code chunker (preserved from Code-Sense v2.0, refactored for v3.0).

Splits files at natural syntactic boundaries (class / def / function / export), keeps exact line
ranges for grounded `[file_path:start-end]` citations, and prefixes every chunk with an
Anthropic-style "contextual retrieval" header (file, line range, scope, imports).

v3.0 changes vs v2.0:
- `chunk_overlap` is now honoured: when a chunk is cut because it grew past the target size
  (i.e. *not* at a syntactic boundary), the trailing lines (up to `chunk_overlap` characters) are
  repeated at the start of the next chunk so a statement is never split without context.
  Chunks that end at a syntactic boundary get no overlap (the next unit starts clean).
- Split-point lookups use a set (v2 used list membership, which was O(n^2) on large files).
- Whitespace-only chunks are dropped.
"""

from __future__ import annotations

from typing import Any, Dict, List


class CodeChunk:
    def __init__(self, content: str, contextualized_content: str, metadata: Dict[str, Any]):
        self.content = content
        self.contextualized_content = contextualized_content
        self.metadata = metadata

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "contextualized_content": self.contextualized_content,
            "metadata": self.metadata,
        }


_PY_LANGS = {"py", "python"}
_JS_LANGS = {"js", "ts", "jsx", "tsx", "javascript", "typescript"}


class SyntaxAwareChunker:
    """
    Splits source code while preserving semantic syntactic units (classes, functions),
    extracting line boundaries, and enriching each chunk with contextual metadata headers.
    """

    def __init__(self, target_chunk_size: int = 650, chunk_overlap: int = 100):
        if target_chunk_size <= 0:
            raise ValueError("target_chunk_size must be positive")
        self.target_chunk_size = target_chunk_size
        self.chunk_overlap = max(0, min(chunk_overlap, target_chunk_size // 2))

    @staticmethod
    def _is_split_line(stripped: str, language: str) -> bool:
        if language in _PY_LANGS:
            return stripped.startswith(("def ", "class ", "async def ", "@"))
        if language in _JS_LANGS:
            return stripped.startswith(
                ("export ", "function ", "class ", "interface ", "type ", "const ")
            ) and ("(" in stripped or "=>" in stripped or "{" in stripped)
        return stripped.startswith(("func ", "fn ", "pub fn ", "public class ", "private ", "protected "))

    def chunk_file(self, content: str, file_path: str, language: str) -> List[CodeChunk]:
        if not content.strip():
            return []

        language = (language or "text").lower()
        lines = content.splitlines(keepends=True)
        total_lines = len(lines)

        # 1. File-level imports / dependencies (first ~40 lines)
        import_lines = []
        for line in lines[:40]:
            stripped = line.strip()
            if stripped.startswith(("import ", "from ", "require(", "const {", "import {")):
                import_lines.append(stripped)
        import_context = "; ".join(import_lines[:5]) if import_lines else "None"

        # 2. Natural split points (0-based index of the line that *starts* a new unit)
        split_points = {0, total_lines}
        for idx, line in enumerate(lines):
            if idx > 0 and self._is_split_line(line.strip(), language):
                split_points.add(idx)

        # 3. Accumulate lines into chunks respecting split points and target size
        chunks: List[CodeChunk] = []
        current_start = 0  # 0-based index of first line in current chunk
        current_lines: List[str] = []
        current_chars = 0
        current_scope = "module"

        for line_idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith(("class ", "export class ")):
                current_scope = stripped.split("{")[0].split(":")[0].strip()
            elif stripped.startswith(("def ", "async def ", "function ")):
                current_scope = stripped.split("{")[0].split(":")[0].strip()

            current_lines.append(line)
            current_chars += len(line)

            next_is_split = (line_idx + 1) in split_points
            is_oversized = current_chars >= self.target_chunk_size
            is_last = line_idx == total_lines - 1
            if not ((next_is_split and current_chars >= self.target_chunk_size // 2) or is_oversized or is_last):
                continue

            raw_text = "".join(current_lines)
            start_line_num = current_start + 1
            end_line_num = line_idx + 1
            if raw_text.strip():
                header = (
                    f"// File: {file_path} (Lines {start_line_num}-{end_line_num})\n"
                    f"// Scope: {current_scope} | Imports: {import_context}\n"
                )
                chunks.append(
                    CodeChunk(
                        content=raw_text,
                        contextualized_content=f"{header}\n{raw_text}",
                        metadata={
                            "file_path": file_path,
                            "language": language,
                            "start_line": start_line_num,
                            "end_line": end_line_num,
                            "scope": current_scope,
                            "char_count": len(raw_text),
                        },
                    )
                )

            # Carry an overlap tail only when we cut mid-unit because of size
            carry: List[str] = []
            if is_oversized and not next_is_split and not is_last and self.chunk_overlap > 0:
                carried_chars = 0
                for prev in reversed(current_lines[1:]):  # never carry the whole chunk
                    if carried_chars + len(prev) > self.chunk_overlap:
                        break
                    carry.insert(0, prev)
                    carried_chars += len(prev)

            current_lines = carry
            current_chars = sum(len(c) for c in carry)
            current_start = line_idx + 1 - len(carry)

        return chunks
