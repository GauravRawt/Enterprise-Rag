"""
Structure-aware chunker for prose documents (Markdown, plain text, PDF-extracted text).

- Markdown: split on ATX headings (`#`..`######`, ignoring headings inside ``` fences); each chunk
  carries its heading breadcrumb (e.g. "Install > Docker") as `section`.
- Plain text: grouped by blank-line separated paragraphs.
- PDF: adapters emit pages separated by a line containing only a form feed (`\\f`); every chunk
  records its 1-based `page`.

Sections larger than the target are split on paragraph boundaries, then on line boundaries, so a
chunk never cuts a line in half. Output dicts have the same shape as `SyntaxAwareChunker` output
(`content`, `contextualized_content`, `metadata` with `file_path/start_line/end_line/scope`), so the
rest of the pipeline treats code and documents uniformly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

PAGE_BREAK = "\f"
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def _is_page_break(line: str) -> bool:
    # NB: plain str.strip() would remove the "\f" itself (it counts as whitespace)
    return line.strip(" \t\r") == PAGE_BREAK


@dataclass
class _Block:
    """A run of consecutive lines that belong to the same section/page."""

    start: int  # 1-based line number of first line
    lines: List[str] = field(default_factory=list)
    section: str = ""
    page: Optional[int] = None


class DocumentChunker:
    def __init__(self, target_chunk_size: int = 1200, chunk_overlap: int = 150):
        self.target_chunk_size = max(200, target_chunk_size)
        self.chunk_overlap = max(0, min(chunk_overlap, self.target_chunk_size // 3))

    def chunk_document(self, content: str, file_path: str, language: str) -> List[Dict[str, Any]]:
        if not content.strip():
            return []
        language = (language or "text").lower()
        lines = content.split("\n")
        if language == "markdown":
            blocks = self._markdown_blocks(lines)
        else:
            blocks = self._page_blocks(lines)

        chunks: List[Dict[str, Any]] = []
        for block in blocks:
            for start, piece_lines in self._split_block(block):
                text = "\n".join(piece_lines).strip("\n")
                if not text.strip():
                    continue
                end = start + len(piece_lines) - 1
                chunks.append(self._make_chunk(text, file_path, language, start, end, block))
        for idx, chunk in enumerate(chunks):
            chunk["metadata"]["section_index"] = idx
        return chunks

    # ------------------------------------------------------------------ block builders
    def _markdown_blocks(self, lines: List[str]) -> List[_Block]:
        blocks: List[_Block] = []
        heading_stack: List[str] = []
        current = _Block(start=1, section="")
        in_fence = False
        for idx, line in enumerate(lines, start=1):
            if _FENCE_RE.match(line):
                in_fence = not in_fence
            match = None if in_fence else _HEADING_RE.match(line)
            if match:
                if any(l.strip() for l in current.lines):
                    blocks.append(current)
                level = len(match.group(1))
                heading_stack = heading_stack[: level - 1] + [match.group(2).strip()]
                current = _Block(start=idx, section=" > ".join(heading_stack))
            current.lines.append(line)
        if any(l.strip() for l in current.lines):
            blocks.append(current)
        return blocks

    def _page_blocks(self, lines: List[str]) -> List[_Block]:
        has_pages = any(_is_page_break(l) for l in lines)
        page = 1 if has_pages else None
        blocks: List[_Block] = []
        current = _Block(start=1, page=page)
        for idx, line in enumerate(lines, start=1):
            if _is_page_break(line):
                if any(l.strip() for l in current.lines):
                    blocks.append(current)
                page = (page or 0) + 1
                current = _Block(start=idx + 1, page=page)
                continue
            current.lines.append(line)
        if any(l.strip() for l in current.lines):
            blocks.append(current)
        return blocks

    # ------------------------------------------------------------------ splitting
    def _split_block(self, block: _Block) -> List[tuple]:
        """Yield (start_line, lines) pieces <= target size, preferring paragraph boundaries."""
        total = sum(len(l) + 1 for l in block.lines)
        if total <= self.target_chunk_size:
            return [(block.start, block.lines)]

        pieces: List[tuple] = []
        cur: List[str] = []
        cur_start = block.start
        cur_chars = 0
        for offset, line in enumerate(block.lines):
            line_no = block.start + offset
            line_len = len(line) + 1
            paragraph_break = not line.strip()
            if cur and cur_chars + line_len > self.target_chunk_size:
                pieces.append((cur_start, cur))
                carry = self._overlap_tail(cur)
                cur = carry
                cur_start = line_no - len(carry)
                cur_chars = sum(len(c) + 1 for c in carry)
            cur.append(line)
            cur_chars += line_len
            # Close at a paragraph break once we are reasonably full
            if paragraph_break and cur_chars >= self.target_chunk_size * 0.6:
                pieces.append((cur_start, cur))
                cur, cur_chars, cur_start = [], 0, line_no + 1
        if any(l.strip() for l in cur):
            pieces.append((cur_start, cur))
        return pieces

    def _overlap_tail(self, lines: List[str]) -> List[str]:
        if self.chunk_overlap == 0:
            return []
        tail: List[str] = []
        chars = 0
        for line in reversed(lines[1:]):
            if chars + len(line) + 1 > self.chunk_overlap:
                break
            tail.insert(0, line)
            chars += len(line) + 1
        return tail

    @staticmethod
    def _make_chunk(
        text: str, file_path: str, language: str, start: int, end: int, block: _Block
    ) -> Dict[str, Any]:
        scope = block.section or (f"page {block.page}" if block.page else "document")
        header_parts = [f"// Document: {file_path} (Lines {start}-{end})"]
        if block.section:
            header_parts.append(f"// Section: {block.section}")
        if block.page:
            header_parts.append(f"// Page: {block.page}")
        metadata: Dict[str, Any] = {
            "file_path": file_path,
            "language": language,
            "start_line": start,
            "end_line": end,
            "scope": scope,
            "char_count": len(text),
            "section": block.section,
        }
        if block.page:
            metadata["page"] = block.page
        return {
            "content": text,
            "contextualized_content": "\n".join(header_parts) + "\n\n" + text,
            "metadata": metadata,
        }
