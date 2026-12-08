import re
from typing import List, Dict, Any

class CodeChunk:
    def __init__(self, content: str, contextualized_content: str, metadata: Dict[str, Any]):
        self.content = content
        self.contextualized_content = contextualized_content
        self.metadata = metadata

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "contextualized_content": self.contextualized_content,
            "metadata": self.metadata
        }

class SyntaxAwareChunker:
    """
    Splits source code while preserving semantic syntactic units (classes, functions),
    extracting line boundaries, and enriching each chunk with contextual metadata headers.
    """

    def __init__(self, target_chunk_size: int = 650, chunk_overlap: int = 100):
        self.target_chunk_size = target_chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_file(self, content: str, file_path: str, language: str) -> List[CodeChunk]:
        if not content.strip():
            return []

        lines = content.splitlines(keepends=True)
        total_lines = len(lines)
        
        # 1. Extract file-level imports / dependencies (first ~30 lines of imports)
        import_lines = []
        for line in lines[:40]:
            stripped = line.strip()
            if stripped.startswith(("import ", "from ", "require(", "const {", "import {")):
                import_lines.append(stripped)
        import_context = "; ".join(import_lines[:5]) if import_lines else "None"

        # 2. Identify natural code split points (class/def/export/function)
        split_line_indices = [0]
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if language in ["py", "python"]:
                if stripped.startswith(("def ", "class ", "async def ", "@")):
                    if idx > 0 and idx not in split_line_indices:
                        split_line_indices.append(idx)
            elif language in ["js", "ts", "jsx", "tsx"]:
                if stripped.startswith(("export ", "function ", "class ", "interface ", "type ", "const ")) and ("(" in stripped or "=>" in stripped or "{" in stripped):
                    if idx > 0 and idx not in split_line_indices:
                        split_line_indices.append(idx)
            elif stripped.startswith(("func ", "fn ", "pub fn ", "public class ", "private ", "protected ")):
                if idx > 0 and idx not in split_line_indices:
                    split_line_indices.append(idx)

        if total_lines not in split_line_indices:
            split_line_indices.append(total_lines)

        # 3. Form chunks adhering to target_chunk_size while respecting split points
        chunks: List[CodeChunk] = []
        current_start_line = 0
        current_lines = []
        current_char_count = 0
        current_scope = "module"

        line_idx = 0
        while line_idx < total_lines:
            line = lines[line_idx]
            stripped = line.strip()

            # Track current active scope (e.g. class or function signature)
            if stripped.startswith(("class ", "export class ")):
                current_scope = stripped.split("{")[0].split(":")[0].strip()
            elif stripped.startswith(("def ", "async def ", "function ")):
                current_scope = stripped.split("{")[0].split(":")[0].strip()

            current_lines.append(line)
            current_char_count += len(line)

            # Check if we reached a split point or exceeded target size
            is_split_point = (line_idx + 1) in split_line_indices
            is_oversized = current_char_count >= self.target_chunk_size

            if (is_split_point and current_char_count >= (self.target_chunk_size // 2)) or is_oversized or (line_idx == total_lines - 1):
                raw_chunk_text = "".join(current_lines)
                start_line_num = current_start_line + 1
                end_line_num = line_idx + 1

                # Anthropic-style Contextual Retrieval header:
                # Provides the embedding model and LLM with exact hierarchical coordinates
                context_header = (
                    f"// File: {file_path} (Lines {start_line_num}-{end_line_num})\n"
                    f"// Scope: {current_scope} | Imports: {import_context}\n"
                )
                contextualized_text = f"{context_header}\n{raw_chunk_text}"

                metadata = {
                    "file_path": file_path,
                    "language": language,
                    "start_line": start_line_num,
                    "end_line": end_line_num,
                    "scope": current_scope,
                    "char_count": len(raw_chunk_text)
                }

                chunks.append(CodeChunk(
                    content=raw_chunk_text,
                    contextualized_content=contextualized_text,
                    metadata=metadata
                ))

                # Reset for next chunk with small overlap if available
                current_start_line = line_idx + 1
                current_lines = []
                current_char_count = 0

            line_idx += 1

        return chunks
