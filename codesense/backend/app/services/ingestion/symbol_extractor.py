"""
Code symbol extraction (preserved from Code-Sense v2.0): Python via `ast`, JS/TS and other
languages via regex fallbacks. Used to annotate chunks with the symbols they define and to
compute per-source symbol counts. Relationship extraction (imports/calls/inheritance) for the
knowledge graph lives in `code_graph_extractor.py`.
"""

import ast
import re
from typing import Any, Dict, List, Optional

class SymbolExtractor:
    """
    Extracts code symbols (classes, functions, methods, imports)
    from source code files using Python AST and regex-based fallbacks for JS/TS/etc.
    """

    @staticmethod
    def extract_python_symbols(code: str, file_path: str) -> List[Dict[str, Any]]:
        """
        AST-based extraction. v3.0 adds `qualname` (e.g. `User.greet`), `parent_class` for methods,
        and `bases` for classes, while keeping every v2.0 field unchanged.
        """
        symbols: List[Dict[str, Any]] = []
        try:
            tree = ast.parse(code)
        except Exception:
            # Fallback to regex if code is partial or has syntax errors
            return SymbolExtractor._extract_generic_symbols(code, file_path, "python")

        def visit(body: List[ast.stmt], prefix: str, parent_class: Optional[str]) -> None:
            for node in body:
                if isinstance(node, ast.ClassDef):
                    qualname = f"{prefix}{node.name}"
                    methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    symbols.append({
                        "name": node.name,
                        "type": "class",
                        "file_path": file_path,
                        "start_line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                        "signature": f"class {node.name}",
                        "docstring": ast.get_docstring(node) or "",
                        "methods": methods,
                        "qualname": qualname,
                        "bases": [ast.unparse(b) for b in node.bases],
                    })
                    visit(node.body, f"{qualname}.", qualname)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qualname = f"{prefix}{node.name}"
                    symbols.append({
                        "name": node.name,
                        "type": "function",
                        "file_path": file_path,
                        "start_line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                        "signature": f"def {node.name}(...)",
                        "docstring": ast.get_docstring(node) or "",
                        "is_async": isinstance(node, ast.AsyncFunctionDef),
                        "qualname": qualname,
                        "parent_class": parent_class,
                    })
                    visit(node.body, f"{qualname}.", None)
                elif isinstance(node, (ast.If, ast.Try, ast.With, ast.AsyncWith)):
                    # Definitions guarded by `if TYPE_CHECKING:` / `try: ... except ImportError:` etc.
                    for child_body in (getattr(node, "body", []), getattr(node, "orelse", []),
                                       getattr(node, "finalbody", [])):
                        visit(child_body, prefix, parent_class)
                    for handler in getattr(node, "handlers", []):
                        visit(handler.body, prefix, parent_class)

        visit(tree.body, "", None)
        return symbols

    @staticmethod
    def extract_js_ts_symbols(code: str, file_path: str) -> List[Dict[str, Any]]:
        symbols = []
        lines = code.split("\n")
        
        # Regex for JS/TS functions, classes, interfaces
        class_regex = re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z0-9_$]+)")
        interface_regex = re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z0-9_$]+)")
        func_regex = re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z0-9_$]+)")
        arrow_func_regex = re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z0-9_$]+)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>")

        for line_num, line in enumerate(lines, start=1):
            if m := class_regex.search(line):
                symbols.append({
                    "name": m.group(1),
                    "type": "class",
                    "file_path": file_path,
                    "start_line": line_num,
                    "end_line": line_num,
                    "signature": line.strip()
                })
            elif m := interface_regex.search(line):
                symbols.append({
                    "name": m.group(1),
                    "type": "interface",
                    "file_path": file_path,
                    "start_line": line_num,
                    "end_line": line_num,
                    "signature": line.strip()
                })
            elif m := func_regex.search(line):
                symbols.append({
                    "name": m.group(1),
                    "type": "function",
                    "file_path": file_path,
                    "start_line": line_num,
                    "end_line": line_num,
                    "signature": line.strip()
                })
            elif m := arrow_func_regex.search(line):
                symbols.append({
                    "name": m.group(1),
                    "type": "function",
                    "file_path": file_path,
                    "start_line": line_num,
                    "end_line": line_num,
                    "signature": line.strip()
                })
        return symbols

    @staticmethod
    def _extract_generic_symbols(code: str, file_path: str, lang: str) -> List[Dict[str, Any]]:
        symbols = []
        lines = code.split("\n")
        func_regex = re.compile(r"(?:def|fn|func|function)\s+([A-Za-z0-9_]+)")
        class_regex = re.compile(r"(?:class|struct|interface|type)\s+([A-Za-z0-9_]+)")

        for line_num, line in enumerate(lines, start=1):
            if m := class_regex.search(line):
                symbols.append({
                    "name": m.group(1),
                    "type": "class",
                    "file_path": file_path,
                    "start_line": line_num,
                    "end_line": line_num,
                    "signature": line.strip()
                })
            elif m := func_regex.search(line):
                symbols.append({
                    "name": m.group(1),
                    "type": "function",
                    "file_path": file_path,
                    "start_line": line_num,
                    "end_line": line_num,
                    "signature": line.strip()
                })
        return symbols

    @classmethod
    def extract_symbols(cls, code: str, file_path: str, language: str) -> List[Dict[str, Any]]:
        lang = language.lower()
        if lang in ["py", "python"]:
            return cls.extract_python_symbols(code, file_path)
        elif lang in ["js", "jsx", "ts", "tsx", "javascript", "typescript"]:
            return cls.extract_js_ts_symbols(code, file_path)
        else:
            return cls._extract_generic_symbols(code, file_path, lang)
