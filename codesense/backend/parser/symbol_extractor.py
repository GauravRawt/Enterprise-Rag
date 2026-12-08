import ast
import re
from pathlib import Path
from typing import List, Dict, Any

class SymbolExtractor:
    """
    Extracts code symbols (classes, functions, methods, imports)
    from source code files using Python AST and regex-based fallbacks for JS/TS/etc.
    """

    @staticmethod
    def extract_python_symbols(code: str, file_path: str) -> List[Dict[str, Any]]:
        symbols = []
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    symbols.append({
                        "name": node.name,
                        "type": "class",
                        "file_path": file_path,
                        "start_line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                        "signature": f"class {node.name}",
                        "docstring": ast.get_docstring(node) or "",
                        "methods": methods
                    })
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # Check if top-level function (not inside a class)
                    symbols.append({
                        "name": node.name,
                        "type": "function",
                        "file_path": file_path,
                        "start_line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                        "signature": f"def {node.name}(...)",
                        "docstring": ast.get_docstring(node) or "",
                        "is_async": isinstance(node, ast.AsyncFunctionDef)
                    })
        except Exception:
            # Fallback to regex if code is partial or has syntax errors
            symbols.extend(SymbolExtractor._extract_generic_symbols(code, file_path, "python"))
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
