"""
Knowledge-graph extraction for a whole source (repository or document set).

Nodes: Source, File, Module (external import targets), Class, Function (incl. methods), DocSection
Edges: CONTAINS  Source->File, File->Class/Function, Class->Function (methods), Function->Function (nested),
                 File->DocSection
       IMPORTS   File->File (resolved internal import) | File->Module (external package)
       CALLS     Function/File -> Function/Class (static call extraction; `Class()` = constructor call)
       INHERITS  Class -> Class (resolved base classes)
       NEXT_CHUNK DocSection -> DocSection (reading order inside a document)

Python is parsed with the stdlib `ast`. JavaScript/TypeScript uses a line-based scanner with brace
depth tracking (no Node toolchain needed). Call resolution is static and best-effort, ordered by
confidence: nested/local definition -> same-file definition -> import binding -> `self`/`this`
method (incl. inherited) -> `module.attr` -> globally unique name. Ambiguous or dynamic calls
(e.g. `obj.method()` on an unknown object) are counted as unresolved rather than guessed, so every
CALLS edge in the graph is one a developer would agree with.

Node ids are deterministic (`func:pkg/utils.py::format_name`) so they are stable across re-indexing
and can be cited by the retrieval layer.
"""

from __future__ import annotations

import ast
import posixpath
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from app.db.models import CanonicalDocument, GraphEdge, GraphEdgeType, GraphNode, GraphNodeType
from app.services.ingestion.doc_chunker import DocumentChunker

PY_LANGS = {"python", "py"}
JS_LANGS = {"javascript", "typescript", "js", "ts", "jsx", "tsx"}
JS_EXTS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")


# --------------------------------------------------------------------------- parsed structures
@dataclass
class Definition:
    kind: str  # "class" | "function"
    qualname: str
    name: str
    start: int
    end: int
    parent: Optional[str] = None  # qualname of enclosing definition
    parent_kind: Optional[str] = None
    bases: List[str] = field(default_factory=list)


@dataclass
class Binding:
    kind: str  # "module" | "symbol"
    target: str  # module name / JS specifier
    symbol: Optional[str] = None
    level: int = 0  # python relative import level


@dataclass
class ImportRef:
    target: str
    line: int
    level: int = 0
    names: List[str] = field(default_factory=list)


@dataclass
class CallRef:
    scope: Optional[str]
    expr: str
    line: int


@dataclass
class ParsedFile:
    path: str
    language: str
    definitions: List[Definition] = field(default_factory=list)
    imports: List[ImportRef] = field(default_factory=list)
    bindings: Dict[str, Binding] = field(default_factory=dict)
    calls: List[CallRef] = field(default_factory=list)
    default_export: Optional[str] = None
    parse_error: Optional[str] = None


@dataclass
class GraphBuildResult:
    nodes: List[GraphNode]
    edges: List[GraphEdge]
    stats: Dict[str, int]


# --------------------------------------------------------------------------- id helpers
def file_node_id(path: str) -> str:
    return f"file:{path}"


def def_node_id(path: str, d: Definition) -> str:
    prefix = "class" if d.kind == "class" else "func"
    return f"{prefix}:{path}::{d.qualname}"


def module_node_id(name: str) -> str:
    return f"module:{name}"


def python_module_name(path: str) -> str:
    no_ext = path[:-3] if path.endswith(".py") else path
    parts = [p for p in no_ext.split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


# --------------------------------------------------------------------------- python parser
class _PythonVisitor(ast.NodeVisitor):
    def __init__(self, parsed: ParsedFile):
        self.p = parsed
        self.stack: List[Tuple[str, str]] = []  # (qualname, kind)

    def _qual(self, name: str) -> str:
        return f"{self.stack[-1][0]}.{name}" if self.stack else name

    def _add_def(self, node: ast.AST, name: str, kind: str, bases: List[str]) -> str:
        qual = self._qual(name)
        self.p.definitions.append(
            Definition(
                kind=kind,
                qualname=qual,
                name=name,
                start=node.lineno,
                end=getattr(node, "end_lineno", node.lineno) or node.lineno,
                parent=self.stack[-1][0] if self.stack else None,
                parent_kind=self.stack[-1][1] if self.stack else None,
                bases=bases,
            )
        )
        return qual

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        qual = self._add_def(node, node.name, "class", [ast.unparse(b) for b in node.bases])
        self.stack.append((qual, "class"))
        for stmt in node.body:
            self.visit(stmt)
        self.stack.pop()

    def _visit_func(self, node) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        self.visit(node.args)
        qual = self._add_def(node, node.name, "function", [])
        self.stack.append((qual, "function"))
        for stmt in node.body:
            self.visit(stmt)
        self.stack.pop()

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.p.imports.append(ImportRef(target=alias.name, line=node.lineno))
            if alias.asname:
                self.p.bindings[alias.asname] = Binding("module", alias.name)
            else:
                top = alias.name.split(".")[0]
                self.p.bindings.setdefault(top, Binding("module", top))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        names = [a.name for a in node.names if a.name != "*"]
        self.p.imports.append(ImportRef(target=module, line=node.lineno, level=node.level or 0, names=names))
        for alias in node.names:
            if alias.name == "*":
                continue
            self.p.bindings[alias.asname or alias.name] = Binding(
                "symbol", module, symbol=alias.name, level=node.level or 0
            )

    def visit_Call(self, node: ast.Call) -> None:
        expr = _dotted(node.func)
        if expr:
            self.p.calls.append(CallRef(scope=self.stack[-1][0] if self.stack else None, expr=expr, line=node.lineno))
        self.generic_visit(node)


def _dotted(node: ast.AST) -> Optional[str]:
    parts: List[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def parse_python(path: str, content: str) -> ParsedFile:
    parsed = ParsedFile(path=path, language="python")
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError) as exc:
        parsed.parse_error = f"{type(exc).__name__}: {exc}"
        return parsed
    _PythonVisitor(parsed).visit(tree)
    return parsed


# --------------------------------------------------------------------------- JS/TS parser
_JS_KEYWORDS = {
    "if", "for", "while", "switch", "catch", "function", "return", "typeof", "super", "import",
    "require", "with", "await", "yield", "void", "delete", "instanceof", "in", "of", "do", "else",
    "try", "finally", "throw", "case", "new", "async", "constructor", "get", "set", "static",
}
_JS_CLASS = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)"
    r"(?:\s*<[^>]*>)?(?:\s+extends\s+([A-Za-z_$][\w$.]*))?"
)
_JS_FUNC = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*[<(]")
_JS_ARROW = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?"
    r"(?:function\b|\([^)]*\)\s*(?::\s*[^=]+?)?=>|[A-Za-z_$][\w$]*\s*=>)"
)
_JS_METHOD = re.compile(
    r"^\s*(?:(?:public|private|protected|static|async|readonly|override|get|set)\s+)*"
    r"\*?\s*([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?::\s*[^{=]+)?\{"
)
_JS_IMPORT_FROM = re.compile(r"\bimport\s+(?:type\s+)?([\s\S]*?)\s+from\s+['\"]([^'\"]+)['\"]")
_JS_IMPORT_BARE = re.compile(r"\bimport\s+['\"]([^'\"]+)['\"]")
_JS_EXPORT_FROM = re.compile(r"\bexport\s+(?:\*|\{[^}]*\})\s+from\s+['\"]([^'\"]+)['\"]")
_JS_REQUIRE = re.compile(
    r"\b(?:const|let|var)\s+(\{[^}]*\}|[A-Za-z_$][\w$]*)\s*=\s*require\(\s*['\"]([^'\"]+)['\"]\s*\)"
)
_JS_CALL = re.compile(r"(?:\bnew\s+)?((?:this|[A-Za-z_$][\w$]*)(?:\s*\.\s*[A-Za-z_$][\w$]*)*)\s*\(")
_JS_DEFAULT_EXPORT = re.compile(r"\bexport\s+default\s+(?:class\s+|function\s*\*?\s*|async\s+function\s+)?([A-Za-z_$][\w$]*)")


def _strip_js_comments(text: str) -> str:
    """Remove comments while keeping line numbers (newlines preserved)."""
    text = re.sub(r"/\*[\s\S]*?\*/", lambda m: "\n" * m.group(0).count("\n"), text)
    return re.sub(r"(?<![:\"'\\])//[^\n]*", "", text)


def _strip_js_strings(line: str) -> str:
    return re.sub(r"(['\"`])(?:\\.|(?!\1).)*\1", '""', line)


def _parse_js_import_clause(clause: str, specifier: str, bindings: Dict[str, Binding]) -> List[str]:
    names: List[str] = []
    clause = clause.strip()
    named = re.search(r"\{([\s\S]*)\}", clause)
    if named:
        for part in named.group(1).split(","):
            part = part.strip().replace("type ", "")
            if not part:
                continue
            if " as " in part:
                orig, alias = [x.strip() for x in part.split(" as ", 1)]
            else:
                orig = alias = part
            bindings[alias] = Binding("symbol", specifier, symbol=orig)
            names.append(orig)
        clause = clause[: named.start()] + clause[named.end():]
    ns = re.search(r"\*\s+as\s+([A-Za-z_$][\w$]*)", clause)
    if ns:
        bindings[ns.group(1)] = Binding("module", specifier)
        clause = clause[: ns.start()] + clause[ns.end():]
    default = re.match(r"\s*([A-Za-z_$][\w$]*)", clause)
    if default:
        bindings[default.group(1)] = Binding("symbol", specifier, symbol="default")
        names.append("default")
    return names


def parse_js(path: str, content: str, language: str) -> ParsedFile:
    parsed = ParsedFile(path=path, language=language)
    text = _strip_js_comments(content)

    def line_of(offset: int) -> int:
        return text.count("\n", 0, offset) + 1

    for m in _JS_IMPORT_FROM.finditer(text):
        names = _parse_js_import_clause(m.group(1), m.group(2), parsed.bindings)
        parsed.imports.append(ImportRef(target=m.group(2), line=line_of(m.start()), names=names))
    for m in _JS_IMPORT_BARE.finditer(text):
        parsed.imports.append(ImportRef(target=m.group(1), line=line_of(m.start())))
    for m in _JS_EXPORT_FROM.finditer(text):
        parsed.imports.append(ImportRef(target=m.group(1), line=line_of(m.start())))
    for m in _JS_REQUIRE.finditer(text):
        lhs, spec = m.group(1), m.group(2)
        if lhs.startswith("{"):
            names = _parse_js_import_clause(lhs, spec, parsed.bindings)
        else:
            parsed.bindings[lhs] = Binding("module", spec)
            names = []
        parsed.imports.append(ImportRef(target=spec, line=line_of(m.start()), names=names))
    dm = _JS_DEFAULT_EXPORT.search(text)
    if dm:
        parsed.default_export = dm.group(1)

    lines = text.split("\n")
    code_lines = [_strip_js_strings(l) for l in lines]
    depth_before: List[int] = []
    depth = 0
    for cl in code_lines:
        depth_before.append(depth)
        depth += cl.count("{") - cl.count("}")
        depth = max(depth, 0)

    def end_line(start_idx: int) -> int:
        """Line where the block opened on/after `start_idx` closes (brace matching)."""
        base = depth_before[start_idx]
        d = base
        opened = False
        for j in range(start_idx, len(code_lines)):
            for ch in code_lines[j]:
                if ch == "{":
                    d += 1
                    opened = True
                elif ch == "}":
                    d -= 1
                    if opened and d <= base:
                        return j + 1
            # Brace-less definitions (`const f = x => x * 2;`) end at their statement terminator
            if not opened and (";" in code_lines[j] or j - start_idx >= 4):
                return j + 1
        return len(code_lines)

    classes: List[Tuple[Definition, int]] = []  # (def, body depth)
    def_lines: Dict[int, str] = {}
    for idx, cl in enumerate(code_lines):
        line_no = idx + 1
        enclosing_class = next(
            (c for c, body_depth in reversed(classes) if c.start <= line_no <= c.end and depth_before[idx] == body_depth),
            None,
        )
        m = _JS_CLASS.match(cl)
        if m:
            d = Definition("class", m.group(1), m.group(1), line_no, end_line(idx), bases=[m.group(2)] if m.group(2) else [])
            parsed.definitions.append(d)
            classes.append((d, depth_before[idx] + 1))
            def_lines[line_no] = d.name
            continue
        m = _JS_FUNC.match(cl) or _JS_ARROW.match(cl)
        if m and enclosing_class is None and depth_before[idx] == 0:
            d = Definition("function", m.group(1), m.group(1), line_no, end_line(idx))
            parsed.definitions.append(d)
            def_lines[line_no] = d.name
            continue
        if enclosing_class is not None:
            mm = _JS_METHOD.match(cl)
            if mm and mm.group(1) not in _JS_KEYWORDS - {"constructor", "get", "set"}:
                name = mm.group(1)
                d = Definition(
                    "function",
                    f"{enclosing_class.qualname}.{name}",
                    name,
                    line_no,
                    end_line(idx),
                    parent=enclosing_class.qualname,
                    parent_kind="class",
                )
                parsed.definitions.append(d)
                def_lines[line_no] = name

    funcs = sorted((d for d in parsed.definitions if d.kind == "function"), key=lambda d: d.start)
    for idx, cl in enumerate(code_lines):
        line_no = idx + 1
        if cl.lstrip().startswith(("import ", "export {", "export *")):
            continue
        scope_def = None
        for d in funcs:
            if d.start <= line_no <= d.end:
                scope_def = d  # latest-starting enclosing function wins (innermost)
        for m in _JS_CALL.finditer(cl):
            expr = re.sub(r"\s+", "", m.group(1))
            head = expr.split(".")[0]
            last = expr.split(".")[-1]
            if head in _JS_KEYWORDS or last in _JS_KEYWORDS - {"constructor"}:
                continue
            if def_lines.get(line_no) == expr:
                continue  # the definition itself, not a call
            parsed.calls.append(CallRef(scope=scope_def.qualname if scope_def else None, expr=expr, line=line_no))
    return parsed


# --------------------------------------------------------------------------- extractor
class CodeGraphExtractor:
    def __init__(self, doc_chunker: Optional[DocumentChunker] = None):
        self.doc_chunker = doc_chunker or DocumentChunker()

    def extract(self, source_id: str, source_name: str, documents: Iterable[CanonicalDocument]) -> GraphBuildResult:
        docs = list(documents)
        nodes: Dict[str, GraphNode] = {}
        edges: Dict[Tuple[str, str, str], GraphEdge] = {}
        stats = {
            "files": 0, "classes": 0, "functions": 0, "doc_sections": 0, "external_modules": 0,
            "imports_resolved": 0, "imports_external": 0, "calls_resolved": 0, "calls_unresolved": 0,
            "inherits": 0, "parse_errors": 0,
        }

        def add_node(node: GraphNode) -> None:
            nodes.setdefault(node.node_id, node)

        def add_edge(src: str, dst: str, etype: GraphEdgeType, line: Optional[int] = None) -> None:
            if src == dst:
                return
            key = (src, dst, etype.value)
            edge = edges.get(key)
            if edge is None:
                edge = GraphEdge(src=src, dst=dst, edge_type=etype, properties={"count": 0, "lines": []})
                edges[key] = edge
            edge.properties["count"] += 1
            if line is not None and len(edge.properties["lines"]) < 20:
                edge.properties["lines"].append(line)

        source_node = f"source:{source_id}"
        add_node(GraphNode(node_id=source_node, node_type=GraphNodeType.SOURCE, name=source_name))

        parsed_files: Dict[str, ParsedFile] = {}
        for doc in docs:
            stats["files"] += 1
            module = python_module_name(doc.path) if doc.language in PY_LANGS else None
            add_node(
                GraphNode(
                    node_id=file_node_id(doc.path),
                    node_type=GraphNodeType.FILE,
                    name=posixpath.basename(doc.path),
                    file_path=doc.path,
                    start_line=1,
                    end_line=max(1, doc.content.count("\n") + 1),
                    properties={"language": doc.language, "doc_type": doc.doc_type, "path": doc.path, "module": module},
                )
            )
            add_edge(source_node, file_node_id(doc.path), GraphEdgeType.CONTAINS)

            if doc.doc_type == "document":
                self._add_doc_sections(doc, add_node, add_edge, stats)
            elif doc.language in PY_LANGS:
                parsed_files[doc.path] = parse_python(doc.path, doc.content)
            elif doc.language in JS_LANGS:
                parsed_files[doc.path] = parse_js(doc.path, doc.content, doc.language)

        # Definitions
        defs_by_file: Dict[str, Dict[str, Definition]] = {}
        for path, pf in parsed_files.items():
            if pf.parse_error:
                stats["parse_errors"] += 1
                nodes[file_node_id(path)].properties["parse_error"] = pf.parse_error
            table: Dict[str, Definition] = {}
            for d in pf.definitions:
                table[d.qualname] = d
                is_method = d.parent_kind == "class"
                add_node(
                    GraphNode(
                        node_id=def_node_id(path, d),
                        node_type=GraphNodeType.CLASS if d.kind == "class" else GraphNodeType.FUNCTION,
                        name=d.name,
                        file_path=path,
                        start_line=d.start,
                        end_line=d.end,
                        properties={
                            "qualname": d.qualname,
                            "language": pf.language,
                            "is_method": is_method,
                            "parent": d.parent,
                            **({"bases": d.bases} if d.kind == "class" else {}),
                        },
                    )
                )
                stats["classes" if d.kind == "class" else "functions"] += 1
            defs_by_file[path] = table
            for d in pf.definitions:
                parent_id = def_node_id(path, table[d.parent]) if d.parent and d.parent in table else file_node_id(path)
                add_edge(parent_id, def_node_id(path, d), GraphEdgeType.CONTAINS)

        resolver = _Resolver(parsed_files, defs_by_file)

        # Imports
        for path, pf in parsed_files.items():
            for imp in pf.imports:
                targets = resolver.import_targets(pf, imp)
                if targets:
                    for target in targets:
                        add_edge(file_node_id(path), file_node_id(target), GraphEdgeType.IMPORTS, imp.line)
                    stats["imports_resolved"] += 1
                elif imp.level == 0 and imp.target and not imp.target.startswith("."):
                    ext_name = imp.target
                    mid = module_node_id(ext_name)
                    if mid not in nodes:
                        add_node(GraphNode(node_id=mid, node_type=GraphNodeType.MODULE, name=ext_name,
                                           properties={"external": True}))
                        stats["external_modules"] += 1
                    add_edge(file_node_id(path), mid, GraphEdgeType.IMPORTS, imp.line)
                    stats["imports_external"] += 1

        # Inheritance
        for path, pf in parsed_files.items():
            for d in pf.definitions:
                if d.kind != "class":
                    continue
                for base in d.bases:
                    target = resolver.resolve_name(pf, base, scope=d.parent)
                    if target and target[1].kind == "class":
                        add_edge(def_node_id(path, d), def_node_id(*target), GraphEdgeType.INHERITS)
                        stats["inherits"] += 1

        # Calls
        for path, pf in parsed_files.items():
            table = defs_by_file[path]
            for call in pf.calls:
                target = resolver.resolve_call(pf, call)
                if target is None:
                    stats["calls_unresolved"] += 1
                    continue
                caller = def_node_id(path, table[call.scope]) if call.scope in table else file_node_id(path)
                add_edge(caller, def_node_id(*target), GraphEdgeType.CALLS, call.line)
                stats["calls_resolved"] += 1

        return GraphBuildResult(nodes=list(nodes.values()), edges=list(edges.values()), stats=stats)

    def _add_doc_sections(self, doc: CanonicalDocument, add_node, add_edge, stats: Dict[str, int]) -> None:
        previous = None
        for chunk in self.doc_chunker.chunk_document(doc.content, doc.path, doc.language):
            meta = chunk["metadata"]
            idx = meta["section_index"]
            node_id = f"section:{doc.path}#{idx}"
            title = meta.get("section") or (f"Page {meta['page']}" if meta.get("page") else f"{posixpath.basename(doc.path)} §{idx + 1}")
            add_node(
                GraphNode(
                    node_id=node_id,
                    node_type=GraphNodeType.DOC_SECTION,
                    name=title,
                    file_path=doc.path,
                    start_line=meta["start_line"],
                    end_line=meta["end_line"],
                    properties={"section_index": idx, "page": meta.get("page"), "section": meta.get("section", "")},
                )
            )
            add_edge(file_node_id(doc.path), node_id, GraphEdgeType.CONTAINS)
            if previous:
                add_edge(previous, node_id, GraphEdgeType.NEXT_CHUNK)
            previous = node_id
            stats["doc_sections"] += 1


class _Resolver:
    """Static name resolution over all parsed files of one source."""

    def __init__(self, parsed: Dict[str, ParsedFile], defs_by_file: Dict[str, Dict[str, Definition]]):
        self.parsed = parsed
        self.defs = defs_by_file
        self.py_modules: Dict[str, Set[str]] = {}
        for path, pf in parsed.items():
            if pf.language != "python":
                continue
            parts = python_module_name(path).split(".")
            for i in range(len(parts)):
                self.py_modules.setdefault(".".join(parts[i:]), set()).add(path)
        self.js_files = {p for p, pf in parsed.items() if pf.language != "python"}
        self.top_level_by_name: Dict[str, List[Tuple[str, Definition]]] = {}
        for path, table in defs_by_file.items():
            for d in table.values():
                if d.parent is None:
                    self.top_level_by_name.setdefault(d.name, []).append((path, d))

    # ---- modules
    def python_module(self, module: str, importer: str, level: int = 0) -> Optional[str]:
        if level:
            pkg = python_module_name(importer).split(".")
            if not importer.endswith("__init__.py"):
                pkg = pkg[:-1]
            pkg = pkg[: len(pkg) - (level - 1)] if level > 1 else pkg
            module = ".".join(pkg + ([module] if module else []))
            candidates = {p for p in self.py_modules.get(module, set())
                          if python_module_name(p) == module or python_module_name(p).endswith("." + module)}
        else:
            candidates = self.py_modules.get(module, set())
        if not candidates:
            return None
        if len(candidates) == 1:
            return next(iter(candidates))
        exact = [p for p in candidates if python_module_name(p) == module]
        if len(exact) == 1:
            return exact[0]
        # Prefer the candidate sharing the longest directory prefix with the importer
        return max(sorted(candidates), key=lambda p: len(posixpath.commonprefix([p, importer])))

    def js_module(self, specifier: str, importer: str) -> Optional[str]:
        if not specifier.startswith("."):
            return None
        base = posixpath.normpath(posixpath.join(posixpath.dirname(importer), specifier))
        candidates = [base] + [base + ext for ext in JS_EXTS] + [f"{base}/index{ext}" for ext in JS_EXTS]
        stem, ext = posixpath.splitext(base)
        if ext in (".js", ".jsx", ".mjs"):  # TS projects import './x.js' that maps to x.ts
            candidates += [stem + e for e in JS_EXTS]
        for cand in candidates:
            if cand in self.js_files:
                return cand
        return None

    def import_targets(self, pf: ParsedFile, imp: ImportRef) -> List[str]:
        if pf.language != "python":
            target = self.js_module(imp.target, pf.path)
            return [target] if target else []
        targets: List[str] = []
        if imp.target or imp.level:
            base = self.python_module(imp.target, pf.path, imp.level)
            if base and base != pf.path:
                targets.append(base)
        for name in imp.names:  # `from pkg import submodule` imports the submodule file too
            sub_name = f"{imp.target}.{name}" if imp.target else name
            sub = self.python_module(sub_name, pf.path, imp.level)
            if sub and sub != pf.path:
                targets.append(sub)
        return list(dict.fromkeys(targets))

    def binding_module_file(self, pf: ParsedFile, b: Binding) -> Optional[str]:
        if pf.language == "python":
            return self.python_module(b.target, pf.path, b.level)
        return self.js_module(b.target, pf.path)

    # ---- symbols
    def _lookup_in_file(self, path: str, qualname: str) -> Optional[Tuple[str, Definition]]:
        d = self.defs.get(path, {}).get(qualname)
        return (path, d) if d else None

    def _resolve_binding_symbol(self, pf: ParsedFile, b: Binding) -> Optional[Tuple[str, Definition]]:
        if pf.language == "python":
            target_file = self.python_module(b.target, pf.path, b.level) if (b.target or b.level) else None
            if target_file:
                found = self._lookup_in_file(target_file, b.symbol or "")
                if found:
                    return found
            return None
        target_file = self.js_module(b.target, pf.path)
        if not target_file:
            return None
        symbol = b.symbol
        if symbol == "default":
            symbol = self.parsed[target_file].default_export
        return self._lookup_in_file(target_file, symbol) if symbol else None

    def resolve_name(self, pf: ParsedFile, name: str, scope: Optional[str]) -> Optional[Tuple[str, Definition]]:
        """Resolve a (possibly dotted) name used in file `pf` inside definition `scope`."""
        parts = name.split(".")
        head = parts[0]
        table = self.defs.get(pf.path, {})
        if len(parts) == 1:
            prefix = scope
            while prefix:  # nested definitions, innermost first
                found = table.get(f"{prefix}.{head}")
                if found and found.parent_kind != "class":
                    return pf.path, found
                prefix = table[prefix].parent if prefix in table else None
            if head in table:
                return pf.path, table[head]
            b = pf.bindings.get(head)
            if b and b.kind == "symbol":
                return self._resolve_binding_symbol(pf, b)
            if b:
                return None
            candidates = self.top_level_by_name.get(head, [])
            return candidates[0] if len(candidates) == 1 else None

        b = pf.bindings.get(head)
        if b and b.kind == "module":
            module_path = ".".join([b.target] + parts[1:-1]) if pf.language == "python" else b.target
            target_file = (
                self.python_module(module_path, pf.path, b.level) if pf.language == "python"
                else self.js_module(b.target, pf.path)
            )
            if target_file:
                return self._lookup_in_file(target_file, parts[-1]) if len(parts) >= 2 else None
            return None
        cls = self.resolve_name(pf, head, scope) if len(parts) == 2 else None
        if cls and cls[1].kind == "class":
            return self.find_method(cls, parts[1])
        return None

    def find_method(self, cls: Tuple[str, Definition], method: str, _seen: Optional[Set[str]] = None) -> Optional[Tuple[str, Definition]]:
        seen = _seen or set()
        key = f"{cls[0]}::{cls[1].qualname}"
        if key in seen:
            return None
        seen.add(key)
        found = self._lookup_in_file(cls[0], f"{cls[1].qualname}.{method}")
        if found:
            return found
        owner_pf = self.parsed[cls[0]]
        for base in cls[1].bases:
            base_cls = self.resolve_name(owner_pf, base, cls[1].parent)
            if base_cls and base_cls[1].kind == "class":
                inherited = self.find_method(base_cls, method, seen)
                if inherited:
                    return inherited
        return None

    def enclosing_class(self, pf: ParsedFile, scope: Optional[str]) -> Optional[Tuple[str, Definition]]:
        table = self.defs.get(pf.path, {})
        current = table.get(scope) if scope else None
        while current is not None:
            if current.parent_kind == "class" and current.parent in table:
                return pf.path, table[current.parent]
            current = table.get(current.parent) if current.parent else None
        return None

    def resolve_call(self, pf: ParsedFile, call: CallRef) -> Optional[Tuple[str, Definition]]:
        parts = call.expr.split(".")
        if parts[0] in ("self", "cls", "this"):
            if len(parts) != 2:
                return None
            cls = self.enclosing_class(pf, call.scope)
            return self.find_method(cls, parts[1]) if cls else None
        return self.resolve_name(pf, call.expr, call.scope)
