"""Source adapters (GitHub + uploads), document/code chunkers, and the offline embedder."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import Settings
from app.plugins.adapters.document_upload_adapter import DocumentUploadAdapter, sanitize_filename
from app.plugins.adapters.github_adapter import GitHubRepoAdapter
from app.services.ingestion.code_chunker import SyntaxAwareChunker
from app.services.ingestion.doc_chunker import DocumentChunker
from app.services.ingestion.embedders import HashingEmbedder
from tests.conftest import make_pdf


def _settings(tmp_path, **overrides) -> Settings:
    base = dict(
        environment="testing",
        database_url="sqlite:///:memory:",
        storage_root=str(tmp_path / "storage"),
        allow_local_repo_paths=True,
    )
    base.update(overrides)
    return Settings(**base)


# --------------------------------------------------------------------------- GitHub adapter
@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://github.com/Owner/Repo", "https://github.com/Owner/Repo"),
        ("https://github.com/owner/repo.git", "https://github.com/owner/repo"),
        ("https://GitHub.com/owner/repo/", "https://github.com/owner/repo"),
    ],
)
def test_github_url_normalization(tmp_path, url, expected):
    adapter = GitHubRepoAdapter(_settings(tmp_path))
    assert adapter.validate_config({"repo_url": url})["repo_url"] == expected


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/owner/repo",  # not https
        "https://gitlab.example.com/owner/repo",  # host not allowed
        "https://token:x-oauth@github.com/owner/repo",  # credentials
        "https://github.com/owner/repo/tree/main",  # not a repo root
        "ssh://git@github.com/owner/repo",
        "",
    ],
)
def test_github_url_rejections(tmp_path, url):
    with pytest.raises(ValueError):
        GitHubRepoAdapter(_settings(tmp_path)).validate_config({"repo_url": url})


def test_branch_option_injection_and_local_paths_rejected(tmp_path, sample_repo):
    adapter = GitHubRepoAdapter(_settings(tmp_path))
    with pytest.raises(ValueError):
        adapter.validate_config({"repo_url": "https://github.com/o/r", "branch": "--upload-pack=touch /tmp/x"})
    locked = GitHubRepoAdapter(_settings(tmp_path, allow_local_repo_paths=False))
    with pytest.raises(ValueError, match="local paths are disabled"):
        locked.validate_config({"repo_url": sample_repo.url})
    with pytest.raises(ValueError, match="not a git repository"):
        adapter.validate_config({"repo_url": str(tmp_path)})


def test_github_adapter_fetch_filters_and_normalizes(tmp_path, sample_repo):
    sample_repo.write({"big/huge.py": "x = 1\n" * 400})
    sample_repo.commit("add big file")
    adapter = GitHubRepoAdapter(_settings(tmp_path, max_file_kb=1))
    result = adapter.fetch_documents("ten_test", "src_test", {"repo_url": sample_repo.url})

    paths = {d.path for d in result.documents}
    assert {"pkg/utils.py", "pkg/models.py", "web/api.ts", "README.md"} <= paths
    assert not any(p.startswith("node_modules/") for p in paths)  # ignored dir
    assert "assets/logo.png" not in paths  # ignored extension
    assert "pkg/__init__.py" not in paths  # empty file
    skipped = {s["path"]: s["reason"] for s in result.skipped}
    assert skipped["data/blob.dat"] == "binary"
    assert "larger than" in skipped["big/huge.py"]

    by_path = {d.path: d for d in result.documents}
    assert by_path["README.md"].doc_type == "document"
    assert by_path["pkg/utils.py"].language == "python"
    assert by_path["web/api.ts"].language == "typescript"
    assert result.metadata["commit"] == sample_repo.repo.head.commit.hexsha
    # Cloned into the tenant-isolated storage layout
    assert (tmp_path / "storage" / "tenants" / "ten_test" / "repos" / "src_test" / ".git").exists()

    adapter.delete_artifacts("ten_test", "src_test")
    assert not (tmp_path / "storage" / "tenants" / "ten_test" / "repos" / "src_test").exists()


# --------------------------------------------------------------------------- Upload adapter
def test_upload_filename_sanitization():
    assert sanitize_filename("../../etc/notes.md") == "notes.md"
    assert sanitize_filename("C:\\Users\\me\\My Report.txt") == "My_Report.txt"
    for bad in ("malware.exe", "noext", "", "../.."):
        with pytest.raises(ValueError):
            sanitize_filename(bad)


def test_upload_adapter_parses_pdf_markdown_text(tmp_path):
    adapter = DocumentUploadAdapter(_settings(tmp_path))
    pdf = make_pdf(["Quarterly revenue grew strongly", "Risks include currency exposure"])
    saved = adapter.save_uploads(
        "ten_a",
        "src_docs",
        [("guide.md", b"# Guide\nIntro\n## Install\nSteps"), ("notes.txt", b"plain notes"), ("report.pdf", pdf)],
    )
    assert saved == ["guide.md", "notes.txt", "report.pdf"]

    result = adapter.fetch_documents("ten_a", "src_docs", {"files": saved})
    docs = {d.path: d for d in result.documents}
    assert set(docs) == {"guide.md", "notes.txt", "report.pdf"}
    assert all(d.doc_type == "document" for d in docs.values())
    assert "Quarterly revenue" in docs["report.pdf"].content and "\f" in docs["report.pdf"].content

    chunks = DocumentChunker().chunk_document(docs["report.pdf"].content, "report.pdf", "pdf")
    assert [c["metadata"]["page"] for c in chunks] == [1, 2]
    assert "Page: 2" in chunks[1]["contextualized_content"]


def test_upload_validation_rejects_bad_files(tmp_path):
    adapter = DocumentUploadAdapter(_settings(tmp_path, max_upload_mb=1))
    with pytest.raises(ValueError, match="not a valid PDF"):
        adapter.validate_uploads([("fake.pdf", b"hello")])
    with pytest.raises(ValueError, match="binary"):
        adapter.validate_uploads([("x.txt", b"\x00\x01")])
    with pytest.raises(ValueError, match="exceeds"):
        adapter.validate_uploads([("x.txt", b"a" * (1024 * 1024 + 1))])
    with pytest.raises(ValueError, match="Duplicate"):
        adapter.validate_uploads([("a.md", b"x"), ("a.md", b"y")])


# --------------------------------------------------------------------------- Chunkers / embedder
def test_markdown_chunker_heading_breadcrumbs_and_line_ranges():
    md = "# Guide\nIntro\n\n## Install\nStep one\n\n```\n# not a heading\n```\n### Docker\nRun compose\n"
    chunks = DocumentChunker().chunk_document(md, "guide.md", "markdown")
    sections = [c["metadata"]["section"] for c in chunks]
    assert sections == ["Guide", "Guide > Install", "Guide > Install > Docker"]
    install = chunks[1]
    assert "# not a heading" in install["content"]  # fenced code is not split
    assert install["metadata"]["start_line"] == 4
    lines = md.split("\n")
    m = install["metadata"]
    assert "\n".join(lines[m["start_line"] - 1 : m["end_line"]]).strip() == install["content"].strip()


def test_code_chunker_overlap_only_when_cut_mid_unit():
    chunker = SyntaxAwareChunker(target_chunk_size=120, chunk_overlap=40)
    straight_line = "".join(f"value_{i} = {i} * 1000\n" for i in range(30))
    chunks = chunker.chunk_file(straight_line, "a.py", "python")
    ranges = [(c.metadata["start_line"], c.metadata["end_line"]) for c in chunks]
    assert all(nxt[0] <= prev[1] for prev, nxt in zip(ranges, ranges[1:]))  # overlapping
    assert ranges[0][0] == 1 and ranges[-1][1] == 30

    functions = "".join(f"def f{i}():\n    return {i} + {i} + {i} + {i} + {i}\n\n" for i in range(6))
    fchunks = chunker.chunk_file(functions, "b.py", "python")
    franges = [(c.metadata["start_line"], c.metadata["end_line"]) for c in fchunks]
    assert all(nxt[0] == prev[1] + 1 for prev, nxt in zip(franges, franges[1:]))  # clean boundaries


def test_hashing_embedder_is_deterministic_and_lexically_meaningful():
    emb = HashingEmbedder(dim=384)
    vecs = emb.embed(["def verify_jwt_token(token)", "verify jwt token", "render pie chart colors"])
    assert vecs.shape == (3, 384)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert np.allclose(vecs, emb.embed(["def verify_jwt_token(token)", "verify jwt token", "render pie chart colors"]))
    assert float(vecs[0] @ vecs[1]) > float(vecs[0] @ vecs[2])
