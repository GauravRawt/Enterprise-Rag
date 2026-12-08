# CodeSense Enterprise v3.0: Phase 2 Handoff and Phase 3 Brief

This file has two parts:

- **Part A** records what Phase 2 built and the contracts Phase 3 must build on.
- **Part B** is a self-contained prompt for implementing Phase 3. Paste it into your AI coding agent, or follow it by hand.

Branch: `feature/phase-2-ingestion`. Backend root: `codesense/backend/`.

---

## Part A: What Phase 2 delivered

### A.1 Status

| Check | Result |
|---|---|
| `pytest` on the SQLite mirror (default) | **54 passed** (15 Phase 1 + 39 Phase 2) |
| `pytest` on real **PostgreSQL 16 + pgvector** (`pgvector/pgvector:pg16`) | **54 passed** |
| End-to-end over HTTP (uvicorn + Postgres + background threads, real GitHub clone of `pallets/itsdangerous`) | 44 files / 200 chunks / 144 symbols in 4.5 s; unchanged re-ingest re-embeds 0 files; cascade delete OK |
| Dev mode with no Postgres running | falls back to SQLite cleanly |

To run the tests:

```bash
cd codesense/backend
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # (Linux/macOS: .venv/bin/pip)
.venv/Scripts/python -m pytest -q                                       # SQLite mirror, fully offline

# Against real Postgres + pgvector (each test resets the `public` schema):
docker run -d --name cs-pg -e POSTGRES_USER=codesense -e POSTGRES_PASSWORD=codesense \
  -e POSTGRES_DB=codesense -p 55432:5432 pgvector/pgvector:pg16
TEST_DATABASE_URL=postgresql://codesense:codesense@localhost:55432/codesense .venv/Scripts/python -m pytest -q
```

### A.2 Architecture delivered

```
POST /ingest/repo | /ingest/upload ──► 202 {job_id}
        │
        ▼
JobManager (ThreadPoolExecutor | inline) ── ingestion_jobs row: QUEUED→FETCHING→PARSING→INDEXING_VECTOR→INDEXING_GRAPH→COMPLETED|FAILED
        │
        ▼
IngestionPipeline
  FETCHING        ISourceAdapter.fetch_documents() → SourceFetchResult[CanonicalDocument]
                  (GitHubRepoAdapter: shallow clone/fetch into storage/tenants/{tid}/repos/{sid})
                  (DocumentUploadAdapter: storage/tenants/{tid}/uploads/{sid}/*.pdf|md|txt)
  PARSING         SHA-256 diff vs `documents` → added / changed / unchanged / removed
                  code → SyntaxAwareChunker (+ symbols per chunk), prose → DocumentChunker (sections/pages)
  INDEXING_VECTOR PgVectorStore.upsert_chunks (changed files only) → hash committed last
                  BM25KeywordStore.invalidate → semantic_cache DELETE for the source (if anything changed)
  INDEXING_GRAPH  CodeGraphExtractor (Python ast + JS/TS scanner) → NetworkXGraphStore.replace_source_graph
                  (persisted in graph_nodes/graph_edges, lazily loaded into networkx.MultiDiGraph)
```

### A.3 Files

**New:**

| Path (under `codesense/backend/`) | Purpose |
|---|---|
| `app/services/ingestion/code_chunker.py` | v2 `SyntaxAwareChunker`, moved with `git mv`. `chunk_overlap` now works (it was dead code in v2), and split points use a set (was O(n²)) |
| `app/services/ingestion/symbol_extractor.py` | v2 `SymbolExtractor`, moved. Gains `qualname` (`User.greet`), `parent_class` and `bases` |
| `app/services/ingestion/doc_chunker.py` | Markdown heading breadcrumbs, text paragraphs, PDF pages (separated by a line containing only `\f`) |
| `app/services/ingestion/code_graph_extractor.py` | Builds nodes and edges, with static call resolution |
| `app/services/ingestion/incremental_hasher.py` | `diff_documents()`, `PIPELINE_VERSION` |
| `app/services/ingestion/embedders.py` | `FastEmbedEmbedder` (bge-small, 384-d) and `HashingEmbedder` (offline, deterministic) |
| `app/services/ingestion/job_manager.py` | `JobManager`, `JobReporter` (forward-only stages, monotonic progress), retry, restart recovery |
| `app/services/ingestion/async_pipeline.py` | `IngestionPipeline.run()` |
| `app/services/source_service.py` | Get-or-create by URI; cascading delete |
| `app/services/retrieval/graph_retriever.py` | `GraphRetriever`: `resolve`, `callers`, `dependents`, `neighborhood`, `export`, `search` |
| `app/plugins/adapters/github_adapter.py`, `document_upload_adapter.py`, `fs_utils.py` | Source adapters |
| `app/plugins/keyword_search/bm25_store.py`, `tokenizer.py` | Tenant-scoped BM25 and the code-aware tokenizer |
| `app/plugins/graph_db/networkx_graph.py` | `NetworkXGraphStore` |
| `app/db/migrations.py` | Idempotent additive column migrations |
| `app/api/routes/ingest.py`, `sources.py`, `graph.py` | API routes |
| `app/api/schemas/ingest.py`, `source.py`, `graph.py` | API schemas |
| `tests/test_adapters_and_chunking.py`, `test_ingestion_jobs.py`, `test_incremental_hashing.py`, `test_source_deletion.py`, `test_graph_and_keyword_search.py` | Phase 2 tests |

**Modified:** `app/config.py`, `app/container.py`, `app/main.py`, `app/db/{schema,models,repositories,database}.py`, `app/plugins/interfaces.py`, `app/api/routes/health.py` (adds a `components` block), `requirements.txt` (+`networkx`, `pypdf`), `.env.example`, `tests/conftest.py`.

**Legacy v2 code:** `main.py`, `ingestion.py`, `retrieval/*`, `agent/*`, `llm/*` and `storage/repo_manager.py` were left as they were. `parser/code_chunker.py` and `parser/symbol_extractor.py` are now one-line re-export shims.

### A.4 Endpoints

All endpoints are under `/api/v1`, require a JWT, and are scoped to the caller's tenant. Resources from another tenant return 404.

| Method | Path | Roles | Notes |
|---|---|---|---|
| POST | `/ingest/repo` `{repo_url, branch?, name?}` | developer, admin | `202` + `job_id`, `source_id`, `status_url`. The same URL reuses its source (incremental). `409` if a job is active, `422` for a bad URL |
| POST | `/ingest/upload` (multipart `files[]`, `source_id?`, `name?`) | developer, admin | `.pdf/.md/.markdown/.txt`. With `source_id`, files are added to that source. `413` if too large |
| GET | `/ingest/jobs?limit&source_id`, `/ingest/jobs/{id}` | all | Job status, `progress`, `stats`, `error_detail` |
| POST | `/ingest/jobs/{id}/retry` | developer, admin | Only for `FAILED` jobs, else `409` |
| GET | `/sources`, `/sources/{id}`, `/sources/{id}/documents` | all | The detail view includes `latest_job` and graph stats |
| DELETE | `/sources/{id}` | admin | `200` with per-store deletion counts. `409` while a job is active |
| GET | `/graph/{sid}?limit&node_types` | all | Most-connected subgraph, for visualization |
| GET | `/graph/{sid}/search?q&node_types` | all | Find nodes by name, qualname, path or module |
| GET | `/graph/{sid}/neighbors?node_id&hops=1..3&edge_types&direction=in\|out\|both` | all | |
| GET | `/graph/{sid}/callers?symbol&depth` | all | "What calls X?" |
| GET | `/graph/{sid}/dependents?module&depth` | all | "What depends on module Y?" |

### A.5 Contracts Phase 3 must rely on (do not break these)

1. **Chunk dict.** `vector_store.search()` and `keyword_store.search()` both return a list of `(chunk, score)`:
   ```python
   {"id": "chk_<20 hex>", "tenant_id", "source_id", "document_id", "content", "contextualized_content",
    "metadata": {"file_path", "start_line", "end_line", "scope", "language", "char_count",
                 "doc_type": "code"|"document", "symbols"?: [qualnames], "section"?: str, "page"?: int}}
   ```
   - pgvector scores are cosine similarity. BM25 scores are normalized to (0, 1] by the top hit, and only chunks containing at least one query term are returned.
   - Chunk IDs are deterministic (`sha1(document_id:index:content)`), so they are stable for golden eval datasets.
   - Citations must use `[file_path:start_line-end_line]`, which is exactly the `metadata` fields above.
2. **Plugin access** (always through the registry):
   - `container.plugins.get("vector_store")` returns `PgVectorStore`. It provides `search(tenant_id, query, source_id, top_k)` and `search_by_vector(...)`, and `.embedding_model` is the embedder name.
   - `container.plugins.get("keyword_search")` returns `BM25KeywordStore`. It provides `search(tenant_id, source_id, query, top_k)` and `invalidate(...)`.
   - `container.plugins.get("graph_store")` returns `NetworkXGraphStore`. It provides `find_nodes`, `get_node`, `get_neighbors`, `get_callers`, `get_dependents`, `get_subgraph` and `get_stats`.
   - `container.graph_retriever` is the high-level graph API. It accepts names or node IDs.
3. **Graph node dict:** `{"id","type","name","file_path","start_line","end_line","properties":{"qualname","is_method","parent","language",...}}`.
   - Node IDs follow these patterns: `file:{path}`, `func:{path}::{qualname}`, `class:{path}::{qualname}`, `module:{name}`, `section:{path}#{i}` and `source:{source_id}`.
   - Map a node back to chunks with `container.chunk_repo.list_by_file(tid, sid, file_path)` and an overlap on `[start_line, end_line]`.
4. **Embeddings:** `container.embedder` (`.embed(texts) -> np.ndarray (n, EMBEDDING_DIM)`, L2-normalized, `.name`) is shared. The semantic cache must use the same embedder, otherwise dimensions and vector spaces won't match.
5. **Semantic cache invalidation is already wired in.**
   - Ingestion deletes the source's `semantic_cache` rows whenever any file is added, changed or removed (`job.stats.semantic_cache_invalidated`).
   - Source deletion and FK cascades also remove them.
   - `SemanticCacheRepository` (`app/db/repositories.py`) currently has `delete_by_source` and `count_by_source`. Phase 3 adds lookup and insert there.
6. **Tables that already exist** with no repositories yet: `chat_sessions` (with `rolling_summary` and `turn_count`), `chat_messages`, `long_term_memories` (UNIQUE `tenant_id, user_id, memory_key`), `semantic_cache` (`query_embedding vector(384)` with an HNSW cosine index), and `query_metrics`. See `app/db/schema.py`.
7. **Schema changes:** add new columns through `app/db/migrations.py` (`ADDITIVE_COLUMNS`), not only in `schema.py`, because existing databases never re-run `CREATE TABLE`.

### A.6 Decisions and why

| Decision | Reason |
|---|---|
| The graph lives in Postgres tables (`graph_nodes`, `graph_edges`) and is loaded lazily into NetworkX | Deletes cascade through foreign keys, data survives restarts, and everything stays in a single Postgres. Neo4j can still be swapped in behind `IGraphStore` |
| BM25 is never stored on disk. It is rebuilt from `document_chunks` for each (tenant, source) and cached in memory, with a generation counter against stale rebuilds | v2 pickled indexes, which runs arbitrary code if a file is tampered with, and kept a second copy of the data in sync |
| BM25 is a custom inverted index with Lucene IDF | `rank_bm25.BM25Okapi` gives IDF 0 to a term that appears in exactly half the documents, so small corpora returned nothing |
| Ingestion workers are a `ThreadPoolExecutor`, not asyncio | The work is blocking (git, ONNX). Job state lives in the database, so moving to Celery or Redis only means replacing `JobManager._dispatch` |
| The graph is rebuilt in full on every job; vectors are re-indexed only for changed files | Resolving calls across files needs the full symbol table, and graph extraction costs far less than embedding |
| A document's hash is written only after its chunks are stored | A crash midway through a file means that file is simply re-indexed on retry |
| The per-document index version is `PIPELINE_VERSION + embedding model name` | Switching `EMBEDDING_PROVIDER` or `EMBEDDING_MODEL` re-embeds everything instead of mixing incompatible vector spaces |
| Line endings are normalized to LF in the adapters | Git on Windows checks files out with CRLF, which changed hashes and line numbers across platforms |
| Ambiguous calls (e.g. `obj.method()` on an object of unknown type) are left unresolved | Every `CALLS` edge should be one a developer would agree with. Resolution order: nested → same file → import binding → `self`/`this` (including inherited) → `module.attr` → globally unique name |

### A.7 Known limitations (the honest list)

- JS/TS parsing is a regex scanner that matches braces. It's good for typical code but not a real parser, and nested JS functions below the top level aren't graph nodes. Python uses the full `ast`.
- Private repositories aren't supported (no token handling), and there's no timeout on git operations.
- Tests use `EMBEDDING_PROVIDER=hash`. The real `fastembed` path is wired in and checks dimensions, but downloads its model (~130 MB) on first use. I didn't exercise it during this phase.
- The in-process worker loses running jobs if the process crashes. They are marked `FAILED` at startup and can be retried.
- **The rate limiter (default 60 requests/minute per client) counts job-status polling.** The Phase 5 UI should poll every 2 s or more, or the limiter should exempt `GET /ingest/jobs/*`.
- `flashrank`, which v2's `NeuralReranker` imports, is **not** in `requirements.txt`, and the `retrieval/__init__.py` package imports **faiss**. Never import the `retrieval` package from `app/`.
- v2 `llm/provider.py` bug, for Phase 4: `get_active_provider()` rejects keys starting with `sk-ant`, which all real Anthropic keys do, and `complete()` has no Anthropic branch.

---

## Part B: Phase 3 implementation prompt

> Paste everything below this line into the agent that will implement Phase 3.

---

You are a Principal AI & Backend Architect continuing **CodeSense Enterprise v3.0**, a multi-tenant agentic RAG platform built as a college capstone project. The repository is at `codesense/backend/` (FastAPI, Python 3.10–3.12). Phases 1 and 2 are complete, and their contracts are documented in Part A of `codesense/docs/PHASE_3_HANDOFF.md`. **Read Part A and inspect the code before writing anything.** Start with `app/container.py`, `app/plugins/interfaces.py`, `app/db/schema.py`, `app/db/repositories.py`, `app/services/ingestion/async_pipeline.py`, `app/services/retrieval/graph_retriever.py` and `tests/conftest.py`.

### Non-negotiable rules

1. **No SQLAlchemy, no FAISS.** Use direct parameterized SQL through `DatabaseManager` (`with db.connection()` / `with db.transaction()`, `%s` placeholders). Every query must work on both PostgreSQL + pgvector and the SQLite mirror. Branch on `db.dialect` only where you must (vector operators: `<=>` on Postgres, NumPy cosine on SQLite; follow `app/plugins/vector_db/pgvector_store.py`).
2. **Every query is tenant-scoped** (`WHERE tenant_id = %s`, plus `source_id` where it applies). Routes take `TenantContext` from `get_tenant_context` and enforce RBAC with `require_roles`.
3. **Never import the legacy `retrieval` package** (its `__init__` imports faiss) or `agent/*`. You may port code from `retrieval/hybrid_retriever.py` (RRF), `retrieval/reranker.py` (FlashRank), `agent/rag_agent.py` and `llm/provider.py` into `app/`.
4. **It must run with no API keys and no internet.** Tests use `EMBEDDING_PROVIDER=hash`, `INGESTION_EXECUTOR=inline`, and must **mock every LLM call**. The offline synthesizer must always produce an answer with citations.
5. **Don't break Phase 1 and 2 contracts** (Part A.5). Add schema columns through `app/db/migrations.py`. Wire new services in `app/container.py` and new routes in `app/main.py`.
6. No placeholder `TODO`s in core flows. Every route needs Pydantic v2 request and response models, correct status codes, and an OpenAPI `summary` and `description`.
7. Keep `requirements.txt` lean. `flashrank` (ONNX, CPU) may be added. The reranker must degrade gracefully to RRF order if FlashRank or its model is unavailable, and tests must not download models: inject a fake reranker or disable it through settings.

### Phase 3 scope

Build the following under `app/services/`:

**1. Retrieval (`retrieval/`)**
- `hybrid_retriever.py`, `HybridRetriever`:
  - Runs `vector_store.search` and `keyword_store.search` (candidate pool of about 20 each) for a (tenant, source).
  - Fuses them with weighted **Reciprocal Rank Fusion** (k=60, `alpha` = dense weight), de-duplicating by chunk `id`.
  - Optionally reranks the result with a `Reranker` plugin (FlashRank `ms-marco-TinyBERT-L-2-v2`, with fallback to RRF order).
  - Each result carries `dense_rank`, `sparse_rank`, `rrf_score`, `final_score` and `retrieval_method`.
- `query_rewriter.py`, `QueryRewriter`: rewrites follow-up questions ("what about its callers?") into standalone queries using the STM summary and last turns, with an LLM when one is available and a deterministic heuristic otherwise (coreference to the last cited symbol or file). Also produces expansion terms (identifier variants from the code tokenizer).
- `semantic_cache.py`, `SemanticCache`:
  - `lookup(tenant_id, source_id, query) -> Optional[payload]` and `store(...)`.
  - Uses `container.embedder`.
  - Postgres: `ORDER BY query_embedding <=> %s::vector LIMIT 1` with the HNSW index. SQLite: NumPy cosine over the scoped rows.
  - Hit threshold is `SEMANTIC_CACHE_THRESHOLD` (default **0.92**). A hit increments `hit_count`, and an entry is ignored if it is older than `SEMANTIC_CACHE_TTL_SECONDS`.
  - Only fully grounded, non-blocked answers are cached.
  - Ingestion already invalidates the cache (Part A.5). Add `lookup`/`insert`/`touch` methods to `SemanticCacheRepository`.

**2. Agentic orchestrator (`rag_agent/`)**
- `intent_classifier.py`, `IntentClassifier`. It returns `{intent, confidence, signals}` for one of `symbol_lookup | architecture_dependency | code_explanation | doc_qa | comparative_multi_hop`.
  - The rule-based default must be deterministic and testable. Signals include: identifiers in the query that exist as graph nodes (`graph_retriever.search`), dependency phrasing ("what calls", "depends on", "imports", "who uses"), comparison phrasing ("difference between", "vs", "compare"), and the source's dominant `doc_type`.
  - The LLM classifier is optional and must fall back to the rules.
- `retrieval_planner.py`, `RetrievalPlanner`: maps intent and signals to a `RetrievalPlan` with `strategy` (`vector_only | hybrid | graph_first | hybrid_plus_graph`), `top_k`, `alpha`, `use_reranker`, `graph_hops`, `rewritten_query` and `expansions`. The mapping must be documented and table-driven. For example: `symbol_lookup` → `hybrid` with BM25-leaning alpha plus a symbol boost; `architecture_dependency` → `graph_first`; `comparative_multi_hop` → `hybrid_plus_graph` with sub-queries.
- `sub_agents.py`:
  - `VectorSubAgent` wraps `HybridRetriever`.
  - `GraphSubAgent` uses `GraphRetriever`: resolve the entities in the query → callers, dependents and neighbors (1–2 hops) → map nodes to chunks through `chunk_repo.list_by_file` and line-range overlap → return chunks with `retrieval_method="graph"` and a `graph_path` explanation.
  - A fusion step merges the sub-agent results (RRF again) and de-duplicates them.
- `orchestrator.py`, `RAGOrchestrator.stream(...)`. It yields typed events in this order: `intent` → `plan` → `retrieval` (counts per sub-agent and top citations) → `cache` (hit or miss) → `token`* → `citations` → `done` (with `latency_ms`, `cache_hit`, `strategy`, `intent`, `provider`, and token counts).
  - Phase 4 will add the `guardrail` event. Leave a clearly named hook (`pre_generation_hooks` / `post_generation_hooks` lists, empty by default) instead of a TODO.
  - On a cache hit it streams the cached answer immediately and skips retrieval and generation.
  - It persists the turn (see Memory) and writes one `query_metrics` row per query.

**3. Context (`context/`)**
- `token_budget.py`, `TokenBudgetManager`:
  - Model profiles (context window and output reserve) for at least `llama-3.3-70b-versatile`, `gpt-4o-mini`, a Claude model, an Ollama default and `offline`.
  - Allocates the budget across `system`, `guardrails`, `ltm`, `stm_summary`, `stm_turns`, `graph_context`, `retrieved_chunks` and `output_reserve`. Unused budget is redistributed to retrieved chunks.
  - Token counting is a pluggable `TokenCounter`: use `tiktoken` if installed, otherwise a char/4 heuristic. Tests must not depend on tiktoken.
- `context_assembler.py`, `ContextAssembler`:
  - De-duplicates overlapping chunks: the same file with overlapping line ranges is merged into one span (merged line range, content re-sliced, never duplicated).
  - Orders by relevance and groups by file, then trims to budget **at line boundaries only**. It never cuts a chunk mid-line; it drops whole lower-ranked chunks first, then truncates the last one at a line boundary with a `… (truncated)` marker.
  - Emits each block with a `[file_path:start-end]` header so the LLM can cite exactly.

**4. Memory (`memory/`)**
- `stm_service.py`, `STMService`:
  - Repositories for `chat_sessions` and `chat_messages`.
  - Create, list and get sessions per user (strict tenant and user scope; a user cannot read another user's session).
  - A sliding window of the last `STM_WINDOW_TURNS` (default 6) turns.
  - When `turn_count` exceeds `STM_COMPACTION_THRESHOLD` (default 10), the older turns are compacted into `rolling_summary`: an LLM summary when available, otherwise a deterministic extractive summary of the questions asked and the files and symbols cited.
- `ltm_service.py`, `LTMService`:
  - Extracts durable facts and preferences from user turns. Rules first: "I prefer…", "always…", "my team uses…", language and framework preferences, and the repositories a user frequently works with. LLM extraction is optional.
  - Upserts them into `long_term_memories` (`memory_key` unique per user, with confidence).
  - Retrieves the top-N items relevant to the current query, which go into the prompt under the `ltm` budget.

**5. LLM access for this phase**
- Add `app/plugins/llm/basic_gateway.py`, an `ILLMProvider` that wraps the v2 `llm/provider.py` logic (ported into `app/`, not imported from `llm/`), keeping its **offline `_local_synthesis` fallback** so the app always answers. Register it as `llm_provider` in the `PluginRegistry`.
- Phase 4 replaces it with the resilient gateway (circuit breaker, fallback chain, cost accounting), so keep the interface clean.
- Tests inject a `FakeLLM(ILLMProvider)` that returns scripted text and tokens.

**6. API**
- `app/api/routes/query.py`:
  - `POST /api/v1/query`: JSON body `{source_id, question, session_id?, top_k?, strategy_override?}`; returns the full answer, citations, the trace and metrics.
  - `POST /api/v1/query/stream`: SSE through `sse-starlette`, using exactly the event types above. Each event's `data` is JSON.
  - All roles may query, and a source from another tenant returns 404.
- `app/api/routes/sessions.py`: `POST/GET /api/v1/sessions`, `GET /api/v1/sessions/{id}` (messages with citations), `DELETE /api/v1/sessions/{id}`, and `GET/DELETE /api/v1/memory` (the current user's long-term memories).
- Add settings to `app/config.py` and `.env.example`: `SEMANTIC_CACHE_ENABLED`, `SEMANTIC_CACHE_THRESHOLD`, `SEMANTIC_CACHE_TTL_SECONDS`, `RERANKER_ENABLED`, `RERANKER_MODEL`, `STM_WINDOW_TURNS`, `STM_COMPACTION_THRESHOLD`, `LTM_MAX_ITEMS`, `DEFAULT_TOP_K`.

### Required tests (offline, deterministic, passing on SQLite and on Postgres via `TEST_DATABASE_URL`)

Reuse the fixtures in `tests/conftest.py`: `client`, `tokens` (admin, developer, viewer), `sample_repo` (a real local git repo with Python and TS files, imports, inheritance and calls), `ingest_repo`, `get_job`, `seed_semantic_cache` and `make_pdf`.

1. **Intent routing:** the table-driven cases at least include
   - "where is `format_name` defined" → `symbol_lookup`
   - "what calls `helper`" → `architecture_dependency` → `graph_first`
   - "explain how `User.greet` works" → `code_explanation`
   - "what does the README say about setup" → `doc_qa`
   - "compare `BaseClient` and `ApiClient`" → `comparative_multi_hop` → `hybrid_plus_graph`
2. **Hybrid retrieval:** RRF fusion order, de-duplication, the alpha extremes (alpha=1 behaves as dense-only, alpha=0 as BM25-only), and reranker fallback when the reranker raises an error.
3. **Graph sub-agent:** "what calls `format_name`" returns chunks from `pkg/utils.py::helper` and `pkg/models.py::User.greet`, with the `graph_path` filled in.
4. **Semantic cache:**
   - The second identical or near-identical question is a hit (`cache_hit: true` in the `done` event, and no LLM call: assert that `FakeLLM` was not called).
   - A dissimilar question is a miss.
   - Tenant B never hits tenant A's cache.
   - After re-ingesting a changed repo, the old entry is gone and the question misses.
   - Deleting the source removes the entries.
5. **Token budget and assembler:** budgets sum to at most the context window, surplus is redistributed, overlapping chunks are merged, truncation happens only at line boundaries, and the lowest-ranked chunks are dropped first.
6. **STM:** the window size is respected, compaction triggers at the threshold and writes `rolling_summary`, and users and tenants cannot read each other's sessions.
7. **LTM:** a preference in a turn is extracted and upserted (no duplicate rows), and the relevant memory appears in the assembled prompt.
8. **SSE contract:**
   - `POST /query/stream` emits `intent`, `plan`, `retrieval`, `cache`, `token`…, `citations` and `done`, in order.
   - Every cited `[file:start-end]` exists among the retrieved chunks.
   - `query_metrics` receives a row.
   - Viewers may query, and another tenant's `source_id` returns 404.
9. **Offline mode:** with no API keys, `/query` returns a non-empty answer with citations from the offline synthesizer.

### Process

1. Inspect the repository and post a short file-by-file plan for Phase 3. Then implement it.
2. Run `pytest -q` on SQLite, and on Postgres + pgvector if Docker is available. Start `uvicorn app.main:app` and make one real `/query/stream` call against an ingested repository.
3. Finish with a concise summary of the files created and modified, the test results for both backends, the decisions and trade-offs, and the known limitations. Then stop and ask **"Ready for Phase 4?"** Phase 4 covers guardrails, the resilient LLM gateway, `/metrics`, and the RAG evaluation harness.
