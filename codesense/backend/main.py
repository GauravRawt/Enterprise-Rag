import os
import json
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from storage.repo_manager import RepoManager, sanitize_repo_id
from retrieval.vector_store import DenseVectorStore
from retrieval.bm25_search import BM25SearchEngine
from retrieval.reranker import NeuralReranker
from retrieval.hybrid_retriever import HybridRetriever
from agent.agent_tools import AgentTools
from agent.rag_agent import CodebaseRAGAgent
from llm.provider import LLMGateway
from ingestion import run_ingestion_pipeline

app = FastAPI(
    title="CodeSense Modern RAG API",
    description="Production-grade Codebase Q&A with Hybrid Search, AST Indexing, and Re-ranking",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

repo_manager = RepoManager()
llm_gateway = LLMGateway()
neural_reranker = NeuralReranker()
tools = AgentTools(repo_manager=repo_manager)
rag_agent = CodebaseRAGAgent(repo_manager=repo_manager, tools=tools, llm_gateway=llm_gateway)

# In-memory retriever cache per repo_id
retriever_cache: Dict[str, HybridRetriever] = {}

def get_or_load_retriever(repo_id: str) -> HybridRetriever:
    if repo_id in retriever_cache:
        return retriever_cache[repo_id]

    index_dir = repo_manager.get_index_dir(repo_id)
    if not repo_manager.is_indexed(repo_id):
        raise HTTPException(
            status_code=404,
            detail=f"Repository '{repo_id}' has not been indexed yet. Please ingest it first."
        )

    vector_store = DenseVectorStore.load(str(index_dir))
    bm25_engine = BM25SearchEngine.load(str(index_dir / "bm25.pkl"))
    retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_engine=bm25_engine,
        reranker=neural_reranker
    )
    retriever_cache[repo_id] = retriever
    return retriever

# --- Pydantic Models ---
class IngestRequest(BaseModel):
    repo_url: str

class IngestResponse(BaseModel):
    status: str
    repo_id: str
    file_count: int
    chunk_count: int
    symbol_count: int
    report: Dict[str, Any]

class SwitchRepoRequest(BaseModel):
    repo_id: str

class ChatRequest(BaseModel):
    question: str
    session_id: str = "default_session"
    repo_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=15)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    use_reranker: bool = True

class ChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    trace: List[str]
    status: str
    provider: str

# --- Endpoints ---

@app.get("/")
def root():
    return {
        "name": "CodeSense Modern RAG Engine",
        "version": "2.0.0",
        "active_provider": llm_gateway.get_active_provider(),
        "active_repo": repo_manager.get_active_repo_id(),
        "features": [
            "Contextual Syntax Chunking",
            "AST Code Symbol Table",
            "Hybrid Search (Dense FAISS + Code BM25)",
            "Neural Cross-Encoder Re-ranking",
            "Multi-Repository Isolation",
            "SSE Real-Time Streaming"
        ]
    }

@app.post("/ingest", response_model=IngestResponse)
async def ingest_repository_endpoint(request: IngestRequest):
    """
    Ingests and indexes a public GitHub repository.
    """
    try:
        result = run_ingestion_pipeline(request.repo_url, repo_manager)
        repo_id = result["repo_id"]
        # Pre-warm retriever cache
        get_or_load_retriever(repo_id)
        return IngestResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.get("/repos")
def list_repositories_endpoint():
    """Returns all ingested repositories and active selection."""
    return {
        "active_repo_id": repo_manager.get_active_repo_id(),
        "repositories": repo_manager.list_repositories()
    }

@app.post("/repos/active")
def switch_active_repository(request: SwitchRepoRequest):
    """Switches current active repository."""
    success = repo_manager.set_active_repo(request.repo_id)
    if not success:
        raise HTTPException(status_code=404, detail="Repository ID not found in registry.")
    return {"status": "success", "active_repo_id": request.repo_id}

@app.get("/repos/active")
def get_active_repo_info():
    """Gets metadata and report of current active repo."""
    active_id = repo_manager.get_active_repo_id()
    if not active_id:
        return {"active_repo": None}
    meta = repo_manager.get_repo_metadata(active_id)
    return {"active_repo": meta}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Synchronous modern RAG reasoning query.
    """
    target_repo_id = request.repo_id or repo_manager.get_active_repo_id()
    if not target_repo_id:
        raise HTTPException(status_code=400, detail="No active repository selected. Please ingest a repo first.")

    retriever = get_or_load_retriever(target_repo_id)
    tools.set_retriever(retriever)

    result = rag_agent.query(
        question=request.question,
        session_id=request.session_id,
        repo_id=target_repo_id,
        top_k=request.top_k,
        alpha=request.alpha,
        use_reranker=request.use_reranker
    )
    return ChatResponse(**result)

@app.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    """
    Server-Sent Events (SSE) streaming endpoint for live token generation and agent trace.
    """
    target_repo_id = request.repo_id or repo_manager.get_active_repo_id()
    if not target_repo_id:
        raise HTTPException(status_code=400, detail="No active repository selected.")

    retriever = get_or_load_retriever(target_repo_id)
    tools.set_retriever(retriever)

    async def event_generator():
        for event in rag_agent.stream_query(
            question=request.question,
            session_id=request.session_id,
            repo_id=target_repo_id,
            top_k=request.top_k,
            alpha=request.alpha,
            use_reranker=request.use_reranker
        ):
            yield {"data": json.dumps(event)}

    return EventSourceResponse(event_generator())

@app.get("/symbols")
def search_symbols_endpoint(query: str = Query(...), repo_id: Optional[str] = None):
    """Search AST code symbols across classes, functions, and interfaces."""
    target_repo_id = repo_id or repo_manager.get_active_repo_id()
    if not target_repo_id:
        return {"symbols": []}
    matches = tools.lookup_symbol(query, target_repo_id)
    return {"symbols": matches}

@app.get("/file")
def inspect_file_endpoint(
    file_path: str = Query(...),
    start_line: int = Query(1),
    end_line: int = Query(120),
    repo_id: Optional[str] = None
):
    """Returns lines of code for the interactive code inspector."""
    target_repo_id = repo_id or repo_manager.get_active_repo_id()
    if not target_repo_id:
        raise HTTPException(status_code=400, detail="No active repository.")
    data = tools.read_file_lines(target_repo_id, file_path, start_line, end_line)
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data