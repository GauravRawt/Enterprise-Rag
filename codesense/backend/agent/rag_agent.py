import re
import json
from typing import Generator, List, Dict, Any, Optional
from llm.provider import LLMGateway
from storage.repo_manager import RepoManager
from .agent_tools import AgentTools
from .memory import SessionMemory

SYSTEM_PROMPT = """You are CodeSense, an expert AI Software Architect and Code Intelligence Agent.
You answer technical questions about a codebase using retrieved code snippets, AST symbols, and file contexts.

CORE RULES:
1. Always ground your explanations in the provided code snippets.
2. Cite your sources accurately with exact file path and line numbers (e.g. `src/auth.py (Lines 15-32)`).
3. If code blocks are relevant, include concise snippets with language syntax highlighting.
4. Explain the 'why' and architectural relationships (e.g., how modules interact, data flow, parameters).
5. If the retrieved context does not contain enough information to answer definitively, state what is known from the code and what remains ambiguous.
"""

class CodebaseRAGAgent:
    """
    Modern RAG Agent for Codebase Intelligence.
    Combines hybrid retrieval, AST symbol resolution, multi-stage reasoning,
    and verified source citation grounding.
    """

    def __init__(self, repo_manager: RepoManager, tools: AgentTools, llm_gateway: Optional[LLMGateway] = None):
        self.repo_manager = repo_manager
        self.tools = tools
        self.llm = llm_gateway or LLMGateway()
        self.memory = SessionMemory()

    def query(
        self,
        question: str,
        session_id: str,
        repo_id: str,
        top_k: int = 5,
        alpha: float = 0.5,
        use_reranker: bool = True
    ) -> Dict[str, Any]:
        """
        Executes complete RAG query pipeline synchronously.
        """
        trace = []
        trace.append(f"🔍 Analyzing query intent: '{question}'")

        # 1. Check for identifier / symbol mentions
        words = re.findall(r"[A-Za-z0-9_]{3,}", question)
        symbols_found = []
        for word in words[:4]:
            syms = self.tools.lookup_symbol(word, repo_id)
            if syms:
                symbols_found.extend(syms[:2])

        if symbols_found:
            trace.append(f"📌 Found {len(symbols_found)} matching AST symbol(s) in catalog.")

        # 2. Hybrid Retrieval
        trace.append(f"⚡ Running Hybrid Search (Dense + BM25, Alpha={alpha}, Rerank={use_reranker})")
        retrieved_chunks = self.tools.hybrid_search_code(
            query=question,
            top_k=top_k,
            alpha=alpha,
            use_reranker=use_reranker
        )
        trace.append(f"📥 Retrieved {len(retrieved_chunks)} high-relevance code chunks.")

        # 3. Build Context Prompt
        context_blocks = []
        citations = []

        # Add symbols context
        if symbols_found:
            sym_text = "### Known AST Code Symbols:\n"
            for s in symbols_found:
                sym_text += f"- {s.get('type', 'symbol').upper()}: `{s.get('name')}` at `{s.get('file_path')}` (line {s.get('start_line')})\n"
            context_blocks.append(sym_text)

        # Add chunk contexts
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            meta = chunk.get("metadata", {})
            file_path = meta.get("file_path", "unknown")
            start_line = meta.get("start_line", 1)
            end_line = meta.get("end_line", 1)
            score = chunk.get("final_score", 0.0)

            citations.append({
                "id": idx,
                "file_path": file_path,
                "start_line": start_line,
                "end_line": end_line,
                "score": score,
                "scope": meta.get("scope", "module"),
                "preview": chunk.get("content", "")[:350]
            })

            context_blocks.append(
                f"--- Code Snippet {idx} ---\n"
                f"File: {file_path} (Lines {start_line}-{end_line})\n"
                f"Scope: {meta.get('scope', 'module')}\n"
                f"Relevance Score: {score}\n\n"
                f"```\n{chunk.get('content', '')}\n```\n"
            )

        chat_history = self.memory.get_formatted_history(session_id)

        user_prompt = (
            f"Conversation History:\n{chat_history}\n\n"
            f"Retrieved Codebase Context:\n\n"
            f"{''.join(context_blocks)}\n\n"
            f"User Question: {question}\n\n"
            f"Please provide an in-depth answer with exact code references and citations."
        )

        trace.append("🤖 Generating answer via LLM Gateway...")
        answer = self.llm.complete(SYSTEM_PROMPT, user_prompt)

        # Save to session memory
        self.memory.add_user_message(session_id, question)
        self.memory.add_assistant_message(session_id, answer)

        return {
            "answer": answer,
            "citations": citations,
            "trace": trace,
            "status": "success",
            "provider": self.llm.get_active_provider()
        }

    def stream_query(
        self,
        question: str,
        session_id: str,
        repo_id: str,
        top_k: int = 5,
        alpha: float = 0.5,
        use_reranker: bool = True
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Streams query events (thought traces, citations, and answer tokens).
        """
        yield {"type": "trace", "message": f"🔍 Analyzing query intent: '{question}'"}

        # 1. AST Symbol lookup
        words = re.findall(r"[A-Za-z0-9_]{3,}", question)
        symbols_found = []
        for word in words[:4]:
            syms = self.tools.lookup_symbol(word, repo_id)
            if syms:
                symbols_found.extend(syms[:2])

        if symbols_found:
            yield {"type": "trace", "message": f"📌 Found {len(symbols_found)} matching AST symbol(s) in catalog."}

        # 2. Hybrid Retrieval
        yield {"type": "trace", "message": f"⚡ Running Hybrid Search (Dense + BM25, Alpha={alpha}, Rerank={use_reranker})"}
        retrieved_chunks = self.tools.hybrid_search_code(
            query=question,
            top_k=top_k,
            alpha=alpha,
            use_reranker=use_reranker
        )
        yield {"type": "trace", "message": f"📥 Retrieved {len(retrieved_chunks)} high-relevance code chunks."}

        context_blocks = []
        citations = []

        if symbols_found:
            sym_text = "### Known AST Code Symbols:\n"
            for s in symbols_found:
                sym_text += f"- {s.get('type', 'symbol').upper()}: `{s.get('name')}` at `{s.get('file_path')}` (line {s.get('start_line')})\n"
            context_blocks.append(sym_text)

        for idx, chunk in enumerate(retrieved_chunks, start=1):
            meta = chunk.get("metadata", {})
            file_path = meta.get("file_path", "unknown")
            start_line = meta.get("start_line", 1)
            end_line = meta.get("end_line", 1)
            score = chunk.get("final_score", 0.0)

            citation = {
                "id": idx,
                "file_path": file_path,
                "start_line": start_line,
                "end_line": end_line,
                "score": score,
                "scope": meta.get("scope", "module"),
                "preview": chunk.get("content", "")[:350]
            }
            citations.append(citation)

            context_blocks.append(
                f"--- Code Snippet {idx} ---\n"
                f"File: {file_path} (Lines {start_line}-{end_line})\n"
                f"Scope: {meta.get('scope', 'module')}\n"
                f"Relevance Score: {score}\n\n"
                f"```\n{chunk.get('content', '')}\n```\n"
            )

        yield {"type": "citations", "citations": citations}

        chat_history = self.memory.get_formatted_history(session_id)
        user_prompt = (
            f"Conversation History:\n{chat_history}\n\n"
            f"Retrieved Codebase Context:\n\n"
            f"{''.join(context_blocks)}\n\n"
            f"User Question: {question}\n\n"
            f"Please provide an in-depth answer with exact code references and citations."
        )

        yield {"type": "trace", "message": "🤖 Synthesizing answer via LLM Gateway..."}

        full_answer = []
        for token in self.llm.stream_complete(SYSTEM_PROMPT, user_prompt):
            full_answer.append(token)
            yield {"type": "token", "token": token}

        completed_answer = "".join(full_answer)
        self.memory.add_user_message(session_id, question)
        self.memory.add_assistant_message(session_id, completed_answer)
        yield {"type": "done", "status": "success"}
