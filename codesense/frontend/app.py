import streamlit as st
import requests
import json
import uuid
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="CodeSense 2.0 | Modern Codebase RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# --- Initialize Session State ---
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "inspect_file" not in st.session_state:
    st.session_state["inspect_file"] = None
if "inspect_lines" not in st.session_state:
    st.session_state["inspect_lines"] = (1, 100)

# --- Premium Glassmorphic Styles ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    .stApp {
        background: radial-gradient(circle at 10% 20%, #0d1322 0%, #030712 100%);
        color: #f3f4f6;
    }
    
    /* Header Gradient & Badges */
    .brand-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
        letter-spacing: -0.04rem;
    }
    
    .badge-pill {
        display: inline-flex;
        align-items: center;
        background: rgba(99, 102, 241, 0.15);
        color: #818cf8;
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 9999px;
        padding: 0.2rem 0.75rem;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.8rem;
        vertical-align: middle;
    }
    
    .badge-tag {
        display: inline-block;
        background: rgba(6, 182, 212, 0.12);
        color: #22d3ee;
        border: 1px solid rgba(6, 182, 212, 0.25);
        border-radius: 6px;
        padding: 0.15rem 0.5rem;
        font-size: 0.75rem;
        font-weight: 500;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(3, 7, 18, 0.75) !important;
        backdrop-filter: blur(16px);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1.25rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(8px);
        transition: border-color 0.25s ease, transform 0.25s ease;
    }
    .glass-card:hover {
        border-color: rgba(99, 102, 241, 0.35);
        transform: translateY(-1px);
    }
    
    /* Metric Cards */
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05rem;
        color: #9ca3af;
    }
    
    /* Citation Chips */
    .citation-btn {
        display: inline-flex;
        align-items: center;
        background: rgba(168, 85, 247, 0.15);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.35);
        border-radius: 8px;
        padding: 0.3rem 0.7rem;
        font-size: 0.82rem;
        font-family: 'JetBrains Mono', monospace;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
        text-decoration: none;
    }
    .citation-btn:hover {
        background: rgba(168, 85, 247, 0.3);
        color: #ffffff;
    }

    /* Trace pill */
    .trace-item {
        font-size: 0.85rem;
        color: #94a3b8;
        padding: 0.25rem 0.5rem;
        border-left: 2px solid #6366f1;
        margin-bottom: 0.4rem;
        background: rgba(99, 102, 241, 0.05);
        border-radius: 0 6px 6px 0;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
def fetch_api(endpoint: str, method: str = "GET", payload: dict = None):
    try:
        url = f"{API_URL}{endpoint}"
        if method == "POST":
            return requests.post(url, json=payload, timeout=90)
        return requests.get(url, params=payload, timeout=30)
    except Exception as e:
        st.error(f"Failed to connect to backend at {API_URL}: {e}")
        return None

# --- Top Header ---
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("<span class='brand-title'>🧠 CodeSense</span><span class='badge-pill'>v2.0 Modern RAG</span>", unsafe_allow_html=True)
    st.caption("Contextual Syntax Chunking • AST Symbol Catalog • Hybrid Search (Dense + BM25) • Neural Reranker")

with col_h2:
    health_res = fetch_api("/")
    if health_res and health_res.status_code == 200:
        health_data = health_res.json()
        provider_name = health_data.get("active_provider", "local").upper()
        st.success(f"● Engine: {provider_name}")
    else:
        st.error("● Backend Offline")

st.markdown("---")

# --- Sidebar: Multi-Repo Management & RAG Parameters ---
with st.sidebar:
    st.markdown("### 🗂️ Repositories")
    
    # 1. Fetch available repos
    repos_res = fetch_api("/repos")
    active_repo_id = None
    repo_list = []
    
    if repos_res and repos_res.status_code == 200:
        repos_data = repos_res.json()
        active_repo_id = repos_data.get("active_repo_id")
        repo_list = repos_data.get("repositories", [])
    
    repo_options = [r["repo_id"] for r in repo_list]
    
    if repo_options:
        selected_idx = repo_options.index(active_repo_id) if active_repo_id in repo_options else 0
        selected_repo = st.selectbox(
            "Active Repository",
            options=repo_options,
            index=selected_idx,
            help="Switch between previously ingested codebases without re-indexing."
        )
        if selected_repo != active_repo_id:
            fetch_api("/repos/active", method="POST", payload={"repo_id": selected_repo})
            st.rerun()
    else:
        st.info("No repositories indexed yet. Ingest your first repository below.")

    # 2. Ingest New Repository Expander
    with st.expander("➕ Ingest New Repository", expanded=(len(repo_options) == 0)):
        new_repo_url = st.text_input(
            "GitHub URL",
            placeholder="https://github.com/username/repository",
            key="new_repo_url"
        )
        if st.button("🚀 Ingest & Index", use_container_width=True, type="primary"):
            if new_repo_url:
                with st.status("Ingesting and indexing repository...", expanded=True) as status:
                    st.write("1. Cloning repository to isolated storage...")
                    st.write("2. Syntax-aware hierarchical chunking & AST symbol extraction...")
                    st.write("3. Generating dense FAISS embeddings & BM25 sparse index...")
                    res = fetch_api("/ingest", method="POST", payload={"repo_url": new_repo_url})
                    if res and res.status_code == 200:
                        status.update(label="✅ Ingestion and Indexing complete!", state="complete")
                        st.toast("Repository indexed successfully!", icon="🎉")
                        st.rerun()
                    else:
                        err = res.json().get("detail", "Ingestion failed") if res else "Connection error"
                        status.update(label="❌ Ingestion failed", state="error")
                        st.error(err)
            else:
                st.warning("Please enter a valid GitHub URL.")

    st.markdown("---")
    
    # 3. Modern RAG Hyperparameter Controls
    st.markdown("### ⚙️ RAG Hyperparameters")
    top_k = st.slider("Top-K Candidates", min_value=1, max_value=12, value=5, help="Number of retrieved code chunks passed to the reasoning agent.")
    alpha = st.slider(
        "Hybrid Search Alpha (Dense vs Sparse)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="0.0 = Pure BM25 Keyword Search | 0.5 = Balanced RRF | 1.0 = Pure Dense Semantic Vector Search"
    )
    use_reranker = st.toggle("Neural Cross-Encoder Re-ranker", value=True, help="Re-scores top candidate chunks with FlashRank to eliminate distractor chunks.")

# --- Main Workspace: Tabs Interface ---
tab_chat, tab_intelligence, tab_symbols, tab_inspector = st.tabs([
    "💬 Code Q&A Agent",
    "📊 Repo Intelligence",
    "🏷️ AST Symbol Catalog",
    "🔍 Code Inspector"
])

# Fetch active repo metadata
active_meta = None
if active_repo_id:
    active_res = fetch_api("/repos/active")
    if active_res and active_res.status_code == 200:
        active_meta = active_res.json().get("active_repo")

# ==========================================
# TAB 1: CODE Q&A AGENT (MODERN STREAMING RAG)
# ==========================================
with tab_chat:
    if not active_repo_id or not active_meta:
        st.info("👉 Ingest or select a repository in the sidebar to begin querying.")
    else:
        st.markdown(f"**Querying:** `{active_meta.get('repo_url')}`")
        
        # Display Conversation History
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
                # Show citations if attached
                if "citations" in msg and msg["citations"]:
                    st.markdown("**📑 Source Citations:**")
                    c_cols = st.columns(len(msg["citations"][:4]))
                    for i, c in enumerate(msg["citations"][:4]):
                        with c_cols[i]:
                            label = f"{c['file_path']} (L{c['start_line']}-{c['end_line']})"
                            if st.button(f"📄 {label}", key=f"cbtn_{msg.get('id', uuid.uuid4())}_{i}", use_container_width=True):
                                st.session_state["inspect_file"] = c["file_path"]
                                st.session_state["inspect_lines"] = (c["start_line"], c["end_line"])
                                st.toast(f"Loaded {c['file_path']} into Code Inspector tab!", icon="🔍")

        # Chat Input
        if question := st.chat_input("Ask anything about this codebase (e.g. 'How does authentication work?', 'Where is DB connection configured?')"):
            with st.chat_message("user"):
                st.markdown(question)
            
            st.session_state["chat_history"].append({"role": "user", "content": question, "id": str(uuid.uuid4())})

            with st.chat_message("assistant"):
                trace_container = st.empty()
                response_container = st.empty()
                
                traces = []
                citations = []
                answer_tokens = []

                # Execute RAG query
                with st.spinner("Retrieving code chunks & reasoning..."):
                    res = fetch_api(
                        "/chat",
                        method="POST",
                        payload={
                            "question": question,
                            "session_id": st.session_state["session_id"],
                            "repo_id": active_repo_id,
                            "top_k": top_k,
                            "alpha": alpha,
                            "use_reranker": use_reranker
                        }
                    )
                
                if res and res.status_code == 200:
                    data = res.json()
                    answer = data.get("answer", "")
                    citations = data.get("citations", [])
                    traces = data.get("trace", [])

                    # Render Thought Trace
                    with st.expander("⚡ Agent Retrieval & Reasoning Trace", expanded=False):
                        for t in traces:
                            st.markdown(f"<div class='trace-item'>{t}</div>", unsafe_allow_html=True)
                    
                    response_container.markdown(answer)

                    # Render Citations
                    if citations:
                        st.markdown("**📑 Source Citations & References:**")
                        c_cols = st.columns(min(len(citations), 4))
                        for i, c in enumerate(citations[:4]):
                            with c_cols[i]:
                                label = f"{c['file_path']} (L{c['start_line']}-{c['end_line']})"
                                if st.button(f"📄 {label}", key=f"new_cbtn_{i}", use_container_width=True):
                                    st.session_state["inspect_file"] = c["file_path"]
                                    st.session_state["inspect_lines"] = (c["start_line"], c["end_line"])
                                    st.toast(f"Loaded {c['file_path']} in Code Inspector!", icon="🔍")

                        # Deep inspection of retrieved chunks
                        with st.expander("🔎 Inspect Retrieved Chunks & Scores", expanded=False):
                            for c in citations:
                                st.markdown(f"**File:** `{c['file_path']}` (Lines {c['start_line']}-{c['end_line']}) | **Scope:** `{c.get('scope')}` | **Score:** `{c.get('score')}`")
                                st.code(c.get("preview", ""), language="python")
                                st.markdown("---")

                    st.session_state["chat_history"].append({
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "id": str(uuid.uuid4())
                    })
                else:
                    err_msg = res.json().get("detail", "Error processing request") if res else "Backend unreachable"
                    st.error(f"Query Error: {err_msg}")

# ==========================================
# TAB 2: REPO INTELLIGENCE DASHBOARD
# ==========================================
with tab_intelligence:
    if active_meta and "report" in active_meta:
        report = active_meta["report"]
        
        # 4 Metric Cards
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
            <div class='glass-card'>
                <div class='metric-label'>Indexed Files</div>
                <div class='metric-value'>{report.get('file_count', 0)}</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class='glass-card'>
                <div class='metric-label'>Lines of Code</div>
                <div class='metric-value'>{report.get('total_loc', 0):,}</div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class='glass-card'>
                <div class='metric-label'>Semantic Chunks</div>
                <div class='metric-value'>{report.get('chunk_count', 0)}</div>
            </div>
            """, unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
            <div class='glass-card'>
                <div class='metric-label'>AST Symbols</div>
                <div class='metric-value'>{report.get('symbol_count', 0)}</div>
            </div>
            """, unsafe_allow_html=True)

        col_left, col_right = st.columns([1, 1], gap="large")

        with col_left:
            # Technology Ecosystem Tags
            st.markdown("#### 🛠️ Detected Stack & Ecosystem")
            ecosystem = report.get("ecosystem", [])
            if ecosystem:
                badges_html = "".join([f"<span class='badge-tag'>{tag}</span>" for tag in ecosystem])
                st.markdown(badges_html, unsafe_allow_html=True)
            else:
                st.write("No distinct ecosystem markers detected.")

            st.markdown("<br/>", unsafe_allow_html=True)

            # Languages Breakdown
            st.markdown("#### 💻 Languages Distribution")
            languages = report.get("languages", {})
            for lang, count in languages.items():
                st.markdown(f"- **{lang.upper()}**: {count} files")

            st.markdown("<br/>", unsafe_allow_html=True)

            # Entry Points
            st.markdown("#### 🚪 Key Entry Points")
            entry_points = report.get("entry_points", [])
            if entry_points:
                for ep in entry_points:
                    st.markdown(f"- `{ep}`")
            else:
                st.write("No standard entry points found.")

        with col_right:
            # Complex Files
            st.markdown("#### 🔥 Most Complex Files (by Chunk Density)")
            complex_files = report.get("top_complex_files", [])
            for item in complex_files:
                col_f1, col_f2 = st.columns([3, 1])
                with col_f1:
                    st.markdown(f"`{item['file_path']}`")
                with col_f2:
                    st.caption(f"{item['chunk_count']} chunks")

            # README Snippet
            st.markdown("<br/>", unsafe_allow_html=True)
            st.markdown("#### 📖 README Preview")
            st.text_area("README.md", report.get("readme_snippet", "No README"), height=160, disabled=True)
    else:
        st.info("Select or ingest a repository to view its intelligence report.")

# ==========================================
# TAB 3: AST SYMBOL CATALOG
# ==========================================
with tab_symbols:
    st.markdown("### 🏷️ Code Symbol Table (Classes, Functions, Interfaces)")
    st.caption("Deterministic AST-indexed symbols allowing instant navigation without semantic fuzziness.")
    
    sym_query = st.text_input("Search Symbols (e.g. 'User', 'authenticate', 'Router')", key="sym_search_input")
    
    if sym_query and active_repo_id:
        sym_res = fetch_api(f"/symbols?query={sym_query}&repo_id={active_repo_id}")
        if sym_res and sym_res.status_code == 200:
            symbols = sym_res.json().get("symbols", [])
            if symbols:
                st.success(f"Found {len(symbols)} matching symbol(s):")
                for s in symbols:
                    with st.container():
                        c1, c2, c3 = st.columns([2, 1, 1])
                        with c1:
                            st.markdown(f"**{s.get('type', 'symbol').upper()}:** `{s.get('name')}`")
                            st.caption(f"Signature: `{s.get('signature')}`")
                        with c2:
                            st.markdown(f"📁 `{s.get('file_path')}`")
                            st.caption(f"Lines: {s.get('start_line')}-{s.get('end_line')}")
                        with c3:
                            if st.button("Inspect Code", key=f"sym_btn_{s.get('name')}_{s.get('start_line')}"):
                                st.session_state["inspect_file"] = s.get("file_path")
                                st.session_state["inspect_lines"] = (s.get("start_line"), s.get("end_line") + 10)
                                st.toast(f"Loaded {s.get('name')} in Code Inspector!", icon="🔍")
                        st.markdown("---")
            else:
                st.warning(f"No symbols matching '{sym_query}' found in AST catalog.")
        else:
            st.error("Failed to query symbol catalog.")
    elif not active_repo_id:
        st.info("Please select an active repository first.")
    else:
        st.write("Type a symbol name above to search classes, functions, and interfaces.")

# ==========================================
# TAB 4: INTERACTIVE CODE INSPECTOR
# ==========================================
with tab_inspector:
    st.markdown("### 🔍 Interactive Code Inspector")
    st.caption("Inspect exact source code lines directly within the platform.")
    
    if active_repo_id:
        file_to_inspect = st.text_input(
            "File Path (relative to repo root)",
            value=st.session_state.get("inspect_file") or "README.md"
        )
        l_col1, l_col2 = st.columns(2)
        with l_col1:
            s_line = st.number_input("Start Line", min_value=1, value=int(st.session_state.get("inspect_lines", (1, 100))[0]))
        with l_col2:
            e_line = st.number_input("End Line", min_value=1, value=int(st.session_state.get("inspect_lines", (1, 100))[1]))

        if st.button("Inspect File Lines", type="primary"):
            file_res = fetch_api(f"/file?file_path={file_to_inspect}&start_line={s_line}&end_line={e_line}&repo_id={active_repo_id}")
            if file_res and file_res.status_code == 200:
                fdata = file_res.json()
                st.markdown(f"**Showing `{fdata.get('file_path')}` (Lines {fdata.get('start_line')} to {fdata.get('end_line')} of {fdata.get('total_lines')})**")
                st.code(fdata.get("content", ""), language="python")
            else:
                err = file_res.json().get("detail", "File not found") if file_res else "Failed to load file"
                st.error(err)
    else:
        st.info("Please select an active repository first.")
