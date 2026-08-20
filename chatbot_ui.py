import time
from pathlib import Path

import streamlit as st

from loaders.pdf_loader import PDFLoader
from preprocessing.chunking import TextChunker
from embeddings.embedding_model import EmbeddingModel
from vectorstore.faiss_db import FAISSVectorStore
from services.rag_pipeline import RAGPipeline
from monitoring.dashboard import render_dashboard


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CONSTANTS
# ============================================================

BRAND_NAME = "Enterprise AI Workspace"
APP_NAME = "Enterprise Knowledge Assistant"
MODEL_NAME = "GPT-5 Mini"

DEFAULT_DOC_PATH = Path("data/sample_docs/model_testing_pdf.pdf")
UPLOAD_DIR = Path("data/uploaded_docs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "knowledge_base_version" not in st.session_state:
    st.session_state.knowledge_base_version = 1


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background:
            radial-gradient(circle at 0% 0%, rgba(56,189,248,0.16), transparent 30%),
            radial-gradient(circle at 100% 0%, rgba(139,92,246,0.18), transparent 30%),
            radial-gradient(circle at 50% 100%, rgba(37,99,235,0.08), transparent 35%),
            linear-gradient(135deg, #020617 0%, #0b1120 45%, #111827 100%);
        color: #e5e7eb;
    }

    .main .block-container { max-width: 1500px; padding-top: 2rem; padding-bottom: 5rem; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(2,6,23,0.98), rgba(8,15,32,0.97));
        border-right: 1px solid rgba(148,163,184,0.15);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; background: rgba(15,23,42,0.55); border: 1px solid rgba(148,163,184,0.18);
        border-radius: 16px; padding: 6px; margin-bottom: 18px;
    }
    .stTabs [data-baseweb="tab"] { border-radius: 12px; padding: 8px 18px; color: #cbd5e1; font-weight: 600; }
    .stTabs [aria-selected="true"] { background: linear-gradient(90deg, #2563eb, #7c3aed); color: #ffffff !important; }

    .brand-card {
        background: linear-gradient(135deg, rgba(14,165,233,0.18), rgba(99,102,241,0.16), rgba(168,85,247,0.12));
        border: 1px solid rgba(148,163,184,0.22); border-radius: 22px; padding: 20px; margin-bottom: 22px;
        box-shadow: 0 18px 50px rgba(0,0,0,0.38); backdrop-filter: blur(20px);
    }
    .brand-title { color:#fff; font-size:21px; font-weight:800; letter-spacing:-0.02em; margin-bottom:7px; }
    .brand-subtitle { color:#94a3b8; font-size:12px; line-height:1.6; }

    .azure-header {
        position: relative; overflow: hidden;
        background: linear-gradient(135deg, rgba(15,23,42,0.84), rgba(30,41,59,0.65));
        border: 1px solid rgba(148,163,184,0.20); border-radius: 28px; padding: 30px 34px; margin-bottom: 22px;
        box-shadow: 0 25px 70px rgba(0,0,0,0.40); backdrop-filter: blur(20px);
    }
    .azure-header::before {
        content:""; position:absolute; width:240px; height:240px; top:-140px; right:-80px;
        border-radius:50%; background:rgba(56,189,248,0.12); filter:blur(10px);
    }
    .azure-top-line {
        display:flex; align-items:center; gap:9px; color:#94a3b8;
        font-size:11px; font-weight:700; letter-spacing:0.12em; margin-bottom:12px;
    }
    .azure-dot { width:8px; height:8px; border-radius:50%; background:#38bdf8; box-shadow:0 0 15px rgba(56,189,248,0.95); }
    .hero-title {
        position:relative; font-size:42px; font-weight:800; line-height:1.1; letter-spacing:-0.045em;
        background:linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom:12px;
    }
    .hero-subtitle { position:relative; color:#cbd5e1; font-size:15px; max-width:900px; line-height:1.7; }

    .badge-row { display:flex; flex-wrap:wrap; gap:9px; margin-top:20px; }
    .badge {
        display:inline-flex; align-items:center; gap:7px;
        background:rgba(30,41,59,0.72); border:1px solid rgba(148,163,184,0.22);
        color:#e2e8f0; border-radius:999px; padding:8px 14px; font-size:12px; font-weight:600; backdrop-filter:blur(10px);
    }
    .badge-blue { border-color:rgba(56,189,248,0.38); background:rgba(14,165,233,0.10); }
    .badge-purple { border-color:rgba(168,85,247,0.38); background:rgba(139,92,246,0.10); }
    .badge-green { border-color:rgba(34,197,94,0.38); background:rgba(34,197,94,0.08); }

    section[data-testid="stSidebar"] h3 { color:#e2e8f0; font-weight:700; font-size:15px; }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
        background:rgba(15,23,42,0.65); border:1px solid rgba(148,163,184,0.16); border-radius:16px; padding:8px;
    }

    .doc-chip {
        display:flex; align-items:center;
        background:linear-gradient(135deg, rgba(30,41,59,0.88), rgba(15,23,42,0.78));
        border:1px solid rgba(148,163,184,0.20); border-radius:14px; padding:10px 12px;
        color:#dbeafe; margin-bottom:8px; font-size:12px; word-break:break-word; transition:0.2s ease;
    }
    .doc-chip:hover { border-color:rgba(56,189,248,0.40); }

    .status-good { background:rgba(34,197,94,0.10); border:1px solid rgba(34,197,94,0.25); color:#bbf7d0;
        border-radius:14px; padding:11px 12px; font-size:12px; line-height:1.5; margin-bottom:12px; }
    .status-warn { background:rgba(245,158,11,0.10); border:1px solid rgba(245,158,11,0.25); color:#fde68a;
        border-radius:14px; padding:11px 12px; font-size:12px; line-height:1.5; margin-bottom:12px; }

    .stButton > button {
        width:100%; min-height:43px; border-radius:14px; border:1px solid rgba(148,163,184,0.22);
        background:linear-gradient(90deg, #2563eb, #7c3aed); color:#fff; font-weight:700; font-size:13px;
        transition: transform .18s ease, filter .18s ease, box-shadow .18s ease;
    }
    .stButton > button:hover { filter:brightness(1.10); transform:translateY(-1px); box-shadow:0 10px 25px rgba(37,99,235,0.25); }

    div[data-testid="stChatMessage"] {
        background:rgba(15,23,42,0.45); border:1px solid rgba(148,163,184,0.13); border-radius:20px;
        padding:12px 15px; margin-bottom:12px; box-shadow:0 10px 30px rgba(0,0,0,0.15); backdrop-filter:blur(12px);
    }

    div[data-testid="stChatInput"] {
        background:rgba(15,23,42,0.90); border:1px solid rgba(148,163,184,0.24); border-radius:22px;
        box-shadow:0 15px 45px rgba(0,0,0,0.35); backdrop-filter:blur(18px);
    }
    div[data-testid="stChatInput"]:focus-within {
        border-color:rgba(56,189,248,0.55);
        box-shadow:0 0 0 1px rgba(56,189,248,0.12), 0 15px 45px rgba(0,0,0,0.35);
    }
    div[data-testid="stChatInput"] textarea { color:#fff !important; font-size:14px !important; }
    div[data-testid="stChatInput"] textarea::placeholder { color:#94a3b8 !important; }

    .source-card {
        background:linear-gradient(135deg, rgba(2,6,23,0.88), rgba(15,23,42,0.75));
        border:1px solid rgba(56,189,248,0.20); border-left:4px solid #38bdf8;
        border-radius:16px; padding:14px 16px; margin:10px 0; color:#cbd5e1; font-size:12px; line-height:1.6;
        box-shadow:0 10px 30px rgba(0,0,0,0.22);
    }
    .source-title { color:#fff; font-size:14px; font-weight:700; margin-bottom:5px; }

    .empty-state { text-align:center; padding:80px 20px 90px; color:#94a3b8; }
    .empty-icon { font-size:48px; margin-bottom:12px; }
    .empty-title { color:#e2e8f0; font-size:23px; font-weight:700; margin-bottom:10px; }
    .empty-text { color:#94a3b8; font-size:13px; max-width:650px; margin:auto; line-height:1.7; }

    .section-divider { height:1px; background:rgba(148,163,184,0.12); margin:18px 0; }

    .system-card { background:rgba(15,23,42,0.60); border:1px solid rgba(148,163,184,0.14);
        border-radius:16px; padding:14px; font-size:12px; line-height:1.8; color:#94a3b8; }
    .system-label { color:#e2e8f0; font-weight:600; }

    @media (max-width: 768px) {
        .hero-title { font-size:30px; }
        .hero-subtitle { font-size:13px; }
        .azure-header { padding:24px; }
        .badge { font-size:11px; padding:7px 11px; }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def save_uploaded_files(uploaded_files):
    saved_paths = []
    for uploaded_file in uploaded_files:
        file_path = UPLOAD_DIR / uploaded_file.name
        with open(file_path, "wb") as file:
            file.write(uploaded_file.getbuffer())
        saved_paths.append(file_path)
    return saved_paths


def get_default_docs():
    return [DEFAULT_DOC_PATH] if DEFAULT_DOC_PATH.exists() else []


def get_uploaded_docs():
    return sorted(UPLOAD_DIR.glob("*.pdf"))


def get_all_available_docs():
    uploaded_docs = get_uploaded_docs()
    return uploaded_docs if uploaded_docs else get_default_docs()


# ============================================================
# BUILD RAG PIPELINE (cached)
# ============================================================

@st.cache_resource(show_spinner=False)
def build_pipeline_cached(file_paths_tuple, knowledge_base_version):
    documents = []
    for file_path in file_paths_tuple:
        documents.extend(PDFLoader(str(file_path)).load())

    if not documents:
        raise ValueError("No documents were found.")

    chunks = TextChunker().split_documents(documents)
    if not chunks:
        raise ValueError("No text chunks were generated.")

    embedding_model = EmbeddingModel().get_model()
    vector_db = FAISSVectorStore(embedding_model).create_index(chunks)
    return RAGPipeline(vector_db)


def build_pipeline(file_paths):
    file_paths_tuple = tuple(str(path) for path in file_paths)
    return build_pipeline_cached(file_paths_tuple, st.session_state.knowledge_base_version)


# ============================================================
# RENDER SOURCE CARDS
# ============================================================

def render_sources(docs):
    if not docs:
        st.info("No source documents returned.")
        return

    for index, doc in enumerate(docs, start=1):
        metadata = getattr(doc, "metadata", {}) or {}
        source = metadata.get("source", "Unknown source")
        page = metadata.get("page_label", metadata.get("page", "N/A"))
        total_pages = metadata.get("total_pages", "N/A")

        st.markdown(
            f"""
            <div class="source-card">
                <div class="source-title">📄 Source {index}</div>
                <div><b>Document:</b> {source}</div>
                <div><b>Page:</b> {page}</div>
                <div><b>Total Pages:</b> {total_pages}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# ANIMATED TYPING
# ============================================================

def animated_write(text):
    placeholder = st.empty()
    current_text = ""
    for word in text.split():
        current_text += word + " "
        placeholder.markdown(current_text)
        time.sleep(0.012)
    placeholder.markdown(current_text.strip())
    return current_text.strip()


# ============================================================
# NORMALIZE PIPELINE RESULT
# ============================================================

def normalize_result(result):
    answer, sources = "", []

    if isinstance(result, dict):
        answer = result.get("answer", result.get("response", result.get("result", "")))
        sources = result.get("source_documents", result.get("sources", []))
    elif isinstance(result, tuple):
        if len(result) >= 1:
            answer = result[0]
        if len(result) >= 2:
            sources = result[1]
    else:
        answer = str(result)

    if not answer:
        answer = "I could not generate an answer from the available enterprise documents."

    return answer, sources


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        f"""
        <div class="brand-card">
            <div class="brand-title">🤖 {BRAND_NAME}</div>
            <div class="brand-subtitle">
                Enterprise-grade document intelligence powered by RAG, FAISS and Azure AI Foundry.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        saved_paths = save_uploaded_files(uploaded_files)
        st.markdown(
            f"""
            <div class="status-good">
                ✅ Uploaded <b>{len(saved_paths)}</b> PDF file(s).<br>
                Click <b>Refresh Knowledge Base</b> to index them.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 📚 Knowledge Base")
    available_docs = get_all_available_docs()

    if available_docs:
        for document in available_docs:
            st.markdown(
                f'<div class="doc-chip">📄&nbsp;&nbsp;{document.name}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="status-warn">⚠️ No PDF documents available.<br>Upload a PDF to start.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    if st.button("🔄 Refresh Knowledge Base", use_container_width=True):
        st.session_state.knowledge_base_version += 1
        st.cache_resource.clear()
        st.session_state.messages = []
        st.success("Knowledge Base refreshed.")
        time.sleep(0.4)
        st.rerun()

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    st.markdown("### ⚙️ System")
    st.markdown(
        f"""
        <div class="system-card">
            <div><span class="system-label">Model:</span> {MODEL_NAME}</div>
            <div><span class="system-label">Vector Store:</span> FAISS</div>
            <div><span class="system-label">Architecture:</span> RAG</div>
            <div><span class="system-label">Documents:</span> {len(available_docs)}</div>
            <div><span class="system-label">Knowledge Version:</span> {st.session_state.knowledge_base_version}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# TABS  (Chat + Dashboard)
# ============================================================

tab_chat, tab_dashboard = st.tabs(["💬 Chat", "📊 Dashboard"])


# ------------------------------------------------------------
# TAB 1 : CHAT
# ------------------------------------------------------------

with tab_chat:

    st.markdown(
        f"""
        <div class="azure-header">
            <div class="azure-top-line">
                <span class="azure-dot"></span>
                AZURE AI WORKSPACE <span>•</span> ENTERPRISE KNOWLEDGE PLATFORM
            </div>
            <div class="hero-title">{APP_NAME}</div>
            <div class="hero-subtitle">
                Ask questions across your enterprise documents using Retrieval-Augmented
                Generation, FAISS vector search, embeddings and Azure AI Foundry.
            </div>
            <div class="badge-row">
                <div class="badge badge-blue">✨ GPT-5 Mini</div>
                <div class="badge badge-purple">🧠 FAISS Vector Search</div>
                <div class="badge badge-green">🔎 RAG Enabled</div>
                <div class="badge">📄 PDF Knowledge Base</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="empty-state">
                <div class="empty-icon">🤖</div>
                <div class="empty-title">Enterprise Knowledge Assistant</div>
                <div class="empty-text">
                    Ask questions about your uploaded enterprise documents.
                    The RAG pipeline will retrieve relevant document sections and generate an answer.
                    <br><br>
                    Try asking: <b>"What is this document about?"</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for message in st.session_state.messages:
        role = message["role"]
        with st.chat_message(role):
            st.markdown(message["content"])
            if role == "assistant" and message.get("sources"):
                with st.expander("📚 View Sources"):
                    render_sources(message["sources"])

    user_prompt = st.chat_input("Ask something about your enterprise documents...")

    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})

        with st.chat_message("user"):
            st.markdown(user_prompt)

        available_docs = get_all_available_docs()

        if not available_docs:
            with st.chat_message("assistant"):
                st.error("No PDF documents are available. Please upload a PDF first.")
            st.stop()

        try:
            with st.spinner("🔎 Searching enterprise knowledge base..."):
                rag_pipeline = build_pipeline(available_docs)
        except Exception as error:
            with st.chat_message("assistant"):
                st.error(f"Failed to build Knowledge Base: {error}")
            st.stop()

        try:
            with st.chat_message("assistant"):
                with st.spinner("🤖 Generating answer..."):
                    result = rag_pipeline.ask(user_prompt)

                answer, sources = normalize_result(result)
                animated_answer = animated_write(answer)

                if sources:
                    with st.expander("📚 View Sources"):
                        render_sources(sources)

                st.session_state.messages.append(
                    {"role": "assistant", "content": animated_answer, "sources": sources}
                )
        except Exception as error:
            with st.chat_message("assistant"):
                st.error(f"Something went wrong: {error}")
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Something went wrong: {error}", "sources": []}
            )


with tab_dashboard:
    render_dashboard()