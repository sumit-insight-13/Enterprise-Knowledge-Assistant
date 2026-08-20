# 🤖 Enterprise Knowledge Assistant

An enterprise-grade **RAG (Retrieval-Augmented Generation)** chatbot that lets you ask natural-language questions about your internal PDF documents and get **grounded, source-cited answers** powered by **Azure AI Foundry (GPT-5 Mini)**.

Built with a clean, modular architecture, a professional **Streamlit** chat interface, and a built-in **usage & cost monitoring dashboard**.

---

## ✨ Features

- 📄 **PDF Knowledge Base** – Load one or multiple PDF documents
- 🔎 **RAG Pipeline** – Retrieval-Augmented Generation for accurate, grounded answers
- 🧠 **FAISS Vector Search** – Fast semantic similarity search over document chunks
- 💬 **Professional Chat UI** – Glassmorphism dark theme, ChatGPT-style bubbles, animated typing
- 📤 **Multi-Document Upload** – Upload PDFs directly from the sidebar
- 📚 **Source Citations** – Every answer shows which document and page it came from
- 📊 **Usage & Cost Monitoring** – Tracks tokens, cost, and latency per request in SQLite
- ⚡ **Cached Pipeline** – Embeddings and index are cached for faster responses

---

## 🏗️ Architecture

```
        ┌─────────────┐
        │   PDF Docs  │
        └──────┬──────┘
               │
        ┌──────▼──────┐
        │   Loader    │  (PyPDFLoader)
        └──────┬──────┘
               │
        ┌──────▼──────┐
        │  Chunking   │  (Text splitter)
        └──────┬──────┘
               │
        ┌──────▼──────┐
        │ Embeddings  │  (Sentence Transformers)
        └──────┬──────┘
               │
        ┌──────▼──────┐
        │    FAISS     │  (Vector Store)
        └──────┬──────┘
               │
        ┌──────▼──────┐
        │  Retriever  │  (Top-K similarity search)
        └──────┬──────┘
               │
        ┌──────▼──────┐
        │  GPT-5 Mini │  (Azure AI Foundry)
        └──────┬──────┘
               │
        ┌──────▼──────────────┐
        │ Answer + Sources     │
        │ + Usage Logging (DB) │
        └─────────────────────┘
```

---

## 📁 Project Structure

```
Enterprise-Knowledge-Assistant/
├── chatbot_ui.py              # Streamlit frontend (Chat + Dashboard tabs)
├── app.py                     # CLI entry point (for testing)
├── loaders/
│   └── pdf_loader.py          # PDF loading
├── preprocessing/
│   └── chunking.py            # Text chunking
├── embeddings/
│   └── embedding_model.py     # Embedding model
├── vectorstore/
│   └── faiss_db.py            # FAISS vector store
├── retrieval/
│   └── retriever.py           # Document retriever
├── prompts/
│   └── rag_prompt.py          # Prompt builder
├── llm/
│   └── openrouter.py          # Azure AI Foundry LLM wrapper + usage logging
├── services/
│   └── rag_pipeline.py        # End-to-end RAG pipeline
├── monitoring/
│   ├── database.py            # SQLite usage logging
│   ├── cost.py                # Token counting + cost estimation
│   └── dashboard.py           # Streamlit monitoring dashboard
├── data/
│   └── sample_docs/           # Sample PDF documents
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/sumit-insight-13/Enterprise-Knowledge-Assistant.git
cd Enterprise-Knowledge-Assistant
```

### 2. Create a virtual environment (Python 3.11 recommended)

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS / Linux
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root (see `.env.example`):

```env
OPENAI_API_KEY=your_azure_ai_foundry_key
OPENAI_BASE_URL=https://your-resource.services.ai.azure.com/openai/v1
AZURE_OPENAI_DEPLOYMENT=gpt-5-mini
```

> ⚠️ Never commit your `.env` file. It is already listed in `.gitignore`.

---

## ▶️ Running the App

### Web Interface (recommended)

```bash
streamlit run chatbot_ui.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

- **💬 Chat tab** – Ask questions about your documents
- **📊 Dashboard tab** – View usage, cost, and latency metrics

### CLI (for quick testing)

```bash
python app.py
```

---

## 📊 Usage Monitoring

Every question is logged to a local SQLite database (`data/knowledge_assistant.db`) with:

| Metric | Description |
|---|---|
| `input_tokens` | Tokens sent to the model (question + context) |
| `output_tokens` | Tokens returned by the model |
| `total_cost` | Estimated cost in USD |
| `latency_ms` | Response time in milliseconds |
| `model` | Deployment used (e.g. gpt-5-mini) |

The **Dashboard tab** visualizes totals, per-request logs, and trend charts.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **LLM** | Azure AI Foundry – GPT-5 Mini |
| **Framework** | LangChain |
| **Vector Store** | FAISS |
| **Embeddings** | Sentence Transformers |
| **Frontend** | Streamlit |
| **Monitoring** | SQLite + Pandas |
| **Language** | Python 3.11 |

---

## 🗺️ Roadmap

- [ ] Persistent FAISS index (avoid re-indexing on every run)
- [ ] Multiple document upload with metadata filtering
- [ ] Chat history persistence across sessions
- [ ] RAG evaluation metrics (faithfulness, relevancy)
- [ ] Deploy on Streamlit Community Cloud

---

## 🔒 Security Notes

- API keys are stored in `.env` (git-ignored) or Streamlit secrets — never hardcoded.
- Uploaded documents and the usage database stay local by default.

---

## 👤 Author

**Sumit Malan**
Software Engineer

---

## 📄 License

This project is licensed under the MIT License – see the `LICENSE` file for details.
