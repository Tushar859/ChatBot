# Verity

**Answers from your PDFs, checked against their sources.**

Verity is a chat assistant built with LangGraph, Gemini and Streamlit. Upload one or more PDFs and ask questions about them: Verity finds the relevant passages, writes an answer, **checks that answer against the sources**, and shows you the pages it came from. If your PDF doesn't cover the question, it searches the web instead and tells you so. It can also search the web, look up stock prices, and do quick math.

## Features

- **Self-RAG over your PDF.** Retrieves, grades each passage for relevance, answers only from the relevant ones, then checks the answer:
  - *Is it supported?* Every claim must be backed by the sources, or the answer is rewritten.
  - *Is it useful?* If it doesn't answer the question, Verity falls back to a web search.
- **Several PDFs per chat.** Upload many at once, ask across all of them, compare them, or remove one without touching the others. Uploading a file with the same name replaces it.
- **Sources under every answer.** File name and page number with a snippet of the passage, or web page titles and links.
- **Verification badges.** "From your PDF" / "From the web" and "Checked against sources" (or "Not fully verified").
- **Visible reasoning.** A collapsible timeline shows each tool the assistant used and what it found.
- **Tools:** PDF Q&A (Self-RAG), web search (DuckDuckGo), stock prices (Alpha Vantage), calculator.
- **Chats that persist.** Conversations are saved in SQLite, and each chat's PDF index is saved to disk, so everything survives a restart.
- **Private chats.** By default each visitor only sees the chats from their own browser session, so a public deployment never shows one person's chats or PDFs to another.
- **Readable chat titles.** Each chat is named from its first message, for example "IBM Stock Price Today".
- **Private to each chat.** Each chat only sees its own documents.
- **Light and dark themes**, with suggested questions on a new chat.

## How it works

```
You ──► Agent (Gemini, LangGraph)
          │  decides which tool to use
          ├── rag_tool ──► Self-RAG graph
          │                 decide retrieval ─► retrieve from this chat's PDFs (one FAISS index)
          │                 ─► grade relevance ─► generate from context
          │                 ─► check supported ─► (revise once)
          │                 ─► check useful ─► (rewrite query ─► Tavily web search ─► grade ...)
          │                 returns: answer, answered_from, supported, useful, sources
          ├── duckduckgo_search
          ├── get_stock_price
          └── calculator
        ──► streamed answer + tool timeline + sources in Streamlit
```

## Project layout

| File | What it does |
|------|--------------|
| `streamlit_rag_frontend.py` | The Streamlit UI: chat, sidebar, tool timeline, sources |
| `langraph_rag_backend.py` | The agent graph, tools, PDF ingestion (add, replace, remove), saved indexes, chat titles |
| `self_rag.py` | The Self-RAG graph (retrieve, grade, generate, check, web fallback) |
| `models.py` | Creates the Gemini chat model and embeddings from `.env` |
| `.streamlit/config.toml` | Theme (light and dark) |
| `.env.example` | Template for your API keys |

Created at runtime (git-ignored): `chatbot.db` (chat history and titles) and `vectorstores/` (one saved FAISS index per chat, plus `meta.json` listing its PDFs and which chunks belong to each).

## Setup

You need Python 3.11+ and these API keys:

- **Gemini**: [Google AI Studio](https://aistudio.google.com/apikey)
- **Tavily** (web fallback for Self-RAG): [tavily.com](https://tavily.com)
- **Alpha Vantage** (stock prices): [alphavantage.co](https://www.alphavantage.co/support/#api-key)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

Then open `.env` and fill in your keys:

```
GOOGLE_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
TAVILY_API_KEY=...
ALPHAVANTAGE_API_KEY=...
SHOW_ALL_CHATS=true   # on your own computer: list every saved chat
```

`GEMINI_API_KEY` works in place of `GOOGLE_API_KEY`.

## Run

```powershell
.venv\Scripts\python -m streamlit run streamlit_rag_frontend.py
```

Open the URL it prints (usually http://localhost:8501), upload one or more PDFs in the sidebar, and ask a question.

## Configuration

| Setting | Where | Default |
|---------|-------|---------|
| Chat model | `GEMINI_MODEL` in `.env` | `gemini-3.5-flash-lite` |
| Embedding model | `GEMINI_EMBEDDING_MODEL` in `.env` | `models/gemini-embedding-001` |
| Chunk size / overlap | `ingest_pdf` in `langraph_rag_backend.py` | 600 / 150 characters |
| Passages retrieved | `K_SINGLE` / `K_MULTI` in `langraph_rag_backend.py` | 4 for one PDF, 6 for several |
| Web fallback attempts | `MAX_WEB_ATTEMPTS` in `self_rag.py` | 1 |
| Answer rewrites | `MAX_REVISIONS` in `self_rag.py` | 1 |
| Chat database path | `CHATBOT_DB` environment variable | `chatbot.db` |
| List every saved chat | `SHOW_ALL_CHATS` in `.env` | `false` (each visitor sees only their own chats) |

If you change the embedding model, re-upload your PDFs: saved indexes were built with the old model.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub. `.env`, `chatbot.db` and `vectorstores/` are git-ignored, so no keys or chats are uploaded.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and choose **Create app → Deploy a public app from GitHub**.
3. Set the repository, branch `main`, and main file `streamlit_rag_frontend.py`.
4. Under **Advanced settings**, pick **Python 3.11** and paste your keys into **Secrets**:

   ```toml
   GOOGLE_API_KEY = "your-key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
   TAVILY_API_KEY = "your-key"
   ALPHAVANTAGE_API_KEY = "your-key"
   ```

   Do not set `SHOW_ALL_CHATS` there: leaving it unset keeps every visitor's chats private.
5. Click **Deploy**.

On the free tier, chats and uploaded PDFs are wiped whenever the app restarts or wakes from sleep, and every visitor shares your API quotas.

## Known limitations

- Scanned or image-only PDFs have no text to index. They are rejected with a message (no OCR yet).
- All PDFs in a chat share one search, so with many large PDFs the 6 retrieved passages may not cover every file. Naming the file in your question helps, but search is not filtered to one file.
- A PDF answer makes several Gemini calls (relevance grading and the two checks), so it takes noticeably longer than a plain chat reply.
- `gemini-3.5-flash-lite` ignores the temperature setting, so grading can vary slightly between runs.
- In private mode a chat is tied to the browser tab: reloading the page starts fresh (the old chat is still saved, just no longer listed).
- Saved indexes are loaded with FAISS's pickle loader. Only load `vectorstores/` folders this app created.
