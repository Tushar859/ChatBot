from __future__ import annotations

import json
import os
import re
import sqlite3
import shutil
import tempfile
import uuid
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Dict, Optional, TypedDict

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import requests

load_dotenv()

from models import get_embeddings, get_llm  # noqa: E402  (needs .env loaded)
from self_rag import build_self_rag_graph, run_self_rag  # noqa: E402

# -------------------
# 1. LLM + embeddings
# -------------------
llm = get_llm()
embeddings = get_embeddings()

# -------------------
# 2. PDF retriever store (per thread)
# -------------------
# Each chat's FAISS index is saved under vectorstores/<thread_id>/ so it
# survives restarts, and is loaded back into memory the first time it's needed.
# A chat can hold several PDFs: they share one index, every chunk is tagged
# with its file name, and meta.json records which chunk ids belong to which file
# so one file can be replaced or removed without touching the others.
BASE_DIR = Path(__file__).resolve().parent
VECTOR_DIR = BASE_DIR / "vectorstores"
K_SINGLE, K_MULTI = 4, 6  # passages retrieved for one PDF / several PDFs

_THREAD_STORES: Dict[str, FAISS] = {}
_THREAD_METADATA: Dict[str, dict] = {}  # thread_id -> {"files": [{filename, pages, chunks, ids}]}


class NoTextInPDF(ValueError):
    """The PDF has no extractable text (e.g. a scanned, image-only PDF)."""


def _thread_dir(thread_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", str(thread_id))
    return VECTOR_DIR / safe


def _migrate_meta(meta: dict, store: FAISS) -> dict:
    """Convert the old one-PDF meta.json ({filename, documents, chunks}) to the files list."""
    if "files" in meta:
        return meta
    return {
        "files": [
            {
                "filename": meta.get("filename", "document.pdf"),
                "pages": meta.get("documents", 0),
                "chunks": meta.get("chunks", 0),
                "ids": list(store.index_to_docstore_id.values()),
            }
        ]
    }


def _save_thread(thread_id: str) -> None:
    folder = _thread_dir(thread_id)
    meta = _THREAD_METADATA.get(thread_id, {"files": []})
    if not meta["files"]:
        # Last PDF removed: drop the index entirely.
        _THREAD_STORES.pop(thread_id, None)
        _THREAD_METADATA.pop(thread_id, None)
        shutil.rmtree(folder, ignore_errors=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    _THREAD_STORES[thread_id].save_local(str(folder))
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _load_thread(thread_id: Optional[str]) -> bool:
    """Make sure the thread's index is in memory, loading it from disk if saved."""
    if not thread_id:
        return False
    thread_id = str(thread_id)
    if thread_id in _THREAD_STORES:
        return True
    folder = _thread_dir(thread_id)
    meta_file = folder / "meta.json"
    if not meta_file.exists():
        return False
    # The index files were written by this app (ingest_pdf), so loading them is safe.
    store = FAISS.load_local(str(folder), embeddings, allow_dangerous_deserialization=True)
    _THREAD_STORES[thread_id] = store
    _THREAD_METADATA[thread_id] = _migrate_meta(
        json.loads(meta_file.read_text(encoding="utf-8")), store
    )
    return True


def _get_retriever(thread_id: Optional[str]):
    """The thread's retriever over all its PDFs, or None when it has none."""
    if not _load_thread(thread_id):
        return None
    k = K_MULTI if len(_THREAD_METADATA[str(thread_id)]["files"]) > 1 else K_SINGLE
    return _THREAD_STORES[str(thread_id)].as_retriever(search_kwargs={"k": k})


def thread_documents(thread_id: str) -> list[dict]:
    """The PDFs in this chat: [{filename, pages, chunks}], in upload order."""
    if not _load_thread(thread_id):
        return []
    return [
        {k: f[k] for k in ("filename", "pages", "chunks")}
        for f in _THREAD_METADATA[str(thread_id)]["files"]
    ]


def remove_pdf(thread_id: str, filename: str) -> bool:
    """Remove one PDF (and only its chunks) from the chat. Returns False if it wasn't there."""
    thread_id = str(thread_id)
    if not _load_thread(thread_id):
        return False
    meta = _THREAD_METADATA[thread_id]
    entry = next((f for f in meta["files"] if f["filename"] == filename), None)
    if entry is None:
        return False
    meta["files"].remove(entry)
    if meta["files"] and entry["ids"]:
        _THREAD_STORES[thread_id].delete(entry["ids"])
    _save_thread(thread_id)
    return True


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Add a PDF to the chat's index. A PDF with the same file name replaces the old one.
    Raises NoTextInPDF when the PDF has no extractable text.
    Returns a summary dict for the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")
    thread_id = str(thread_id)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name
    filename = filename or os.path.basename(temp_path)

    try:
        docs = PyPDFLoader(temp_path).load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600, chunk_overlap=150, separators=["\n\n", "\n", " ", ""]
        )
        chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    finally:
        # The FAISS store keeps copies of the text, so the temp file is safe to remove.
        try:
            os.remove(temp_path)
        except OSError:
            pass

    if not chunks:
        raise NoTextInPDF(
            f"No text could be read from {filename}. It may be a scanned or image-only PDF."
        )
    for c in chunks:
        c.metadata["file"] = filename
        c.metadata["source"] = filename  # not the temp path
    ids = [uuid.uuid4().hex for _ in chunks]

    replaced = filename in {f["filename"] for f in thread_documents(thread_id)}
    if replaced:
        remove_pdf(thread_id, filename)

    if _load_thread(thread_id):
        _THREAD_STORES[thread_id].add_documents(chunks, ids=ids)
    else:
        _THREAD_STORES[thread_id] = FAISS.from_documents(chunks, embeddings, ids=ids)
        _THREAD_METADATA[thread_id] = {"files": []}
    _THREAD_METADATA[thread_id]["files"].append(
        {"filename": filename, "pages": len(docs), "chunks": len(chunks), "ids": ids}
    )
    _save_thread(thread_id)

    return {
        "filename": filename,
        "pages": len(docs),
        "chunks": len(chunks),
        "replaced": replaced,
        "total_files": len(_THREAD_METADATA[thread_id]["files"]),
    }


# -------------------
# 3. Tools
# -------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage. Needs ALPHAVANTAGE_API_KEY in .env.
    """
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        return {"error": "ALPHAVANTAGE_API_KEY is not set in .env"}
    r = requests.get(
        "https://www.alphavantage.co/query",
        params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key},
        timeout=15,
    )
    return r.json()


self_rag_app = build_self_rag_graph(_get_retriever)


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """
    Answer a question with Self-RAG over the PDFs uploaded to this chat
    (all of them are searched together; mention a file name in the query to focus on one).
    It retrieves PDF chunks, keeps only the relevant ones, and if none are
    relevant it rewrites the question and searches the web instead. The answer
    is then checked for unsupported claims and for whether it answers the question.
    Returns the answer, where it came from (pdf, web, general_knowledge or none),
    and whether it passed the checks (supported, useful).
    """
    # thread_id is taken from the run config, so the model never has to pass it.
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    thread_id = str(thread_id) if thread_id is not None else None

    result = run_self_rag(self_rag_app, query, thread_id)
    files = [d["filename"] for d in thread_documents(thread_id)] if thread_id else []
    result["source_files"] = files
    for src in result.get("sources", []):
        # Chunks indexed before multi-PDF support have no file tag; with one PDF it's that one.
        if src.get("type") == "pdf" and not src.get("file") and len(files) == 1:
            src["file"] = files[0]
    return result


tools = [search_tool, get_stock_price, calculator, rag_tool]
llm_with_tools = llm.bind_tools(tools)

# -------------------
# 4. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 5. Nodes
# -------------------
def _documents_note(thread_id: Optional[str]) -> str:
    files = [d["filename"] for d in thread_documents(thread_id)] if thread_id else []
    if not files:
        return (
            " No PDF is uploaded for this chat yet; if the user asks about a document, "
            "ask them to upload one."
        )
    note = " PDFs uploaded to this chat: " + ", ".join(files) + "."
    if len(files) > 1:
        note += (
            " When the user asks about one of them, include its file name in the "
            "rag_tool query. When you use the answer, say which file it came from."
        )
    return note


def chat_node(state: ChatState, config=None):
    """LLM node that may answer or request a tool call."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. For questions about the uploaded PDFs, call "
            "the `rag_tool` with the user's question. It returns an answer and an "
            "`answered_from` field (pdf, web, general_knowledge or none): base your "
            "reply on its answer and tell the user when it came from the web rather "
            "than their PDF. If `supported` is false, say the answer could not be "
            "fully verified against the sources. You can also use the web search, stock price, and "
            "calculator tools when helpful."
            + _documents_note(thread_id)
        )
    )

    messages = [system_message, *state["messages"]]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}


# handle_tool_errors=True: if a tool fails (e.g. DuckDuckGo is flaky), the error
# goes back to the model as a message so it can retry or use another tool,
# instead of crashing the whole chat turn.
tool_node = ToolNode(tools, handle_tool_errors=True)

# -------------------
# 6. Checkpointer
# -------------------
DB_PATH = os.getenv("CHATBOT_DB", str(BASE_DIR / "chatbot.db"))
conn = sqlite3.connect(database=DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 7. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 8. Helpers
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


# -------------------
# 9. Chat titles
# -------------------
# Titles are a readable label for each thread; the thread_id stays the key.
_titles_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_titles_lock = threading.Lock()
with _titles_lock:
    _titles_conn.execute(
        "CREATE TABLE IF NOT EXISTS thread_titles ("
        " thread_id TEXT PRIMARY KEY,"
        " title TEXT NOT NULL,"
        " created_at TEXT NOT NULL)"
    )
    _titles_conn.commit()

_title_llm = get_llm(temperature=0)


def get_thread_title(thread_id: str) -> Optional[str]:
    with _titles_lock:
        row = _titles_conn.execute(
            "SELECT title FROM thread_titles WHERE thread_id = ?", (str(thread_id),)
        ).fetchone()
    return row[0] if row else None


def set_thread_title(thread_id: str, title: str) -> None:
    with _titles_lock:
        _titles_conn.execute(
            "INSERT INTO thread_titles (thread_id, title, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title",
            (str(thread_id), title, datetime.now(timezone.utc).isoformat()),
        )
        _titles_conn.commit()


def _fallback_title(text: str, limit: int = 40) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def generate_title(first_message: str) -> str:
    """Make a 3–6 word title from the chat's first message (falls back to the message itself)."""
    try:
        out = _title_llm.invoke(
            [
                SystemMessage(
                    content="Write a short title (3 to 6 words) for a chat that starts with "
                    "the user's message below. Use Title Case. Reply with the title only: "
                    "no quotes, no trailing punctuation."
                ),
                HumanMessage(content=first_message[:2000]),
            ]
        )
        title = out.text.strip().splitlines()[0].strip().strip("\"'*#").rstrip(".").strip()
        if title:
            return title[:60]
    except Exception:
        pass
    return _fallback_title(first_message)


def ensure_thread_title(thread_id: str) -> Optional[str]:
    """Return the thread's title, creating it from the first user message if needed."""
    title = get_thread_title(thread_id)
    if title:
        return title
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    first_human = next(
        (m for m in state.values.get("messages", []) if isinstance(m, HumanMessage)), None
    )
    if first_human is None or not first_human.text.strip():
        return None  # no messages yet: shown as "New chat"
    title = generate_title(first_human.text)
    set_thread_title(thread_id, title)
    return title


def thread_has_saved_pdf(thread_id: str) -> bool:
    """Cheap check (no index loading) for the sidebar's 📄 icon."""
    return (_thread_dir(thread_id) / "meta.json").exists() or str(thread_id) in _THREAD_STORES


def list_threads(only: Optional[set[str]] = None) -> list[dict]:
    """
    Saved chats, newest activity first: [{"thread_id", "title", "has_pdf"}].
    With `only`, just those thread ids (private mode: one visitor's own chats),
    so other people's chats are never listed or titled.
    Chats without a title get one here (once).
    """
    latest: Dict[str, str] = {}
    if only is None:
        checkpoints = checkpointer.list(None)
    else:
        checkpoints = (
            cp
            for tid in only
            for cp in checkpointer.list({"configurable": {"thread_id": str(tid)}}, limit=1)
        )
    for cp in checkpoints:
        tid = str(cp.config["configurable"]["thread_id"])
        ts = cp.checkpoint.get("ts", "")
        if ts > latest.get(tid, ""):
            latest[tid] = ts

    threads = []
    for tid, ts in sorted(latest.items(), key=lambda kv: kv[1], reverse=True):
        threads.append(
            {
                "thread_id": tid,
                "title": ensure_thread_title(tid) or "New chat",
                "has_pdf": thread_has_saved_pdf(tid),
            }
        )
    return threads


def thread_has_document(thread_id: str) -> bool:
    return bool(thread_documents(thread_id))
