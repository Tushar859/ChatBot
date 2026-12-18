"""Verity: a chat assistant that answers from your PDFs, checks its answers, and shows sources."""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from langraph_rag_backend import (
    NoTextInPDF,
    chatbot,
    ensure_thread_title,
    ingest_pdf,
    list_threads,
    remove_pdf,
    thread_documents,
)

APP_NAME = "Verity"
TAGLINE = "Answers from your PDFs, checked against their sources."
CURSOR = ":primary[▍]"
# Shown in the UI so people know why answers can be slow.
SPEED_NOTE = (
    "Running on a free API key. Self-RAG checks each answer with several model calls, "
    "so PDF answers can take up to a minute."
)

st.set_page_config(page_title=APP_NAME, page_icon=":material/verified:", layout="centered")

Message = dict[str, Any]


# =========================== Tool steps & sources ===========================
def _parse(content: Any) -> Any:
    if isinstance(content, (dict, list)):
        return content
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return content


def step_running_label(name: str, args: dict) -> str:
    if name == "rag_tool":
        return "Searching your PDFs (may take up to a minute)"
    if name == "duckduckgo_search":
        return f"Searching the web for “{args.get('query', '')}”"
    if name == "get_stock_price":
        return f"Looking up {args.get('symbol', 'the stock')} price"
    if name == "calculator":
        return "Calculating"
    return f"Running {name}"


def build_step(name: str, args: dict, content: Any) -> dict:
    """A finished tool call as {label, detail, sources, rag} for the timeline."""
    result = _parse(content)
    if isinstance(content, str) and content.startswith("Error"):
        return {"label": f"{step_running_label(name, args)} failed", "detail": content[:300], "sources": []}

    if name == "rag_tool" and isinstance(result, dict):
        origin = result.get("answered_from")
        label = {
            "pdf": "Found the answer in your PDF",
            "web": "Not in your PDF, so searched the web",
            "general_knowledge": "Answered from general knowledge",
        }.get(origin, "No relevant information found")
        checks = []
        if result.get("supported") is not None:
            checks.append("claims backed by sources" if result["supported"] else "some claims not verified")
        if result.get("useful") is not None:
            checks.append("answers the question" if result["useful"] else "may not fully answer")
        detail = f"Query: “{result.get('question', '')}”"
        if result.get("web_query"):
            detail += f"  \nWeb search: “{result['web_query']}”"
        if checks:
            detail += "  \nChecks: " + ", ".join(checks)
        sources = []
        for s in result.get("sources", []):
            s = dict(s)
            s["file"] = s.get("file") or result.get("source_file")  # older answers: one file
            # Answers saved before sources had snippets stored 0-based page numbers.
            if s.get("type") == "pdf" and "snippet" not in s and isinstance(s.get("page"), int):
                s["page"] += 1
            sources.append(s)
        return {"label": label, "detail": detail, "sources": sources, "rag": result}

    if name == "duckduckgo_search":
        return {"label": "Searched the web", "detail": f"Query: “{args.get('query', '')}”", "sources": []}
    if name == "get_stock_price" and isinstance(result, dict):
        quote = result.get("Global Quote") or {}
        price = quote.get("05. price")
        detail = f"{args.get('symbol')}: {price}" if price else str(result)[:200]
        return {"label": f"Looked up {args.get('symbol', '')} price", "detail": detail, "sources": []}
    if name == "calculator" and isinstance(result, dict):
        ops = {"add": "+", "sub": "−", "mul": "×", "div": "÷"}
        if "result" in result:
            detail = (
                f"{result['first_num']:g} {ops.get(result['operation'], '?')} "
                f"{result['second_num']:g} = {result['result']:g}"
            )
        else:
            detail = result.get("error", "")
        return {"label": "Calculated", "detail": detail, "sources": []}
    return {"label": f"Ran {name}", "detail": str(content)[:300], "sources": []}


def thought_label(steps: list[dict], seconds: int | None) -> str:
    if seconds:
        return f"Worked for {seconds} second{'s' if seconds != 1 else ''}"
    return f"Used {len(steps)} tool{'s' if len(steps) != 1 else ''}"


def render_steps(message: Message) -> None:
    steps = message.get("steps") or []
    if not steps:
        return
    with st.status(thought_label(steps, message.get("seconds")), type="compact", state="complete"):
        for step in steps:
            with st.status(step["label"], type="step", state="complete"):
                st.markdown(step["detail"])


def render_sources(message: Message) -> None:
    """Verification badges plus the PDF pages / web pages the answer came from."""
    rag = next((s["rag"] for s in message.get("steps", []) if s.get("rag")), None)
    sources = [src for s in message.get("steps", []) for src in s.get("sources", [])]
    if rag is None and not sources:
        return

    badges = []
    if rag:
        origin = rag.get("answered_from")
        if origin == "pdf":
            badges.append(":blue-badge[:material/description: From your PDF]")
        elif origin == "web":
            badges.append(":violet-badge[:material/language: From the web]")
        if rag.get("supported") is True and rag.get("useful") is not False:
            badges.append(":green-badge[:material/verified: Checked against sources]")
        elif rag.get("supported") is False:
            badges.append(":orange-badge[:material/warning: Not fully verified]")
    if badges:
        st.markdown(" ".join(badges))

    if sources:
        with st.expander(f"Sources ({len(sources)})", icon=":material/menu_book:"):
            for src in sources:
                if src["type"] == "pdf":
                    page = f"page {src['page']}" if src.get("page") else "unknown page"
                    st.markdown(f":material/description: **{src.get('file') or 'Your PDF'}** · {page}")
                else:
                    st.markdown(f":material/link: [{src.get('title') or src.get('url')}]({src.get('url')})")
                if src.get("snippet"):
                    st.caption(src["snippet"])


def render_assistant(message: Message) -> None:
    with st.chat_message("assistant", avatar=":material/verified:"):
        render_steps(message)
        st.markdown(message["content"])
        render_sources(message)


def render_user(message: Message) -> None:
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(message["content"])


# =========================== Conversation state ===========================
def history_from_checkpoint(messages: list[BaseMessage]) -> list[Message]:
    """Rebuild chat messages (with tool steps and sources) from the saved graph state."""
    history: list[Message] = []
    pending_calls: dict[str, dict] = {}
    steps: list[dict] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            history.append({"id": uuid.uuid4().hex[:8], "role": "user", "content": msg.text})
            steps = []
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                pending_calls[call["id"]] = call
        elif isinstance(msg, ToolMessage):
            call = pending_calls.pop(msg.tool_call_id, {"name": msg.name, "args": {}})
            steps.append(build_step(call["name"], call.get("args", {}), msg.content))
        elif isinstance(msg, AIMessage) and msg.text.strip():
            history.append(
                {"id": uuid.uuid4().hex[:8], "role": "assistant", "content": msg.text, "steps": steps}
            )
            steps = []
    return history


def load_history(thread_id: str) -> list[Message]:
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return history_from_checkpoint(state.values.get("messages", []))


def new_chat() -> None:
    if st.session_state["message_history"]:  # an empty chat just stays open
        st.session_state["thread_id"] = str(uuid.uuid4())
        st.session_state["message_history"] = []


def open_chat(thread_id: str) -> None:
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = load_history(thread_id)


def remove_document(thread_id: str, filename: str) -> None:
    if remove_pdf(thread_id, filename):
        st.toast(f"Removed {filename}", icon=":material/delete:")


def uploader_key(thread_id: str) -> str:
    # Bumping the generation clears the uploader after its files are indexed, so a
    # removed PDF isn't indexed again just because it's still sitting in the uploader.
    gen = st.session_state.setdefault("uploader_gen", {}).get(thread_id, 0)
    return f"uploader-{thread_id}-{gen}"


def reset_uploader(thread_id: str) -> None:
    gens = st.session_state.setdefault("uploader_gen", {})
    gens[thread_id] = gens.get(thread_id, 0) + 1


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# Private by default: a visitor only sees chats started in their own browser
# session, so on a public deployment nobody sees anyone else's chats or PDFs.
# Set SHOW_ALL_CHATS=true in .env on your own computer to list every saved chat.
SHOW_ALL_CHATS = os.getenv("SHOW_ALL_CHATS", "false").strip().lower() in ("1", "true", "yes")
my_threads: set[str] = st.session_state.setdefault("my_threads", set())
my_threads.add(st.session_state["thread_id"])

thread_key: str = st.session_state["thread_id"]
history: list[Message] = st.session_state["message_history"]
docs = thread_documents(thread_key)  # [{filename, pages, chunks}]

threads = list_threads(None if SHOW_ALL_CHATS else my_threads)
if thread_key not in {t["thread_id"] for t in threads}:
    # A chat with no messages yet isn't saved, so show it on top.
    threads.insert(0, {"thread_id": thread_key, "title": "New chat", "has_pdf": bool(docs)})
current_title = next(t["title"] for t in threads if t["thread_id"] == thread_key)


# ================================ Sidebar ================================
with st.sidebar:
    st.subheader(APP_NAME, anchor=False)
    st.caption(TAGLINE)
    st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=new_chat)

    with st.container(border=True):
        st.markdown("**Documents in this chat**")
        if docs:
            for d in docs:
                with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                    with st.container(gap=None):
                        st.markdown(f":material/description: {d['filename']}")
                        st.caption(f"{plural(d['pages'], 'page')} · {plural(d['chunks'], 'chunk')}")
                    st.button(
                        "",
                        icon=":material/delete:",
                        type="tertiary",
                        key=f"remove-{thread_key}-{d['filename']}",
                        help=f"Remove {d['filename']} from this chat",
                        on_click=remove_document,
                        args=(thread_key, d["filename"]),
                    )
        else:
            st.caption("No PDFs yet. Upload one or more to ask questions about them.")

        # Keyed by chat: files picked here never follow you into another chat.
        uploaded = st.file_uploader(
            "Upload PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key=uploader_key(thread_key),
            label_visibility="collapsed",
        )
        if uploaded:
            with st.status(f"Indexing {plural(len(uploaded), 'PDF')}…", expanded=True) as status_box:
                indexed, failed = [], []
                for f in uploaded:
                    st.write(f":material/hourglass_top: {f.name}")
                    try:
                        summary = ingest_pdf(f.getvalue(), thread_id=thread_key, filename=f.name)
                        indexed.append(summary)
                    except NoTextInPDF as e:
                        failed.append(str(e))
                    except Exception as e:  # corrupt or encrypted PDFs
                        failed.append(f"Could not read {f.name}: {e}")
                status_box.update(
                    label=f"Indexed {plural(len(indexed), 'PDF')}",
                    state="complete" if not failed else "error",
                    expanded=bool(failed),
                )
            for summary in indexed:
                verb = "Replaced" if summary["replaced"] else "Indexed"
                st.toast(
                    f"{verb} {summary['filename']} ({plural(summary['pages'], 'page')})",
                    icon=":material/check_circle:",
                )
            reset_uploader(thread_key)
            if failed:
                st.session_state["upload_errors"] = failed
            st.rerun()
        for err in st.session_state.pop("upload_errors", []):
            st.error(err, icon=":material/error:")

    st.caption("Recent chats")
    with st.container(gap=None):
        for t in threads:
            is_current = t["thread_id"] == thread_key
            st.button(
                f"**{t['title']}**" if is_current else t["title"],
                icon=":material/picture_as_pdf:" if t["has_pdf"] else ":material/chat_bubble:",
                type="tertiary",
                wrap=False,
                key=f"chat-{t['thread_id']}",
                help=f"Thread ID: {t['thread_id']}",
                on_click=open_chat,
                args=(t["thread_id"],),
            )
    st.caption(
        ":material/schedule: Free API key: PDF answers can take up to a minute.",
        help=SPEED_NOTE,
    )
    if not SHOW_ALL_CHATS:
        st.caption(
            ":material/lock: Your chats are private to this browser tab.",
            help="Other visitors can't see your chats or PDFs. "
            "Closing or reloading the tab starts fresh.",
        )
    st.caption(f"Thread ID `{thread_key[:8]}…`", help=thread_key)


# ================================ Main ================================
SUGGESTIONS_PDF = {
    ":blue[:material/summarize:] Summarize my PDF": "Give me a short summary of my PDF.",
    ":blue[:material/list:] Key points": "What are the key points in my PDF?",
}
SUGGESTIONS_MULTI_PDF = {
    ":blue[:material/summarize:] Summarize each PDF": "Give me a short summary of each of my PDFs.",
    ":blue[:material/compare_arrows:] Compare them": "Compare my PDFs: what do they have in common and how do they differ?",
}
SUGGESTIONS_GENERAL = {
    ":violet[:material/newspaper:] Latest AI news": "What are the latest news in AI this week?",
    ":green[:material/trending_up:] IBM stock price": "What is the current stock price of IBM?",
    ":orange[:material/calculate:] Quick math": "What is 1234 multiplied by 56?",
}

prompt = st.chat_input("Ask about your PDF, the web, stocks or math", submit_mode="disable")

if not history:
    st.title(APP_NAME, anchor=False, text_alignment="center")
    st.caption(TAGLINE, text_alignment="center")
    pdf_suggestions = SUGGESTIONS_MULTI_PDF if len(docs) > 1 else SUGGESTIONS_PDF if docs else {}
    suggestions = {**pdf_suggestions, **SUGGESTIONS_GENERAL}
    slot = st.empty()
    picked = slot.pills(
        "Try asking", list(suggestions), label_visibility="collapsed", key=f"suggest-{thread_key}"
    )
    if picked and not prompt:
        prompt = suggestions[picked]
    if prompt:
        slot.empty()
    elif not docs:
        st.caption(
            ":material/upload_file: Upload PDFs in the sidebar to ask questions about them.",
            text_alignment="center",
        )
    if not prompt:
        st.info(SPEED_NOTE, icon=":material/schedule:")
else:
    st.subheader(current_title, anchor=False)

for message in history:
    (render_user if message["role"] == "user" else render_assistant)(message)

if prompt:
    user_msg = {"id": uuid.uuid4().hex[:8], "role": "user", "content": prompt}
    history.append(user_msg)
    render_user(user_msg)

    config = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }
    with st.chat_message("assistant", avatar=":material/verified:"):
        thinking_slot = st.container()  # tool steps appear here, above the answer
        answer_slot = st.empty()
        started = time.monotonic()
        thinking = None
        running: dict[str, Any] = {}  # tool_call_id -> (status, name, args)
        steps: list[dict] = []
        answer = ""

        for mode, data in chatbot.stream(
            {"messages": [HumanMessage(content=prompt)]},
            config=config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                chunk, meta = data
                # Only the main agent's reply; Self-RAG's internal calls stay hidden.
                if (
                    isinstance(chunk, AIMessage)
                    and meta.get("langgraph_node") == "chat_node"
                    and chunk.text
                ):
                    answer += chunk.text
                    answer_slot.markdown(answer + CURSOR)
                continue

            for node, update in (data or {}).items():
                for msg in (update or {}).get("messages", []):
                    if node == "chat_node" and isinstance(msg, AIMessage) and msg.tool_calls:
                        if thinking is None:
                            thinking = thinking_slot.status(
                                ":shimmer[Thinking]", type="compact", expanded=True
                            )
                        for call in msg.tool_calls:
                            label = step_running_label(call["name"], call.get("args", {}))
                            box = thinking.status(f":shimmer[{label}]", type="step", expanded=False)
                            running[call["id"]] = (box, call["name"], call.get("args", {}))
                        answer = ""  # any text before a tool call was a preamble
                        answer_slot.empty()
                    elif node == "tools" and isinstance(msg, ToolMessage):
                        box, name, args = running.pop(msg.tool_call_id, (None, msg.name, {}))
                        step = build_step(name, args, msg.content)
                        steps.append(step)
                        if box is not None:
                            box.markdown(step["detail"])
                            box.update(label=step["label"], state="complete")

        seconds = max(1, round(time.monotonic() - started))
        if thinking is not None:
            thinking.update(label=thought_label(steps, seconds), state="complete", expanded=False)
        assistant_msg = {
            "id": uuid.uuid4().hex[:8],
            "role": "assistant",
            "content": answer or "_No answer was returned._",
            "steps": steps,
            "seconds": seconds,
        }
        answer_slot.markdown(assistant_msg["content"])
        render_sources(assistant_msg)
    history.append(assistant_msg)

    # First message of a new chat: name it, then redraw so the sidebar shows the title.
    if current_title == "New chat" and ensure_thread_title(thread_key):
        st.rerun()
