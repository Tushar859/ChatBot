"""
Self-RAG pipeline (ported from self_rag_web.ipynb).

Flow:
    START -> decide_retrieval
        -> generate_direct -> END                       (no retrieval needed)
        -> retrieve (thread's PDF) -> is_relevant
            -> generate_from_context -> check_support   (relevant chunks found)
            -> rewrite_query -> web_search -> is_relevant   (web fallback)
            -> no_relevant_docs -> END                  (web fallback already tried)

    check_support  (is every claim in the answer backed by the context?)
        -> revise_answer -> check_support               (not supported, retry once)
        -> check_useful
    check_useful   (does the answer actually answer the question?)
        -> END                                          (useful)
        -> rewrite_query -> web_search -> ...           (not useful, web not tried yet)
        -> END                                          (not useful, nothing left to try)

Differences from the notebook:
- The retriever is looked up per chat thread instead of being a global.
- The web fallback runs at most MAX_WEB_ATTEMPTS times, so the
  web_search -> is_relevant loop cannot spin forever.
- The answer is checked after generation (the Self-RAG "is supported" and
  "is useful" reflection steps), which the notebook did not do.
"""

from __future__ import annotations

from typing import Callable, List, Literal, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from models import get_llm
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

MAX_WEB_ATTEMPTS = 1
MAX_REVISIONS = 1
NO_ANSWER = "No relevant document found."

# "nostream" keeps these inner LLM calls out of the chat UI's token stream.
llm = get_llm(temperature=0).with_config(tags=["nostream"])


# -------------------
# Web search (Tavily)
# -------------------
def _make_tavily():
    try:
        from langchain_tavily import TavilySearch

        return TavilySearch(max_results=5)
    except ImportError:
        from langchain_community.tools.tavily_search import TavilySearchResults

        return TavilySearchResults(max_results=5)


_tavily = None


def _tavily_search(query: str) -> list[dict]:
    global _tavily
    if _tavily is None:
        _tavily = _make_tavily()
    out = _tavily.invoke({"query": query})
    # langchain_tavily returns {"results": [...]}; the community tool returns a list.
    if isinstance(out, dict):
        return out.get("results", []) or []
    return out or []


# -------------------
# State
# -------------------
class SelfRAGState(TypedDict, total=False):
    question: str
    thread_id: Optional[str]
    need_retrieval: bool

    docs: List[Document]
    relevant_docs: List[Document]

    context: str
    answer: str

    web_query: str
    web_attempts: int

    supported: bool
    useful: bool
    revisions: int


# -------------------
# Prompts / structured outputs
# -------------------
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False.",
    )


decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON that matches this schema:\n"
            "{{'should_retrieve': boolean}}\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts, citations, "
            "or info likely not in the model.\n"
            "- should_retrieve=True for any question about the user's uploaded document.\n"
            "- should_retrieve=False for general explanations, definitions, or reasoning "
            "that doesn't need sources.\n"
            "- If unsure, choose True.",
        ),
        ("human", "Question: {question}"),
    ]
)

direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only your general knowledge.\n"
            "Do NOT assume access to external documents.\n"
            "If you are unsure or the answer requires specific sources, say:\n"
            "'I don't know based on my general knowledge.'",
        ),
        ("human", "{question}"),
    ]
)


class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ..., description="True if the document helps answer the question, else False."
    )


is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance.\n"
            "Return JSON that matches this schema:\n"
            "{{'is_relevant': boolean}}\n\n"
            "A document is relevant if it contains information useful for answering the question.",
        ),
        ("human", "Question:\n{question}\n\nDocument:\n{document}"),
    ]
)

rag_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a RAG assistant.\n"
            "Answer the user's question using ONLY the provided context.\n"
            "If the context does not contain enough information, say:\n"
            f"'{NO_ANSWER}'\n"
            "Do not use outside knowledge.\n",
        ),
        ("human", "Question:\n{question}\n\nContext:\n{context}\n"),
    ]
)


class WebQuery(BaseModel):
    query: str


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short (6–14 words).\n"
            "- If the question implies recency, add (last 30 days).\n"
            "- Do NOT answer the question.\n"
            "- Return JSON with a single key: query",
        ),
        ("human", "Question: {question}"),
    ]
)

class SupportDecision(BaseModel):
    is_supported: bool = Field(
        ...,
        description="True if every factual claim in the answer is backed by the context, else False.",
    )


support_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check an answer for hallucinations.\n"
            "Return JSON that matches this schema:\n"
            "{{'is_supported': boolean}}\n\n"
            "is_supported=True only if every factual claim in the answer is stated in, "
            "or directly follows from, the context. An answer saying the context does "
            "not contain the information counts as supported.",
        ),
        ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
    ]
)

revise_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Your previous answer included claims that are not in the context.\n"
            "Rewrite it using ONLY facts stated in the context. Drop anything else.\n"
            "If the context does not contain enough information, say:\n"
            f"'{NO_ANSWER}'",
        ),
        (
            "human",
            "Question:\n{question}\n\nContext:\n{context}\n\nPrevious answer:\n{answer}",
        ),
    ]
)


class UsefulDecision(BaseModel):
    is_useful: bool = Field(
        ..., description="True if the answer actually answers the question, else False."
    )


useful_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You judge whether an answer resolves the user's question.\n"
            "Return JSON that matches this schema:\n"
            "{{'is_useful': boolean}}\n\n"
            "is_useful=False if the answer says the information was not found, "
            "is off-topic, or leaves the main part of the question unanswered.",
        ),
        ("human", "Question:\n{question}\n\nAnswer:\n{answer}"),
    ]
)

should_retrieve_llm = llm.with_structured_output(RetrieveDecision)
support_llm = llm.with_structured_output(SupportDecision)
useful_llm = llm.with_structured_output(UsefulDecision)
relevance_llm = llm.with_structured_output(RelevanceDecision)
rewrite_chain = rewrite_prompt | llm.with_structured_output(WebQuery)


# -------------------
# Graph builder
# -------------------
def build_self_rag_graph(get_retriever: Callable[[Optional[str]], object]):
    """
    Build the Self-RAG graph. `get_retriever(thread_id)` returns the thread's
    retriever, or None when no PDF has been uploaded for that thread.
    """

    def decide_retrieval(state: SelfRAGState):
        decision: RetrieveDecision = should_retrieve_llm.invoke(
            decide_retrieval_prompt.format_messages(question=state["question"])
        )
        return {"need_retrieval": decision.should_retrieve}

    def generate_direct(state: SelfRAGState):
        out = llm.invoke(direct_generation_prompt.format_messages(question=state["question"]))
        return {"answer": out.text}

    def retrieve(state: SelfRAGState):
        retriever = get_retriever(state.get("thread_id"))
        if retriever is None:
            # No PDF for this chat: is_relevant finds nothing and we go to the web.
            return {"docs": []}
        return {"docs": retriever.invoke(state["question"])}

    def is_relevant(state: SelfRAGState):
        relevant_docs: List[Document] = []
        for doc in state.get("docs", []):
            decision: RelevanceDecision = relevance_llm.invoke(
                is_relevant_prompt.format_messages(
                    question=state["question"], document=doc.page_content
                )
            )
            if decision.is_relevant:
                relevant_docs.append(doc)
        return {"relevant_docs": relevant_docs}

    def generate_from_context(state: SelfRAGState):
        context = "\n\n---\n\n".join(
            d.page_content for d in state.get("relevant_docs", [])
        ).strip()
        if not context:
            return {"answer": NO_ANSWER, "context": ""}
        out = llm.invoke(
            rag_generation_prompt.format_messages(question=state["question"], context=context)
        )
        # Fresh answer (e.g. after the web fallback): allow a new revision round.
        return {"answer": out.text, "context": context, "revisions": 0}

    def rewrite_query(state: SelfRAGState):
        out = rewrite_chain.invoke({"question": state["question"]})
        return {"web_query": out.query}

    def web_search(state: SelfRAGState):
        q = state.get("web_query") or state["question"]
        docs = []
        for r in _tavily_search(q):
            title = r.get("title", "")
            url = r.get("url", "")
            content = r.get("content", "") or r.get("snippet", "")
            docs.append(
                Document(
                    page_content=f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}",
                    metadata={"source": "web", "url": url, "title": title},
                )
            )
        return {"docs": docs, "web_attempts": state.get("web_attempts", 0) + 1}

    def check_support(state: SelfRAGState):
        decision: SupportDecision = support_llm.invoke(
            support_prompt.format_messages(context=state.get("context", ""), answer=state["answer"])
        )
        return {"supported": decision.is_supported}

    def revise_answer(state: SelfRAGState):
        out = llm.invoke(
            revise_prompt.format_messages(
                question=state["question"],
                context=state.get("context", ""),
                answer=state["answer"],
            )
        )
        return {"answer": out.text, "revisions": state.get("revisions", 0) + 1}

    def check_useful(state: SelfRAGState):
        decision: UsefulDecision = useful_llm.invoke(
            useful_prompt.format_messages(question=state["question"], answer=state["answer"])
        )
        return {"useful": decision.is_useful}

    def no_relevant_docs(state: SelfRAGState):
        return {"answer": NO_ANSWER, "context": ""}

    def route_after_decide(state: SelfRAGState) -> Literal["generate_direct", "retrieve"]:
        return "retrieve" if state["need_retrieval"] else "generate_direct"

    def route_after_relevance(
        state: SelfRAGState,
    ) -> Literal["generate_from_context", "rewrite_query", "no_relevant_docs"]:
        if state.get("relevant_docs"):
            return "generate_from_context"
        if state.get("web_attempts", 0) < MAX_WEB_ATTEMPTS:
            return "rewrite_query"
        return "no_relevant_docs"

    def route_after_support(state: SelfRAGState) -> Literal["check_useful", "revise_answer"]:
        if state.get("supported") or state.get("revisions", 0) >= MAX_REVISIONS:
            return "check_useful"
        return "revise_answer"

    def route_after_useful(state: SelfRAGState) -> Literal["rewrite_query", "__end__"]:
        if not state.get("useful") and state.get("web_attempts", 0) < MAX_WEB_ATTEMPTS:
            return "rewrite_query"
        return END

    g = StateGraph(SelfRAGState)
    g.add_node("decide_retrieval", decide_retrieval)
    g.add_node("generate_direct", generate_direct)
    g.add_node("retrieve", retrieve)
    g.add_node("is_relevant", is_relevant)
    g.add_node("generate_from_context", generate_from_context)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("web_search", web_search)
    g.add_node("no_relevant_docs", no_relevant_docs)
    g.add_node("check_support", check_support)
    g.add_node("revise_answer", revise_answer)
    g.add_node("check_useful", check_useful)

    g.add_edge(START, "decide_retrieval")
    g.add_conditional_edges("decide_retrieval", route_after_decide)
    g.add_edge("generate_direct", END)
    g.add_edge("retrieve", "is_relevant")
    g.add_conditional_edges("is_relevant", route_after_relevance)
    g.add_edge("rewrite_query", "web_search")
    g.add_edge("web_search", "is_relevant")  # circle back, bounded by MAX_WEB_ATTEMPTS
    g.add_edge("generate_from_context", "check_support")
    g.add_conditional_edges("check_support", route_after_support)
    g.add_edge("revise_answer", "check_support")
    g.add_conditional_edges("check_useful", route_after_useful)
    g.add_edge("no_relevant_docs", END)

    # checkpointer=False: this graph runs inside a tool call and must not
    # inherit (and write to) the chatbot's SQLite checkpointer.
    return g.compile(checkpointer=False)


def _snippet(text: str, limit: int = 240) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _sources(docs: List[Document]) -> list[dict]:
    """Deduplicated sources for the UI: PDF file + page (1-based), or web pages."""
    sources, seen = [], set()
    for d in docs:
        if d.metadata.get("source") == "web":
            url = d.metadata.get("url")
            if url in seen:
                continue
            seen.add(url)
            content = d.page_content.split("CONTENT:\n", 1)[-1]
            sources.append(
                {
                    "type": "web",
                    "title": d.metadata.get("title") or url,
                    "url": url,
                    "snippet": _snippet(content),
                }
            )
        else:
            page = d.metadata.get("page")
            page = page + 1 if isinstance(page, int) else None  # PyPDF counts from 0
            file = d.metadata.get("file")
            key = ("pdf", file, page, d.page_content[:50])
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {"type": "pdf", "file": file, "page": page, "snippet": _snippet(d.page_content)}
            )
    sources.sort(key=lambda s: (s["type"], s.get("file") or "", s.get("page") or 0))
    return sources


def run_self_rag(app, question: str, thread_id: Optional[str]) -> dict:
    """Run the Self-RAG graph and return a tool-friendly summary."""
    result = app.invoke(
        {
            "question": question,
            "thread_id": thread_id,
            "docs": [],
            "relevant_docs": [],
            "context": "",
            "answer": "",
            "web_attempts": 0,
            "revisions": 0,
        }
    )

    relevant = result.get("relevant_docs", []) or []
    if not result.get("need_retrieval", True):
        source_type = "general_knowledge"
    elif not relevant or result.get("answer", "").strip() == NO_ANSWER:
        source_type = "none"
    elif any(d.metadata.get("source") == "web" for d in relevant):
        source_type = "web"
    else:
        source_type = "pdf"

    # Only list sources when the answer actually used them.
    sources = [] if source_type in ("none", "general_knowledge") else _sources(relevant)

    return {
        "question": question,
        "answer": result.get("answer", ""),
        "answered_from": source_type,
        "web_query": result.get("web_query"),
        # Self-RAG reflection results (None when the answer was not checked).
        "supported": result.get("supported"),
        "useful": result.get("useful"),
        "revised": result.get("revisions", 0) > 0,
        "sources": sources,
    }
