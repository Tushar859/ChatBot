"""Gemini chat model and embeddings, configured from .env.

.env keys:
    GOOGLE_API_KEY (or GEMINI_API_KEY)  - your Gemini API key
    GEMINI_MODEL                        - chat model, e.g. gemini-3.5-flash-lite
    GEMINI_EMBEDDING_MODEL              - embedding model, e.g. models/gemini-embedding-001
"""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")


def get_llm(temperature: float | None = None) -> ChatGoogleGenerativeAI:
    kwargs = {"model": GEMINI_MODEL}
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)
