"""
Factory for creating chat models across different providers.
"""

from typing import Any

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from src.config import (
    LLM_PROVIDER,
    LLM_MODEL,
    GROQ_API_KEY,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    QWEN_API_KEY,
    QWEN_BASE_URL,
    OPENAI_COMPATIBLE_API_KEY,
    OPENAI_COMPATIBLE_BASE_URL,
)


def create_chat_model(temperature: float = 0.1) -> Any:
    """
    Create a chat model instance based on LLM_PROVIDER.

    Supported providers:
    - groq
    - deepseek (OpenAI-compatible API)
    - qwen (OpenAI-compatible API)
    - openai_compatible (custom endpoint)
    """
    provider = (LLM_PROVIDER or "groq").lower().strip()

    if provider == "groq":
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq")
        return ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=temperature)

    if provider == "deepseek":
        if not DEEPSEEK_API_KEY:
            raise ValueError("DEEPSEEK_API_KEY is required when LLM_PROVIDER=deepseek")
        return ChatOpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            model=LLM_MODEL,
            temperature=temperature,
        )

    if provider == "qwen":
        if not QWEN_API_KEY:
            raise ValueError("QWEN_API_KEY is required when LLM_PROVIDER=qwen")
        return ChatOpenAI(
            api_key=QWEN_API_KEY,
            base_url=QWEN_BASE_URL,
            model=LLM_MODEL,
            temperature=temperature,
        )

    if provider == "openai_compatible":
        if not OPENAI_COMPATIBLE_API_KEY:
            raise ValueError("OPENAI_COMPATIBLE_API_KEY is required when LLM_PROVIDER=openai_compatible")
        if not OPENAI_COMPATIBLE_BASE_URL:
            raise ValueError("OPENAI_COMPATIBLE_BASE_URL is required when LLM_PROVIDER=openai_compatible")
        return ChatOpenAI(
            api_key=OPENAI_COMPATIBLE_API_KEY,
            base_url=OPENAI_COMPATIBLE_BASE_URL,
            model=LLM_MODEL,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")
