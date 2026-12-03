"""GPT-6 Luna model registry and effort-aware LangChain construction."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_openai import ChatOpenAI

from .config import LLM_MAX_TOKENS, get_api_key
from .errors import MissingAPIKeyError

EFFORT_LABELS = ("None", "Low", "Medium", "High")


@dataclass(frozen=True)
class ModelSpec:
    """Everything the app needs to know about the one supported model."""

    label: str
    model_id: str
    api_key_env: str
    effort_levels: tuple[str, ...] = ("none", "low", "medium", "high")
    default_effort: str = "low"


GPT6_LUNA = ModelSpec(
    label="GPT-6 Luna",
    model_id="gpt-6-luna",
    api_key_env="OPENAI_API_KEY",
)

MODELS: dict[str, ModelSpec] = {GPT6_LUNA.label: GPT6_LUNA}


def build_language_model(effort_label: str = "Low") -> ChatOpenAI:
    """Build GPT-6 Luna with the selected reasoning effort.

    No sampling parameters such as ``temperature`` are sent to the model.
    """
    spec = GPT6_LUNA
    effort = effort_label.strip().lower()
    if effort not in spec.effort_levels:
        raise ValueError(
            f"Unsupported effort '{effort_label}'. "
            f"Choose one of: {', '.join(EFFORT_LABELS)}."
        )

    api_key = get_api_key(spec.api_key_env)
    if not api_key:
        raise MissingAPIKeyError(
            f"{spec.api_key_env} is not configured. Add it to your .env file "
            "or Streamlit secrets."
        )

    return ChatOpenAI(
        model=spec.model_id,
        api_key=api_key,
        max_tokens=LLM_MAX_TOKENS,
        reasoning_effort=effort,
    )
