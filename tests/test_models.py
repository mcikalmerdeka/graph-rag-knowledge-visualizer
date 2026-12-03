import pytest

from graphrag.errors import MissingAPIKeyError
from graphrag.models import EFFORT_LABELS, build_language_model


def test_build_language_model_maps_effort_and_omits_temperature(monkeypatch):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("graphrag.models.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr("graphrag.models.get_api_key", lambda name: "test-key")

    model = build_language_model("High")

    assert isinstance(model, FakeChatOpenAI)
    assert captured["model"] == "gpt-6-luna"
    assert captured["reasoning_effort"] == "high"
    assert captured["max_tokens"] == 8192
    assert "temperature" not in captured


def test_build_language_model_requires_key(monkeypatch):
    monkeypatch.setattr("graphrag.models.get_api_key", lambda name: None)

    with pytest.raises(MissingAPIKeyError):
        build_language_model("Low")


def test_build_language_model_rejects_unknown_effort(monkeypatch):
    monkeypatch.setattr("graphrag.models.get_api_key", lambda name: "test-key")

    with pytest.raises(ValueError):
        build_language_model("extreme")


def test_effort_labels_are_the_documented_order():
    assert EFFORT_LABELS == ("None", "Low", "Medium", "High")
