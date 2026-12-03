
from graphrag.config import MAX_CHUNKS, get_secret


def test_get_secret_reads_environment_first(monkeypatch):
    monkeypatch.setenv("GRAPH_RAG_TEST_SECRET", "from-env")
    assert get_secret("GRAPH_RAG_TEST_SECRET") == "from-env"


def test_get_secret_returns_none_when_missing(monkeypatch):
    monkeypatch.delenv("GRAPH_RAG_MISSING_SECRET", raising=False)
    assert get_secret("GRAPH_RAG_MISSING_SECRET") is None


def test_limits_are_the_documented_values():
    assert MAX_CHUNKS == 40
