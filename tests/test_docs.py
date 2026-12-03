from pathlib import Path


def test_readme_documents_streamlit_secrets_toml():
    readme = Path("README.md").read_text(encoding="utf-8")

    assert 'OPENAI_API_KEY = "sk-..."' in readme
    assert "Streamlit Secrets" in readme
    assert 'NEO4J_URI = "neo4j+s://' in readme
    assert ".env uses" in readme or ".env" in readme
