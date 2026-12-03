# Graph RAG Knowledge Visualizer

Turn text into an explorable knowledge graph, then ask questions grounded in that graph. The app extracts entities and relationships with **GPT-6 Luna**, renders them with PyVis, and answers questions using entity matching plus graph traversal.

Try the deployed app: [Streamlit Cloud](https://graph-rag-knowledge-visualizer-etbwdazqdfaeuzvb98afzv.streamlit.app/)

![Knowledge graph visualization](assets/image_header.png)

## Features

- **Multi-format input** — paste text, or upload `.txt`, `.md`, `.pdf`, and `.docx` files.
- **Whole-document graphs** — long sources are chunked, extracted chunk by chunk, then merged and deduplicated into one graph.
- **Interactive visualization** — physics-based PyVis graph rendered in memory, with entity-type colors and degree-based node sizes.
- **Grounded Q&A** — answers use only the retrieved graph context, with the entities and relationships shown as sources.
- **Conversational follow-ups** — follow-up questions are rewritten into standalone retrieval queries before searching.
- **Cloud-first** — runs on Streamlit Community Cloud with only an OpenAI key. Neo4j is optional.
- **Portable persistence** — download/upload versioned graph JSON; optionally save to Neo4j Aura.
- **Single model, explicit effort** — GPT-6 Luna with None/Low/Medium/High reasoning effort.

## Model and effort

| Model      | Provider | Model ID     | Notes                                           |
| ---------- | -------- | ------------ | ----------------------------------------------- |
| GPT-6 Luna | OpenAI   | `gpt-6-luna` | Text extraction and answers; `reasoning_effort` |

The sidebar exposes **None**, **Low**, **Medium**, and **High** effort. The default is **Low**. Higher effort is slower and more expensive. No sampling parameters such as `temperature` are sent to the model.

Graph extraction and answer generation use the selected effort. Follow-up condensation always uses effort **None**.

## Project structure

```text
streamlit_app.py              # composition root and routing
.streamlit/config.toml        # Blueprint light/dark theme
graphrag/
  config.py                   # paths, constants, env + Streamlit secrets
  errors.py                   # domain exception hierarchy
  logging_config.py           # console + logs/app.log
  models.py                   # GPT-6 Luna registry and effort-aware builder
  prompts.py                  # grounded-answer and condensation prompts
  inputs.py                   # text/PDF/DOCX loaders, examples, chunking
  graph.py                    # domain models, merge rules, stats, JSON I/O
  extraction.py               # chunk -> LLMGraphTransformer -> merged graph
  retrieval.py                # entity matching, k-hop context, answers
  visualization.py            # in-memory theme-aware PyVis HTML
  neo4j_store.py              # optional lazy Neo4j Aura adapter
  ui.py                       # shared UI helpers
  views/
    onboarding.py             # first-run input and generation
    graph_view.py             # stats, graph, tables, downloads, Neo4j
    chat.py                   # chat history, suggestions, answers
    about.py                  # model card, privacy, limitations
tests/                        # unit tests + Streamlit AppTest smoke tests
data/                         # example text sources
docker/docker-compose.yml     # optional local Neo4j only
```

## Quick start

### 1. Install dependencies

```bash
uv sync
```

This project uses Python 3.14 and [uv](https://docs.astral.sh/uv/).

### 2. Configure credentials

Create `.env` in the project root:

```env
OPENAI_API_KEY=sk-...
```

Neo4j is optional. For Neo4j Aura:

```env
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j
```

### 3. Run the app

```bash
uv run streamlit run streamlit_app.py
```

Open `http://localhost:8501`, paste or upload a source, and press **Generate knowledge graph**.

## Streamlit Community Cloud

- Set the entry point to `streamlit_app.py`.
- Open the app's **Settings → Secrets** and paste TOML syntax, not `.env` syntax:

```toml
OPENAI_API_KEY = "sk-..."

# Optional: Neo4j Aura
NEO4J_URI = "neo4j+s://your-instance.databases.neo4j.io"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "your_password"
NEO4J_DATABASE = "neo4j"
```

- `.env` uses `KEY=value`; Streamlit Secrets use `KEY = "value"` (TOML). The setup panel shows both forms.
- Do not rely on local disk: session state and any local files disappear when the app restarts. Use **Download graph JSON** or Neo4j Aura for persistence.

`requirements.txt` is generated from the runtime dependencies for Cloud builds. `.streamlit/secrets.toml` is gitignored.

## Persistence

### Graph JSON

The graph view can download a versioned JSON file containing nodes, relationships, and source metadata. Use **Load graph JSON** in the graph view or **Load a saved graph** on onboarding to restore it. Invalid files are rejected with a clear error and do not replace the current graph.

### Neo4j Aura (optional)

Saving is always explicit: press **Save to Neo4j** in the graph view. The app never connects at boot, so a missing or unreachable database does not block generation or chat. The source text is attached when available; imported graphs save without source provenance.

### Local Neo4j (optional)

```bash
docker compose -f docker/docker-compose.yml up -d
```

Then set `NEO4J_URI=bolt://localhost:7687` and the matching credentials in `.env`. This is for local development only; Cloud deployments should use Aura.

## Usage

1. Choose **Paste text**, **Upload files**, or **Example**.
2. Adjust chunk size and overlap in the sidebar if needed.
3. Generate the graph and inspect the **Knowledge graph** view.
4. Switch to **Ask the graph** and ask a question, or pick a suggested question.
5. Open **Sources** under an answer to inspect the entities and relationships used.
6. Download JSON/HTML, load a saved graph, or save to Neo4j.

Inputs are limited to 250,000 characters and 40 extraction chunks. Very large inputs should be split into separate graphs.

## Retrieval design

Retrieval is deliberately explainable and embedding-free:

1. Match question tokens against entity names, types, and properties, with fuzzy fallback for near-spellings.
2. Expand the top entities through their neighborhood (up to two hops).
3. Include relationship triples and shortest connection paths.
4. Answer only from that graph context and report a context-coverage badge.

This works best when the question names an entity or relationship type. It is not vector search.

## Tests and checks

```bash
uv run pytest
uv run ruff check .
```

The smoke tests boot the Streamlit app with a dummy key, seed a graph through session state, and make no network calls.

## Privacy

- Source text and questions are sent to OpenAI.
- Neo4j receives data only when you press **Save to Neo4j**.
- There is no embedding model or vector database.
- Graph JSON downloads are under your control.
- API keys are read from `.env` or Streamlit secrets and are never logged.

## Limitations

- Extraction is probabilistic; the graph may miss, duplicate, or mislabel facts.
- No schema enforcement; relationship labels come from the model.
- Retrieval is keyword/traversal based, not semantic.
- Responses are not token-streamed; progress uses `st.status`.
- Cloud sessions are ephemeral; download JSON or use Neo4j Aura.
- The PyVis visualization loads vis-network from a CDN.
- The `notebooks/` folder is exploratory and not part of the deployed app.

## Author

Developed by **Muhammad Cikal Merdeka** — Data Analyst / Data Scientist

[Email](mailto:mcikalmerdeka@gmail.com) · [GitHub](https://github.com/mcikalmerdeka) · [LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)
