# TheSpecialBot

TheSpecialBot is a football-focused conversational assistant that combines a curated
football knowledge base (hybrid RAG), a structured SQLite database, and Tavily web search.
A LangChain/LangGraph agent dynamically chooses the appropriate source—or combination of sources—to answer each question.


<div>
  <img src="./screenshots/TheSpecialBot UI.png" alt="TheSpecialBot UI" width="48%" />
  <img src="./screenshots/TheSpecialBot QA.png" alt="TheSpecialBot answering a football question" width="48%" />
</div>


## Features

- Over 150,000 football documents covering competitions, clubs, national teams, players, coaches, seasons, trophies, and games.
- Hybrid retrieval combining specialized BM25 retrievers with a persisted Chroma vector store.
- Optional cross-encoder reranking. When disabled, a TopK compressor selects the final documents.
- Read-only SQLite tools for table discovery, schema inspection, and guarded SELECT
  queries, including SQLGlot validation, execution timeout, row/column/cell limits.
- OpenRouter-compatible `ChatOpenAI` model configuration, Tavily search, and optional LangSmith tracing.
- LangGraph `InMemorySaver` conversation checkpoints, isolated by Gradio session.
- Separate, reproducible source-data preparation.
- Notebooks for raw data exploration, processed data analysis, and document inspection.

## Architecture

<img width="1536" height="1024" alt="TheSpecialBot Architecture Infographic" src="https://github.com/user-attachments/assets/c3cd8a91-2e57-4edf-b9b6-e19b8149f94a" />

```text
app.py                            Gradio entry point
scripts/
  download_data.py                Download raw inputs only
  prepare_data.py                 Preprocess + documents + SQLite + Chroma
src/thespecialbot/
  config.py                       Environment configuration and defaults
  application.py                  Runtime application construction
  agent.py / llm.py               Agent and OpenRouter chat model
  memory.py / observability.py    Session checkpoints and optional tracing
  data/                           Downloading, loading, preprocessing
  documents/                      Document generators and JSONL serialization
  retrieval/                      BM25, BGE, Chroma, ensemble, compression
  database/                       Database building and read-only connections
  tools/                          RAG, SQL, Tavily tools
  ui/                             Gradio interface
data/
  datasets/                       Raw downloaded files (not tracked)
  working/                        Prepared artifacts (not tracked)
notebooks/                        Exploration and document examples
assets/                           Assets used in Gradio UI
screenshots/                      README screenshots
```

### Preparation and runtime are separate

**Preparation workflow:** download inputs, inspect them in notebooks, preprocess them,
generate JSONL documents, create SQLite tables/indexes, and build Chroma. These steps
are explicit commands and do not run when the app starts.

**Runtime workflow:** validate and load the prepared JSONL documents, reconstruct BM25
retrievers in memory, load the persisted Chroma collection, open SQLite in read-only
mode, and create the LLM/tools/agent once before launching Gradio. The runtime never
re-downloads raw Kaggle/ManagerHistory data and never regenerates documents or rebuilds
SQLite/Chroma.

## Local installation

Python 3.10 or newer is required by the project configuration.

The embedding and cross-encoder models are downloaded from Hugging Face the first time they are needed;
allow sufficient disk space and network access.

```bash
git clone https://github.com/Marwan-Mahmoud/TheSpecialBot.git
cd TheSpecialBot
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Create your environment file:
```bash
# macOS / Linux
cp .env.example .env

# Windows
copy .env.example .env
```

Edit `.env` and supply your own `LLM_API_KEY` and `TAVILY_API_KEY`.
The default LLM configuration uses OpenRouter.
LangSmith is optional and disabled by default.

You can also install the base runtime dependencies with `pip install -r requirements.txt`
and then install the local package with `pip install -e .`.

## Environment variables

| Variable | Default / purpose |
|---|---|
| `LLM_API_KEY` | Required. Your OpenRouter API key (or compatible provider key). |
| `LLM_MODEL_ID` | `qwen/qwen4-35b-a3b` |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` |
| `TAVILY_API_KEY` | Required for the Tavily search tool. |
| `LANGSMITH_TRACING` | `false`; set `true` to enable tracing. |
| `LANGSMITH_API_KEY` | Required only when tracing is enabled. |
| `LANGSMITH_PROJECT` | `thespecialbot` |
| `LANGSMITH_ENDPOINT` | `https://eu.api.smith.langchain.com` |
| `USE_RERANKER` | `true`; `false` selects the TopK compressor. |
| `TOP_K` | `10` documents after compression. |
| `SQL_MAX_EXECUTION_TIME` | `5` seconds. |
| `SQL_MAX_ROWS` | `100` rows. |
| `SQL_MAX_COLUMNS` | `15` columns. |
| `SQL_MAX_CELL_LENGTH` | `500` characters. |
| `TOOL_CALL_LIMIT` | `20` total tool calls per agent run. |
| `RECURSION_LIMIT` | `40` LangGraph recursion steps. |
| `SUMMARIZATION_TRIGGER_MESSAGES` | `20`; Number of messages that triggers conversation summarization. |
| `SUMMARIZATION_KEEP_MESSAGES` | `6`; Number of recent messages retained after summarization. |
| `PREPARED_ARTIFACTS_REPO_ID` | Optional Hugging Face **Dataset** repo containing prepared artifacts. |
| `HF_TOKEN` | Optional token for a private prepared-artifacts repo. |

The full template is in `.env.example`. When LangSmith tracing is enabled, traces can include prompts, user messages, retrieved documents, and SQL results.
Enable it only when this logging is appropriate for the data being processed.

## Data acquisition

### Kaggle

The download script invokes the official Kaggle CLI.

Download the source data:

```bash
python scripts/download_data.py
```

The script creates and fills:

```text
data/datasets/
├── player-scores/       # davidcariboo/player-scores
├── more-football-data/  # marwanmahmoud42/more-football-data
└── managerhistory/
    └── snapshot.json    # https://managerhistory.com/data/snapshot.json
```

Existing complete datasets are skipped. Use `python scripts/download_data.py --force`
to explicitly download them again. The loader checks for the exact CSV files used by
the notebook and reports missing files before preprocessing starts.

### Explore and prepare the data

After downloading the raw data, you can explore it using the notebooks:

- `notebooks/01_explore_raw_data.ipynb`
- `notebooks/02_explore_processed_data.ipynb`
- `notebooks/03_document_examples.ipynb` (after document generation)

Generate application artifacts:

```bash
python scripts/prepare_data.py
```

This single, explicit preparation command performs notebook-equivalent preprocessing,
generates all eight document categories, writes the JSONL files, recreates `football.db`
and its indexes, and builds the `football_events` Chroma collection. Running it again
replaces generated outputs; manual deletion is not necessary. It does not download raw
datasets: run the download command separately when inputs are missing.

Prepared output:

```text
data/working/
├── football.db
├── chroma_db/
└── documents/
    ├── competitions_docs.jsonl
    ├── clubs_docs.jsonl
    ├── national_teams_docs.jsonl
    ├── players_docs.jsonl
    ├── coaches_docs.jsonl
    ├── seasons_docs.jsonl
    ├── trophies_docs.jsonl
    └── games_docs.jsonl
```

## Run the application

After preparation and credential configuration:

```bash
python app.py
```

The application checks the prepared files before creating the agent. If any are missing,
it prints the missing paths and tells you how to prepare them. It does not silently
run downloads or data-generation code.

Conversation history is stored in an in-memory LangGraph checkpointer and isolated by a
unique Gradio session thread ID. It is short-term only: history is lost when the process
restarts. The Clear button starts a fresh conversation thread.

## Data sources, attribution, and coverage

Source data is obtained from:

- Kaggle: [`davidcariboo/player-scores`](https://www.kaggle.com/datasets/davidcariboo/player-scores)
- Kaggle: [`marwanmahmoud42/more-football-data`](https://www.kaggle.com/datasets/marwanmahmoud42/more-football-data)
- ManagerHistory public snapshot: <https://managerhistory.com/data/snapshot.json>

The raw football datasets and ManagerHistory snapshot retain their own terms, licenses,
and redistribution conditions. Those terms must be checked independently; this
repository does not claim that the data can be redistributed under a code license.

The underlying sources are curated subsets, not complete records of football history.
Some competitions, seasons, clubs, national teams, players, coaches, trophies, transfers,
and matches are missing. A player may appear in a lineup without having a corresponding
player profile. Names may differ across sources (for example, `Arsenal` vs `Arsenal FC`,
or `Ajax` vs `Ajax Amsterdam`). Consequently, a missing record does not prove an event
never happened, and statistics calculated from the database may not represent complete
all-time totals or rankings. The agent prompt explicitly instructs it to disclose these
coverage limitations when relevant.

## Known limitations

- BM25 indexes are reconstructed in memory from JSONL documents at each application
  startup; only Chroma is persisted.
- Conversation memory is in-process only and is not shared across restarts or replicas.
- The project does not normalize every club/player alias or fill every historical data gap.
- Retrieval quality and answer completeness depend on the coverage and consistency of the underlying datasets.

## License

The project source code, notebooks, documentation, and original UI assets are released
under **CC0 1.0 Universal (CC0 1.0) Public Domain Dedication**; see [LICENSE](LICENSE) for
the full legal text (<https://creativecommons.org/publicdomain/zero/1.0/>).

This dedication applies only to the repository's own work. The raw football datasets and
the ManagerHistory snapshot listed under
[Data sources, attribution, and coverage](#data-sources-attribution-and-coverage) remain
subject to their own terms, licenses, and redistribution conditions, and are not covered
by CC0.
