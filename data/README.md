# Data directories

The repository intentionally tracks neither source datasets nor prepared football data.

```text
data/
├── datasets/       # Original downloaded inputs
│   ├── player-scores/
│   ├── more-football-data/
│   └── managerhistory/
└── working/        # Generated application artifacts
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

## Source data

Run `python scripts/download_data.py` to download files that are not already present.
The Kaggle CLI downloads `davidcariboo/player-scores` and
`marwanmahmoud42/more-football-data`; the public ManagerHistory snapshot is saved as
`datasets/managerhistory/snapshot.json`.
See the main README for setup details. Add `--force` to re-download source data.

## Prepared artifacts

Run `python scripts/prepare_data.py` after all source files are present. It loads and
combines the source data, applies notebook-equivalent transformations, writes the eight
JSONL document files, creates `football.db` and its indexes, and builds the persisted
Chroma collection. Re-running this explicit command replaces the generated database,
JSONL files, and Chroma index; it does not require manually deleting old outputs.

The Gradio runtime only reads these prepared artifacts. It does not download raw source
data or run data preparation. If artifacts are missing, startup fails with instructions.
For hosted deployments, a Hugging Face Dataset repository can be configured as an
optional source for the *prepared* artifacts using `PREPARED_ARTIFACTS_REPO_ID`.

Do not commit any contents of `datasets/` or `working/`. The root `.gitignore` excludes
them by default.
