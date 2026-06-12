# JEEN.AI Document Indexer

A small, production-style Python tool that ingests a **PDF** or **DOCX** file, splits its text into
chunks, generates an embedding for each chunk with the **Google Gemini API**, and stores the chunks
and embeddings in **PostgreSQL** using the **pgvector** extension.

This script represents the indexing stage of a RAG pipeline: preparing documents for later semantic
search and LLM-based question answering.

Everything lives in a single script: [`index_documents.py`](index_documents.py).

## Pipeline

1. **Extract** clean text from a PDF (`pypdf`) or DOCX (`python-docx`).
2. **Chunk** the text using one of three strategies:
   - `fixed` — fixed-size character chunks with overlap (default)
   - `sentence` — sentence-based splitting, packed up to the chunk size
   - `paragraph` — paragraph-based splitting (on blank lines), packed up to the chunk size
3. **Embed** each chunk with Gemini (`gemini-embedding-001`, 768 dimensions).
4. **Store** each chunk + embedding in PostgreSQL.

### Database schema

The target table (default `document_chunks`) is created automatically:

| Column           | Type           | Notes                          |
| ---------------- | -------------- | ------------------------------ |
| `id`             | `SERIAL`       | Primary key                    |
| `chunk_text`     | `TEXT`         | The chunk content              |
| `embedding`      | `VECTOR(768)`  | Gemini embedding (pgvector)    |
| `filename`       | `TEXT`         | Source file name               |
| `split_strategy` | `TEXT`         | Strategy used for chunking     |
| `created_at`     | `TIMESTAMPTZ`  | Defaults to `now()`            |

## Prerequisites

- Python 3.10+
- Docker (for the bundled PostgreSQL + pgvector), or any reachable PostgreSQL with pgvector
- A Google Gemini API key — https://aistudio.google.com/app/apikey

## Installation

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd jeen-ai-document-indexer

# 2. Create a virtual environment and install dependencies
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Setup

```bash
# 3. Start PostgreSQL with pgvector
docker compose up -d

# 4. Configure credentials
cp .env.example .env      # Windows: copy .env.example .env
# then edit .env and set GEMINI_API_KEY (POSTGRES_URL already matches docker-compose)
```

> The Docker container still runs PostgreSQL internally on port 5432, but it is exposed on
> `localhost:5433` to avoid conflicts with existing local PostgreSQL installations.

The `.env` file is git-ignored — credentials are never committed.

| Variable         | Description                          |
| ---------------- | ------------------------------------ |
| `GEMINI_API_KEY` | Your Google Gemini API key           |
| `POSTGRES_URL`   | PostgreSQL connection URL            |

## Usage

```bash
# Default: fixed-size chunking
python index_documents.py --file document.pdf

# Paragraph-based chunking
python index_documents.py --file document.docx --strategy paragraph

# Sentence-based chunking
python index_documents.py --file document.pdf --strategy sentence

# Tune fixed-size chunking
python index_documents.py --file document.pdf --chunk-size 1500 --overlap 300

# Preview chunks only — no Gemini calls, no DB writes (free + safe)
python index_documents.py --file document.pdf --dry-run

# Write to a custom table and reset it first
python index_documents.py --file document.pdf --table my_chunks --recreate-table
```

### CLI options

| Option              | Default           | Description                                            |
| ------------------- | ----------------- | ------------------------------------------------------ |
| `--file`            | *(required)*      | Path to a PDF or DOCX file                             |
| `--strategy`        | `fixed`           | `fixed` \| `sentence` \| `paragraph`                   |
| `--chunk-size`      | `1000`            | Max chunk size in characters                           |
| `--overlap`         | `150`             | Overlap (characters) for fixed-size chunking           |
| `--table`           | `document_chunks` | Target table name                                      |
| `--dry-run`         | off               | Extract + chunk only; no embeddings, no DB writes      |
| `--recreate-table`  | off               | Drop and recreate the table before inserting           |

> `--overlap` is used only by the `fixed` chunking strategy.

## Verify the results

```bash
docker exec -it jeen-indexer-db psql -U postgres -c \
  "SELECT id, filename, split_strategy, left(chunk_text, 60) AS preview FROM document_chunks LIMIT 5;"
```

### Verify embedding dimension

```bash
docker exec -it jeen-indexer-db psql -U postgres -c \
  "SELECT id, filename, split_strategy, vector_dims(embedding) AS embedding_dim FROM document_chunks;"
```

The expected embedding dimension is **768** (`gemini-embedding-001` with
`output_dimensionality=768`).

## Notes

- **`--dry-run`** is the quickest way to validate extraction and chunking without an API key or
  database — it makes no Gemini calls and writes nothing.
- Re-running is idempotent for the schema (`CREATE TABLE IF NOT EXISTS`); use `--recreate-table` to
  start from a clean table.
- Empty, image-only, or password-protected files are reported with a clear error rather than
  silently producing no rows.

## Local verification

The project was verified locally with:

- `python index_documents.py --help`
- dry-run on a DOCX file using `fixed`, `sentence`, and `paragraph` strategies
- fixed-size chunking with a smaller chunk size to confirm multiple chunks are created
- Docker PostgreSQL with pgvector running on `localhost:5433`
- a real Gemini embedding request returning HTTP 200 OK
- PostgreSQL verification confirming `vector_dims(embedding) = 768`
