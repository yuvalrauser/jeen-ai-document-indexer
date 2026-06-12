"""Index a PDF or DOCX document into PostgreSQL with Gemini embeddings.

Pipeline:
    1. Extract clean text from a PDF or DOCX file.
    2. Split the text into chunks using one of three strategies
       (fixed-size with overlap / sentence-based / paragraph-based).
    3. Generate a Google Gemini embedding for each chunk.
    4. Store each chunk and its embedding in PostgreSQL (via pgvector).

Credentials are read from a .env file (see .env.example) and never hard-coded.

Example:
    python index_documents.py --file document.pdf --strategy fixed
    python index_documents.py --file notes.docx --strategy paragraph --dry-run
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768           # output_dimensionality requested from Gemini
EMBED_BATCH_SIZE = 20         # chunks per embedding API call

DEFAULT_CHUNK_SIZE = 1000     # characters
DEFAULT_OVERLAP = 150         # characters
DEFAULT_TABLE = "document_chunks"
DEFAULT_STRATEGY = "fixed"

SUPPORTED_SUFFIXES = {".pdf", ".docx"}

log = logging.getLogger("index_documents")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

class Config:
    """Runtime configuration loaded from environment variables."""

    def __init__(self, gemini_api_key: str | None, postgres_url: str | None):
        self.gemini_api_key = gemini_api_key
        self.postgres_url = postgres_url


def load_config() -> Config:
    """Load credentials from the environment (.env file)."""
    load_dotenv()
    return Config(
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        postgres_url=os.getenv("POSTGRES_URL"),
    )


def require(value: str | None, name: str) -> str:
    """Return ``value`` or exit with a clear message if it is missing."""
    if not value:
        raise ValueError(
            f"Missing required environment variable '{name}'. "
            f"Copy .env.example to .env and fill it in."
        )
    return value


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #

def extract_text(path: Path) -> str:
    """Extract raw text from a PDF or DOCX file, dispatched by extension."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix == ".docx":
        return _extract_docx(path)

    raise ValueError(
        f"Unsupported file type '{suffix}'. "
        f"Supported types: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
    )


def _extract_pdf(path: Path) -> str:
    """Extract text from every page of a PDF using pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))

    # Transparently handle PDFs encrypted with an empty password.
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001 - surface a clear message
            raise ValueError(
                f"PDF is password-protected and cannot be opened: {path}"
            ) from exc

    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _extract_docx(path: Path) -> str:
    """Extract text from a DOCX file using python-docx."""
    import docx

    document = docx.Document(str(path))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def clean_text(text: str) -> str:
    """Normalise whitespace while preserving paragraph breaks.

    Paragraph boundaries (blank lines) are kept so that paragraph-based
    chunking still works; everything else is tidied up.
    """
    # Normalise line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Strip trailing spaces on each line.
    text = "\n".join(line.strip() for line in text.split("\n"))
    # Collapse 3+ consecutive newlines into a single paragraph break.
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse runs of spaces/tabs.
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

def chunk_text(
    text: str,
    strategy: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Split ``text`` into chunks using the selected strategy."""
    # Validate sizing up front so the rules apply to every strategy.
    if chunk_size <= 0:
        raise ValueError("--chunk-size must be a positive integer.")
    if overlap < 0:
        raise ValueError("--overlap must be non-negative.")
    if strategy == "fixed" and overlap >= chunk_size:
        raise ValueError("--overlap must be smaller than --chunk-size.")

    if strategy == "fixed":
        chunks = _chunk_fixed(text, chunk_size, overlap)
    elif strategy == "sentence":
        chunks = _chunk_sentences(text, chunk_size)
    elif strategy == "paragraph":
        chunks = _chunk_paragraphs(text, chunk_size)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Drop empty / whitespace-only chunks.
    return [c.strip() for c in chunks if c.strip()]


def _chunk_fixed(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Fixed-size character windows that overlap by ``overlap`` characters."""
    if chunk_size <= 0:
        raise ValueError("--chunk-size must be a positive integer.")
    if not 0 <= overlap < chunk_size:
        raise ValueError("--overlap must satisfy 0 <= overlap < chunk-size.")

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunks.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return chunks


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences on terminal punctuation (.?! and Hebrew)."""
    # Split after sentence-ending punctuation followed by whitespace.
    parts = re.split(r"(?<=[.!?׃])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _pack(units: list[str], chunk_size: int) -> list[str]:
    """Greedily pack text units into chunks no larger than ``chunk_size``.

    A single unit longer than ``chunk_size`` is sliced with a fixed window so
    that no text is ever dropped.
    """
    chunks: list[str] = []
    current = ""
    for unit in units:
        if len(unit) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_chunk_fixed(unit, chunk_size, 0))
            continue
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= chunk_size:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks


def _chunk_sentences(text: str, chunk_size: int) -> list[str]:
    """Sentence-based splitting, packed up to ``chunk_size``."""
    return _pack(_split_sentences(text), chunk_size)


def _chunk_paragraphs(text: str, chunk_size: int) -> list[str]:
    """Paragraph-based splitting (on blank lines), packed up to ``chunk_size``."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return _pack(paragraphs, chunk_size)


# --------------------------------------------------------------------------- #
# Embeddings (Google Gemini)
# --------------------------------------------------------------------------- #

def embed_chunks(api_key: str, chunks: list[str]) -> list[list[float]]:
    """Generate a Gemini embedding for each chunk, in batches."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = types.EmbedContentConfig(
        output_dimensionality=EMBEDDING_DIM,
        task_type="RETRIEVAL_DOCUMENT",
    )

    embeddings: list[list[float]] = []
    total = len(chunks)
    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[start:start + EMBED_BATCH_SIZE]
        log.info(
            "Embedding chunks %d-%d of %d ...",
            start + 1, start + len(batch), total,
        )
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001 - surface a readable message
            raise RuntimeError(f"Gemini embedding request failed: {exc}") from exc

        for embedding in result.embeddings:
            values = list(embedding.values)
            if len(values) != EMBEDDING_DIM:
                raise RuntimeError(
                    f"Unexpected embedding dimension {len(values)} "
                    f"(expected {EMBEDDING_DIM})."
                )
            embeddings.append(values)

    if len(embeddings) != total:
        raise RuntimeError(
            f"Embedding count mismatch: got {len(embeddings)} for {total} chunks."
        )
    return embeddings


# --------------------------------------------------------------------------- #
# Database (PostgreSQL + pgvector)
# --------------------------------------------------------------------------- #

def connect(postgres_url: str):
    """Open a connection and make sure the pgvector extension is registered."""
    import psycopg
    from pgvector.psycopg import register_vector

    try:
        conn = psycopg.connect(postgres_url)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Could not connect to PostgreSQL: {exc}") from exc

    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Failed to enable the 'vector' extension. Ensure pgvector is "
            f"installed and the DB user has permission: {exc}"
        ) from exc

    register_vector(conn)
    return conn


def ensure_table(conn, table: str, recreate: bool) -> None:
    """Create the target table (optionally dropping it first)."""
    from psycopg import sql

    identifier = sql.Identifier(table)

    if recreate:
        log.info("Dropping existing table %s (if any) ...", table)
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(identifier))

    conn.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {table} (
                id              SERIAL PRIMARY KEY,
                chunk_text      TEXT NOT NULL,
                embedding       VECTOR({dim}) NOT NULL,
                filename        TEXT NOT NULL,
                split_strategy  TEXT NOT NULL,
                created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        ).format(table=identifier, dim=sql.Literal(EMBEDDING_DIM))
    )
    conn.commit()


def insert_chunks(
    conn,
    table: str,
    filename: str,
    strategy: str,
    chunks: list[str],
    embeddings: list[list[float]],
) -> int:
    """Insert all chunks + embeddings in a single transaction."""
    from psycopg import sql

    rows = [
        (chunk, embedding, filename, strategy)
        for chunk, embedding in zip(chunks, embeddings)
    ]
    query = sql.SQL(
        "INSERT INTO {table} (chunk_text, embedding, filename, split_strategy) "
        "VALUES (%s, %s, %s, %s)"
    ).format(table=sql.Identifier(table))

    with conn.cursor() as cur:
        cur.executemany(query, rows)
    conn.commit()
    return len(rows)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    """Define the command-line interface."""
    parser = argparse.ArgumentParser(
        description="Index a PDF/DOCX into PostgreSQL with Gemini embeddings.",
    )
    parser.add_argument("--file", required=True, help="Path to a PDF or DOCX file.")
    parser.add_argument(
        "--strategy",
        choices=["fixed", "sentence", "paragraph"],
        default=DEFAULT_STRATEGY,
        help=f"Chunking strategy (default: {DEFAULT_STRATEGY}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Max chunk size in characters (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help=f"Overlap for fixed-size chunks (default: {DEFAULT_OVERLAP}).",
    )
    parser.add_argument(
        "--table",
        default=DEFAULT_TABLE,
        help=f"Target table name (default: {DEFAULT_TABLE}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract and chunk only. No Gemini calls, no DB writes.",
    )
    parser.add_argument(
        "--recreate-table",
        action="store_true",
        help="Drop and recreate the target table before inserting.",
    )
    return parser


def preview(chunks: list[str]) -> None:
    """Log a short summary of the produced chunks."""
    sizes = [len(c) for c in chunks]
    log.info("Produced %d chunk(s).", len(chunks))
    if chunks:
        log.info(
            "Chunk size: min=%d, max=%d, avg=%d characters.",
            min(sizes), max(sizes), sum(sizes) // len(sizes),
        )
        snippet = chunks[0][:200].replace("\n", " ")
        log.info("First chunk preview: %s%s", snippet, "..." if len(chunks[0]) > 200 else "")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run(args: argparse.Namespace) -> None:
    """Run the full indexing pipeline based on parsed CLI arguments."""
    config = load_config()
    path = Path(args.file)

    # 1. Extract + clean.
    log.info("Extracting text from %s ...", path)
    text = clean_text(extract_text(path))
    if not text:
        raise ValueError(
            "No extractable text found in the file (it may be empty or scanned)."
        )
    log.info("Extracted %d characters.", len(text))

    # 2. Chunk.
    log.info("Chunking with strategy '%s' ...", args.strategy)
    chunks = chunk_text(text, args.strategy, args.chunk_size, args.overlap)
    if not chunks:
        raise ValueError("Chunking produced no chunks.")
    preview(chunks)

    if args.dry_run:
        log.info("Dry run complete - no embeddings generated and nothing stored.")
        return

    # 3. Embed.
    api_key = require(config.gemini_api_key, "GEMINI_API_KEY")
    log.info("Generating embeddings with %s ...", EMBEDDING_MODEL)
    embeddings = embed_chunks(api_key, chunks)

    # 4. Store.
    postgres_url = require(config.postgres_url, "POSTGRES_URL")
    log.info("Connecting to PostgreSQL ...")
    conn = connect(postgres_url)
    try:
        ensure_table(conn, args.table, args.recreate_table)
        inserted = insert_chunks(
            conn, args.table, path.name, args.strategy, chunks, embeddings,
        )
        log.info("Stored %d chunk(s) into table '%s'.", inserted, args.table)
    finally:
        conn.close()


def main() -> int:
    """Entry point: configure logging, parse args, run, and handle errors."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args()
    try:
        run(args)
    except Exception as exc:  # noqa: BLE001 - top-level guard
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
