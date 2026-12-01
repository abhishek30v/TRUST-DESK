"""Load the knowledge base into the vector store.

Usage (from the project root):
    python -m scripts.ingest                     # ingest data/knowledge_base
    python -m scripts.ingest --path my_docs      # ingest another folder
    python -m scripts.ingest --reset             # wipe the store first
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from trustdesk.factory import ConfigurationError, build_store
from trustdesk.config import Settings
from trustdesk.ingestion import ingest_directory


def main(argv: list[str] | None = None) -> int:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="Ingest documents into the TrustDesk knowledge base.")
    parser.add_argument("--path", type=Path, default=settings.knowledge_base_dir, help="Folder with PDF/DOCX/TXT/MD files")
    parser.add_argument("--reset", action="store_true", help="Delete existing vectors before ingesting")
    args = parser.parse_args(argv)

    if not args.path.exists():
        print(f"Folder not found: {args.path}")
        return 1

    try:
        store = build_store(settings)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 1

    print(f"Vector store : {settings.vector_store}")
    print(f"Source folder: {args.path}")
    if args.reset:
        store.clear()
        print("Existing vectors deleted.")

    report = ingest_directory(store, args.path, settings.chunk_size, settings.chunk_overlap)
    print(f"Ingested {report.files} file(s) -> {report.chunks} chunk(s):")
    for s in report.sources:
        print(f"  - {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
