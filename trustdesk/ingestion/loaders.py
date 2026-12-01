"""Load knowledge-base files (PDF, DOCX, TXT, MD) into plain text.

Business-unit support: files may be organised as
    knowledge_base/<unit>/<file>
The first folder name becomes the chunk's `unit` metadata (e.g. "finance"),
files directly in the root get unit "global". The assistant uses this to tell
employees which unit a rule applies to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@dataclass
class LoadedDocument:
    text: str
    metadata: dict = field(default_factory=dict)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    return "\n".join(p.text for p in document.paragraphs)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


_READERS = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_text, ".md": _read_text}


def _guess_title(text: str, path: Path) -> str:
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:120]
    return path.stem.replace("_", " ").title()


def load_file(path: Path, root: Path | None = None) -> LoadedDocument:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in _READERS:
        raise ValueError(f"Unsupported file type: {path.name}")
    text = _READERS[ext](path)

    unit = "global"
    if root is not None:
        rel = path.resolve().relative_to(Path(root).resolve())
        if len(rel.parts) > 1:
            unit = rel.parts[0].lower()

    return LoadedDocument(
        text=text,
        metadata={
            "source": path.name,
            "title": _guess_title(text, path),
            "unit": unit,
            "file_type": ext.lstrip("."),
        },
    )


def load_directory(root: Path) -> list[LoadedDocument]:
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    return [load_file(p, root) for p in files]
