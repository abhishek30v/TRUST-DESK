"""Chunking, file loading and the ingestion pipeline."""

import pytest

from conftest import KB_DIR
from trustdesk.ingestion import chunk_text, load_directory, load_file, make_chunks


def test_chunks_respect_size_and_cover_text():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 300 + 50 for c in chunks)
    for i in range(20):  # nothing lost
        assert any(f"Paragraph {i}." in c for c in chunks)


def test_chunks_overlap():
    text = " ".join(f"token{i}" for i in range(400))
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=60)
    last_word_of_first = chunks[0].split()[-1]
    assert last_word_of_first in chunks[1]


def test_short_and_empty_text():
    assert chunk_text("   ") == []
    assert chunk_text("hello world", 100, 10) == ["hello world"]


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, chunk_overlap=100)


def test_chunk_ids_are_stable_and_unique():
    meta = {"source": "a.md"}
    a = make_chunks("x " * 1000, meta, 200, 20)
    b = make_chunks("x " * 1000, meta, 200, 20)
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a)
    assert a[0].metadata["chunk_index"] == 0 and a[0].metadata["source"] == "a.md"


def test_load_directory_assigns_business_units():
    docs = load_directory(KB_DIR)
    units = {d.metadata["source"]: d.metadata["unit"] for d in docs}
    assert units["password_policy.md"] == "global"
    assert units["finance_unit_it_policy.md"] == "finance"
    assert units["healthcare_unit_compliance.md"] == "healthcare"
    pw = next(d for d in docs if d.metadata["source"] == "password_policy.md")
    assert pw.metadata["title"].startswith("Corporate Password Policy")


def test_load_file_rejects_unsupported(tmp_path):
    p = tmp_path / "image.png"
    p.write_bytes(b"\x89PNG")
    with pytest.raises(ValueError):
        load_file(p)


def test_load_docx_and_pdf(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("Printer Setup Guide")
    d.add_paragraph("Use the queue named FOLLOW-ME to print on any floor.")
    path = tmp_path / "printer.docx"
    d.save(str(path))
    loaded = load_file(path)
    assert "FOLLOW-ME" in loaded.text and loaded.metadata["file_type"] == "docx"

    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    pdf_path = tmp_path / "blank.pdf"
    with open(pdf_path, "wb") as fh:
        writer.write(fh)
    assert load_file(pdf_path).metadata["file_type"] == "pdf"


def test_ingested_store_counts(kb_store):
    assert kb_store.count() >= 6
