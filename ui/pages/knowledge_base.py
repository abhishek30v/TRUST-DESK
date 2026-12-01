"""📚 Knowledge base - ingest company documents into the vector store."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from trustdesk.ingestion import SUPPORTED_EXTENSIONS, ingest_directory, ingest_files
from ui import common, theme

common.init_session()
common.show_flash()

theme.page_header("📚 Knowledge base", "PDF / DOCX / TXT / MD → chunking → embedding → vector store. Sub-folder name = business unit.")

base = common.base_settings()
try:
    store = common.get_store(base)
except common.ConfigurationError as exc:
    st.error(str(exc))
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Indexed chunks", common.kb_count(store))
c2.metric("Vector store", "demo (local)" if base.demo_mode else base.vector_store)
c3.metric("Chunk size / overlap", f"{base.chunk_size} / {base.chunk_overlap}")

# --- documents on disk ------------------------------------------------------------
rows = []
for root, origin in ((base.knowledge_base_dir, "sample KB"), (common.UPLOAD_DIR, "uploaded / ticket")):
    if not root.exists():
        continue
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            rel = p.relative_to(root)
            rows.append({
                "Document": p.name,
                "Business unit": rel.parts[0] if len(rel.parts) > 1 else "global",
                "Origin": origin,
                "Size (KB)": round(p.stat().st_size / 1024, 1),
            })
st.markdown("##### Documents")
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
else:
    st.caption("No documents found.")

left, right = st.columns(2, gap="large")

with left:
    st.markdown("##### Sample knowledge base")
    st.caption(f"Folder: `{base.knowledge_base_dir}`")
    if st.button("Ingest sample knowledge base", type="primary", key="kb-page-ingest"):
        with st.spinner("Chunking, embedding and indexing…"):
            report = ingest_directory(store, base.knowledge_base_dir, base.chunk_size, base.chunk_overlap)
        st.success(f"Indexed {report.files} files → {report.chunks} chunks")

with right:
    st.markdown("##### Upload documents")
    uploads = st.file_uploader(
        "Add documents", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS], accept_multiple_files=True
    )
    units = common.business_units()
    unit = st.selectbox("Business unit for uploads", [*units, "new unit…"])
    if unit == "new unit…":
        unit = st.text_input("New business unit name").strip().lower() or "global"
    if uploads and st.button("Ingest uploaded files"):
        target = common.UPLOAD_DIR / unit if unit != "global" else common.UPLOAD_DIR
        target.mkdir(parents=True, exist_ok=True)
        paths = []
        for f in uploads:
            p = target / Path(f.name).name
            p.write_bytes(f.getbuffer())
            paths.append(p)
        with st.spinner("Indexing uploads…"):
            report = ingest_files(store, paths, root=common.UPLOAD_DIR,
                                  chunk_size=base.chunk_size, chunk_overlap=base.chunk_overlap)
        st.success(f"Indexed {report.files} files → {report.chunks} chunks")

# --- answer memory -------------------------------------------------------------------
st.markdown("##### 🧠 Answer memory")
mem = common.memory()
entries = mem.entries()
st.caption(
    f"Top-graded KB answers remembered for repeated questions ({len(entries)} stored, expire after "
    f"{base.memory_ttl_days} days). A remembered answer is reused without searching the KB or the web. "
    "Forget an entry if the underlying document changed."
)
if entries:
    st.dataframe(
        pd.DataFrame([{"Question": e.question, "Reused": e.hits, "Sources": ", ".join(sorted({d.source for d in e.sources})),
                       "Stored": e.created_at[:16].replace("T", " ")} for e in entries]),
        hide_index=True, width="stretch",
    )
    m1, m2 = st.columns([3, 1], vertical_alignment="bottom")
    labels = {f"{e.question} (#{e.id})": e.id for e in entries}
    pick = m1.selectbox("Forget one answer", list(labels))
    if m2.button("Forget", width="stretch"):
        mem.forget(labels[pick])
        common.flash("Answer forgotten.", "🧠")
        st.rerun()
    if st.button("Clear all remembered answers"):
        n = mem.clear()
        common.flash(f"Cleared {n} remembered answer(s).", "🧠")
        st.rerun()

with st.expander("⚠️ Danger zone"):
    st.caption("Remove every chunk from the vector store (documents on disk are kept) and the answer memory. "
               "Re-ingest afterwards.")
    confirm = st.checkbox("I understand this empties the index")
    if st.button("Clear index", disabled=not confirm):
        store.clear()
        common.memory().clear()  # remembered answers would cite documents that are gone
        common.flash("Index and answer memory cleared.")
        st.rerun()
