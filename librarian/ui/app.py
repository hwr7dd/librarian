"""Librarian — Streamlit UI.

Run with:  streamlit run librarian/ui/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# allow running via `streamlit run librarian/ui/app.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from librarian.core.config import DEFAULT_CONFIG
from librarian.core.models import DocumentStatus
from librarian.pipeline.ingest import LibrarianPipeline

st.set_page_config(page_title="Librarian", page_icon="📚", layout="wide")


@st.cache_resource
def get_pipeline():
    return LibrarianPipeline(DEFAULT_CONFIG)


pipeline = get_pipeline()
config = pipeline.config

STATUS_COLORS = {
    DocumentStatus.ACTIVE: "🟢",
    DocumentStatus.PENDING_REVIEW: "🟡",
    DocumentStatus.QUARANTINED: "🔴",
    DocumentStatus.SUPERSEDED: "⚪",
    DocumentStatus.REJECTED: "⚫",
}

SCORE_COLOR = lambda s: "🟢" if s <= config.additive_max_score else ("🟡" if s <= config.update_max_score else "🔴")

with st.sidebar:
    st.title("📚 Librarian")
    st.caption("Agentic conflict detection for RAG ingestion")
    st.divider()
    st.markdown("**Active configuration**")
    st.markdown(f"- Vectorizer: `{pipeline.vectorizer.name}`")
    st.markdown(f"- Vector store: `{pipeline.vector_store.name}`")
    st.markdown(f"- LLM reasoning: `{pipeline.llm_provider.name}`")
    if pipeline.llm_provider.name == "mock":
        st.info("Using the heuristic mock reasoner (no API key set). Set ANTHROPIC_API_KEY or "
                "OPENAI_API_KEY for real semantic comparisons.", icon="ℹ️")
    st.divider()
    docs = pipeline.list_documents()
    counts = {}
    for d in docs:
        counts[d.status] = counts.get(d.status, 0) + 1
    st.markdown("**Library stats**")
    for status in DocumentStatus:
        st.markdown(f"{STATUS_COLORS[status]} {status.value}: {counts.get(status, 0)}")

tab_ingest, tab_library, tab_quarantine, tab_history = st.tabs(
    ["📥 Ingest", "📖 Document Library", "🚨 Quarantine & Review", "🗂 Conflict History"]
)

# ---------------- Ingest ----------------
with tab_ingest:
    st.subheader("Submit a document to the pipeline")
    with st.form("ingest_form", clear_on_submit=False):
        title = st.text_input("Title", placeholder="e.g. Orders ERD v3")
        content = st.text_area("Document content", height=220,
                                placeholder="Paste the document text (specs, ERD field lists, prose, etc.)")
        context_raw = st.text_area(
            "Context documents (optional)", height=100,
            placeholder="Optional: paste a changelog / decision record, one per line prefixed with '---' to "
                        "separate multiple context snippets. e.g.:\n"
                        "Orders ERD v3 supersedes Orders ERD v2, which is deprecated as of 2026-08-01.",
        )
        submitted = st.form_submit_button("Submit to Librarian", type="primary")

    if submitted:
        if not title or not content:
            st.error("Title and content are required.")
        else:
            context_texts = [c.strip() for c in context_raw.split("---") if c.strip()] if context_raw else []
            with st.spinner("Embedding, searching for similar documents, and reasoning about conflicts..."):
                result = pipeline.submit_document(title=title, content=content, context_texts=context_texts)

            status = result.document.status
            if status == DocumentStatus.ACTIVE:
                st.success(f"{STATUS_COLORS[status]} Ingested — {result.message}")
            elif status == DocumentStatus.PENDING_REVIEW:
                st.warning(f"{STATUS_COLORS[status]} Ingested but flagged — {result.message}")
            elif status == DocumentStatus.QUARANTINED:
                st.error(f"{STATUS_COLORS[status]} Quarantined — {result.message}")
            else:
                st.info(f"{STATUS_COLORS[status]} {result.message}")

            if result.conflicts:
                st.markdown("**Conflict analysis**")
                for c in result.conflicts:
                    existing = pipeline.store.get_document(c.existing_doc_id)
                    with st.container(border=True):
                        col1, col2, col3 = st.columns([3, 1, 1])
                        col1.markdown(f"vs **{existing.title if existing else c.existing_doc_id}**")
                        col2.markdown(f"similarity `{c.similarity:.2f}`")
                        col3.markdown(f"{SCORE_COLOR(c.conflict_score)} score `{c.conflict_score:.0f}`")
                        st.caption(f"Classification: `{c.classification.value}`  ·  Action: `{c.action.value}`")
                        st.write(c.reasoning)

# ---------------- Document Library ----------------
with tab_library:
    st.subheader("Document library")
    filter_status = st.selectbox(
        "Filter by status", ["all"] + [s.value for s in DocumentStatus], index=0,
    )
    docs = pipeline.list_documents(DocumentStatus(filter_status) if filter_status != "all" else None)
    if not docs:
        st.caption("No documents yet — submit one in the Ingest tab.")
    for d in docs:
        with st.expander(f"{STATUS_COLORS[d.status]} {d.title}  —  {d.status.value}  ({d.id})"):
            st.text(d.content)
            if d.metadata:
                st.json(d.metadata)

# ---------------- Quarantine & Review ----------------
with tab_quarantine:
    st.subheader("Needs human review")
    unresolved = pipeline.list_quarantine()
    if not unresolved:
        st.caption("Nothing pending review.")
    for c in unresolved:
        new_doc = pipeline.store.get_document(c.new_doc_id)
        existing_doc = pipeline.store.get_document(c.existing_doc_id)
        with st.container(border=True):
            st.markdown(f"**{new_doc.title if new_doc else c.new_doc_id}**  vs  **{existing_doc.title if existing_doc else c.existing_doc_id}**")
            st.caption(f"Classification: `{c.classification.value}`  ·  Score: `{c.conflict_score:.0f}`  ·  Similarity: `{c.similarity:.2f}`")
            st.write(c.reasoning)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**New submission**")
                st.text(new_doc.content if new_doc else "(missing)")
            with col2:
                st.markdown("**Existing document**")
                st.text(existing_doc.content if existing_doc else "(missing)")

            b1, b2, b3 = st.columns(3)
            if b1.button("✅ Keep new (supersede existing)", key=f"keep_new_{c.id}"):
                pipeline.review_quarantine(c.id, keep="new")
                st.rerun()
            if b2.button("↩️ Keep existing (reject new)", key=f"keep_existing_{c.id}"):
                pipeline.review_quarantine(c.id, keep="existing")
                st.rerun()
            b3.caption(f"conflict id: {c.id}")

# ---------------- Conflict History ----------------
with tab_history:
    st.subheader("All conflict records")
    all_conflicts = pipeline.list_conflicts()
    if not all_conflicts:
        st.caption("No conflicts recorded yet.")
    else:
        rows = []
        for c in all_conflicts:
            new_doc = pipeline.store.get_document(c.new_doc_id)
            existing_doc = pipeline.store.get_document(c.existing_doc_id)
            rows.append({
                "new": new_doc.title if new_doc else c.new_doc_id,
                "existing": existing_doc.title if existing_doc else c.existing_doc_id,
                "classification": c.classification.value,
                "score": c.conflict_score,
                "action": c.action.value,
                "resolved": c.resolved,
            })
        st.dataframe(rows, use_container_width=True)
