"""Streamlit UI for the Document Q&A RAG app."""
import os

import streamlit as st
from dotenv import load_dotenv

from rag.ingest import build_vectorstore
from rag.qa import answer_question

load_dotenv()


st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")
st.title("📄 Document Q&A")
st.caption("Upload 1-3 PDFs and ask questions. Answers include citations.")


# --- API key check ---
if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY not found. Add it to your .env file and restart.")
    st.stop()


# --- Session state ---
# The vectorstore is kept in memory across reruns so we only embed once per upload.
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --- Sidebar: upload + index ---
with st.sidebar:
    st.header("1. Upload PDFs")
    uploaded_files = st.file_uploader(
        "Drop up to 3 PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and len(uploaded_files) > 3:
        st.warning("Please upload at most 3 PDFs. Only the first 3 will be used.")
        uploaded_files = uploaded_files[:3]

    if st.button("Build index", disabled=not uploaded_files, type="primary"):
        with st.spinner("Reading, chunking, and embedding PDFs…"):
            try:
                st.session_state.vectorstore = build_vectorstore(uploaded_files)
                st.session_state.indexed_files = [f.name for f in uploaded_files]
                st.session_state.chat_history = []
                st.success(f"Indexed {len(uploaded_files)} file(s).")
            except Exception as e:
                st.error(f"Failed to build index: {e}")

    if st.session_state.indexed_files:
        st.divider()
        st.subheader("Indexed files")
        for name in st.session_state.indexed_files:
            st.write(f"• {name}")

# --- Main: Q&A ---
st.header("2. Ask a question")

if st.session_state.vectorstore is None:
    st.info("Upload PDFs and build the index from the sidebar to get started.")
else:
    question = st.chat_input("Ask something about your documents…")
    if question:
        with st.spinner("Thinking…"):
            try:
                answer, sources = answer_question(
                    st.session_state.vectorstore, question
                )
                st.session_state.chat_history.append((question, answer, sources))
            except Exception as e:
                st.error(f"Failed to answer: {e}")

    # Render history newest-first so the latest answer is always visible at the top.
    for q, a, srcs in reversed(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(a)
            with st.expander(f"📚 Sources ({len(srcs)} chunks)"):
                for i, doc in enumerate(srcs, start=1):
                    src = doc.metadata.get("source", "unknown")
                    page = doc.metadata.get("page", "?")
                    st.markdown(f"**{i}. {src} — page {page}**")
                    snippet = doc.page_content.strip().replace("\n", " ")
                    if len(snippet) > 400:
                        snippet = snippet[:400] + "…"
                    st.caption(snippet)
