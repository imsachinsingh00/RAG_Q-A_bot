"""PDF ingestion: load, chunk, embed, and build a FAISS vector store."""
import os
import tempfile
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "text-embedding-3-small"


def load_pdf(file_path: str, source_name: str) -> List[Document]:
    """Load a single PDF and attach a clean source filename to each page's metadata."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    # PyPDFLoader sets metadata['source'] to the temp file path and 'page' to a 0-indexed
    # page number. Overwrite 'source' with the user-facing filename and 1-index the page
    # so citations look natural to a human reader.
    for page in pages:
        page.metadata["source"] = source_name
        page.metadata["page"] = page.metadata.get("page", 0) + 1
    return pages


def chunk_documents(docs: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks suitable for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Prefer splitting on paragraph / sentence boundaries before falling back to chars.
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore(uploaded_files) -> FAISS:
    """
    Build an in-memory FAISS vector store from a list of Streamlit UploadedFile objects.

    Each uploaded file is written to a temp path (PyPDFLoader needs a real file path),
    loaded, chunked, and embedded with OpenAI. Metadata on every chunk includes the
    original filename and page number so the QA citation.
    """
    all_docs: List[Document] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for uploaded in uploaded_files:
            tmp_path = os.path.join(tmpdir, uploaded.name)
            with open(tmp_path, "wb") as f:
                f.write(uploaded.getbuffer())
            all_docs.extend(load_pdf(tmp_path, uploaded.name))

    if not all_docs:
        raise ValueError("No text could be extracted from the uploaded PDFs.")

    chunks = chunk_documents(all_docs)

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore
