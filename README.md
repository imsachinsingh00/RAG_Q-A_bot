# Document Q&A

A small RAG app to ask questions over PDF files. Upload 1 to 3 PDFs, ask a
question, get an answer with citations (filename and page number).

Stack: Python, LangChain, OpenAI, FAISS, Streamlit.


## Setup

You need conda and an OpenAI API key.

```
conda create --name sufienv python==3.10 -y
conda activate sufienv
pip install -r requirements.txt
```

Copy the env file and add your key:

```
cp .env.example .env
```

Open `.env` and paste your OpenAI key.


## Run

```
streamlit run app.py
```

This opens the app at http://localhost:8501.

In the app:
1. Upload up to 3 PDFs from the sidebar
2. Click "Build index"
3. Ask a question in the chat box


## Files

```
app.py            Streamlit UI
rag/ingest.py     PDF loading, chunking, embedding, FAISS index
rag/qa.py         Retrieval and LLM call
requirements.txt
.env.example
```


## How it works

PDFs are loaded page by page, split into chunks of about 1000 characters,
embedded with OpenAI, and stored in a FAISS index in memory. When you ask
a question, the top 4 most similar chunks are retrieved and passed to
gpt-4o-mini with a prompt that tells it to cite sources inline.


## Limitations

- Index is in memory only, gets cleared on restart
- No OCR, so scanned PDFs won't work
- Tables and multi-column PDFs can chunk awkwardly
- Citations are page-level, not section-level
- No chat history between questions


## To do

- Save index to disk
- Better PDF parsing for tables
- Multi turn chat
- Streaming responses