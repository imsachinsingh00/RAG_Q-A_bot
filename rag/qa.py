"""Question answering over a FAISS vector store with inline citations."""
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


TOP_K = 4
LLM_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a helpful assistant answering questions about uploaded documents.

Use ONLY the context below to answer the user's question. If the answer is not in the
context, say so honestly — do not invent information.

When you use information from the context, cite it inline using the format
[source: FILENAME, page: N]. If multiple chunks support a claim, cite all of them.

Context:
{context}
"""

USER_PROMPT = "Question: {question}"


def _format_context(docs: List[Document]) -> str:
    """Render retrieved chunks with labeled source headers so the LLM can cite them."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(
            f"[Chunk {i} | source: {source}, page: {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_question(
    vectorstore: FAISS,
    question: str,
    k: int = TOP_K,
) -> Tuple[str, List[Document]]:
    """
    Retrieve the top-k most relevant chunks and ask the LLM to answer with citations.

    Returns (answer_text, source_documents) so the UI can also display the raw chunks
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    source_docs = retriever.invoke(question)

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
    )

    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

    chain = prompt | llm
    response = chain.invoke(
        {"context": _format_context(source_docs), "question": question}
    )
    return response.content, source_docs
