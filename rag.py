
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

DATA_PATH = Path("data/policies")


def create_vector_store():
    documents = []

    for file_path in DATA_PATH.glob("*.txt"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        documents.extend(loader.load())

    if not documents:
        raise ValueError(f"No policy documents found in {DATA_PATH}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vector_store = FAISS.from_documents(chunks, embeddings)

    return vector_store


def retrieve_documents(vector_store, query, top_k=3):
    return vector_store.similarity_search(query, k=top_k)


def retrieve_with_scores(vector_store, query, top_k=3):
    return vector_store.similarity_search_with_score(query, k=top_k)


def get_relevant_context(vector_store, query, top_k=3):
    results = retrieve_with_scores(vector_store, query, top_k)

    if not results:
        return "", [], []

    context_parts = []
    sources = []
    distances = []

    for doc, score in results:
        source = os.path.basename(
            doc.metadata.get("source", "Unknown")
        )

        context_parts.append(
            f"Source: {source}\nContent: {doc.page_content}"
        )

        sources.append(source)
        distances.append(float(score))

    context = "\n\n".join(context_parts)

    return context, sources, distances


def get_context(vector_store, query, top_k=3):
    results = retrieve_documents(vector_store, query, top_k)

    context_parts = []
    sources = []

    for doc in results:
        source = os.path.basename(
            doc.metadata.get("source", "Unknown")
        )

        context_parts.append(
            f"Source: {source}\nContent: {doc.page_content}"
        )

        sources.append(source)

    context = "\n\n".join(context_parts)

    return context, sources
