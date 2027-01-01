
# must read README.md to avoid any error
# to run the project: type streamlit run app.py on terminal
import re
import uuid
from pathlib import Path

import chromadb
import numpy as np # to use it for later progress
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

st.set_page_config(page_title="SEARCH FUSION", layout="wide")

st.title("SEARCH FUSION")
st.write("Upload documents, process them into chunks, and search by meaning rather than relying only on exact keywords.")

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path="./chroma_store")
    # A collection makes repeated uploads predictable within this app.
    return client.get_or_create_collection(
        name="search_fusion_demo",
        metadata={"hnsw:space": "cosine"}
    )

def read_upload(file):
    name = file.name
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in {".txt", ".md", ".csv"}:
        return file.getvalue().decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {suffix}")

def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def chunk_text(text, chunk_words=120, overlap=25):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_words - overlap)
    for start in range(0, len(words), step):
        part = words[start:start + chunk_words]
        if part:
            chunks.append(" ".join(part))
        if start + chunk_words >= len(words):
            break
    return chunks

def tokenize(text):
    return set(re.findall(r"[a-zA-Z0-9_]+", text.lower()))

def ingest_documents(files, chunk_words, overlap):
    collection = get_collection()
    model = load_model()
    all_chunks, ids, metadatas = [], [], []
    for file in files:
        raw = read_upload(file)
        cleaned = clean_text(raw)
        pieces = chunk_text(cleaned, chunk_words, overlap)
        for idx, piece in enumerate(pieces):
            all_chunks.append(piece)
            ids.append(str(uuid.uuid4()))
            metadatas.append({"source": file.name, "chunk": idx + 1})
    if not all_chunks:
        return 0
    embeddings = model.encode(all_chunks, normalize_embeddings=True).tolist()
    collection.add(ids=ids, documents=all_chunks, metadatas=metadatas, embeddings=embeddings)
    return len(all_chunks)

def search(query, mode, top_k):
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return pd.DataFrame()
    model = load_model()
    qvec = model.encode([query], normalize_embeddings=True)[0]
    result = collection.query(
        query_embeddings=[qvec.tolist()],
        n_results=min(max(top_k * 3, top_k), count),
        include=["documents", "metadatas", "distances"]
    )
    rows = []
    qterms = tokenize(query)
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    distances = result["distances"][0]
    semantic_scores = [max(0.0, 1.0 - float(d)) for d in distances]
    for rank, (doc, meta, sem) in enumerate(zip(docs, metas, semantic_scores), start=1):
        dterms = tokenize(doc)
        keyword = len(qterms & dterms) / max(1, len(qterms))
        # Reciprocal-rank-inspired hybrid score: combine semantic relevance and keyword overlap.
        hybrid = 0.75 * sem + 0.25 * keyword
        score = sem if mode == "Semantic" else keyword if mode == "Keyword" else hybrid
        rows.append({
            "Source": meta.get("source", "Unknown"),
            "Chunk": meta.get("chunk", "?"),
            "Semantic score": round(sem, 4),
            "Keyword overlap": round(keyword, 4),
            "Hybrid score": round(hybrid, 4),
            "Sort score": score,
            "Text": doc
        })
    frame = pd.DataFrame(rows).sort_values("Sort score", ascending=False).head(top_k)
    return frame.drop(columns=["Sort score"]).reset_index(drop=True)

with st.sidebar:
    st.header("1. Document processing")
    uploads = st.file_uploader(
        "Upload TXT, Markdown, CSV or PDF files",
        type=["txt", "md", "csv", "pdf"],
        accept_multiple_files=True
    )
    chunk_words = st.slider("Chunk size (words)", 50, 300, 120, 10)
    overlap = st.slider("Chunk overlap (words)", 0, 80, 25, 5)
    if st.button("Process uploaded documents", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Upload at least one document first.")
        else:
            with st.spinner("Cleaning, chunking and embedding documents..."):
                try:
                    n = ingest_documents(uploads, chunk_words, overlap)
                    st.success(f"Added {n} chunks to ChromaDB.")
                except Exception as e:
                    st.error(f"Could not process documents: {e}")
    st.divider()
    st.header("2. Search settings")
    mode = st.selectbox("Retrieval method", ["Semantic", "Keyword", "Hybrid"])
    top_k = st.slider("Number of results", 1, 10, 5)
    st.caption("Semantic uses vector similarity. Keyword uses token overlap. Hybrid combines both.")

col_a, col_b = st.columns([2, 1])
with col_a:
    query = st.text_input("Ask a question about your documents", placeholder="e.g. How can a company protect customer information?")
with col_b:
    st.write("")
    st.write("")
    run_search = st.button("Search documents", type="primary", use_container_width=True)

collection = get_collection()
st.info(f"Indexed chunks currently stored: **{collection.count()}**")

if run_search:
    if not query.strip():
        st.warning("Enter a search query.")
    elif collection.count() == 0:
        st.warning("Upload and process documents before searching.")
    else:
        with st.spinner("Finding relevant document sections..."):
            results = search(query.strip(), mode, top_k)
        if results.empty:
            st.info("No results found.")
        else:
            st.subheader("Retrieved document sections")
            for i, row in results.iterrows():
                with st.expander(f"{i+1}. {row['Source']} — chunk {row['Chunk']}"):
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Semantic", row["Semantic score"])
                    m2.metric("Keyword overlap", row["Keyword overlap"])
                    m3.metric("Hybrid", row["Hybrid score"])
                    st.write(row["Text"])
            st.download_button(
                "Download results as CSV",
                results.to_csv(index=False).encode("utf-8"),
                file_name="search_fusion_results.csv",
                mime="text/csv"
            )

st.divider()
