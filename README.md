# SEARCH FUSION 

A beginner-friendly document search app demonstrating document ingestion, cleaning, chunking,
embeddings, ChromaDB vector storage, semantic search, keyword search and hybrid ranking.


## Setup 

```powershell
cd search_fusion_demo
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## How to use
1. Upload one or more `.txt`, `.md`, `.csv`, or text-based `.pdf` files in the sidebar.
2. Adjust chunk size and overlap if desired.
3. Click **Process uploaded documents**.
4. Enter a natural-language question.
5. Select Semantic, Keyword, or Hybrid retrieval.
6. Click **Search documents** and inspect the retrieved chunks and scores.
7. Download results as CSV if needed.

## Skills demonstrated
- Python functions, file handling, regular expressions
- Pandas DataFrames and CSV export
- NumPy-backed vector operations
- Text cleaning and normalization
- Document chunking with overlap
- Sentence Transformers embeddings
- ChromaDB persistent vector storage and similarity search
- Semantic, keyword, and hybrid retrieval
- Metadata tracking and result ranking
- Streamlit user interface

## Important implementation notes
- The embedding model is `all-MiniLM-L6-v2`.
- ChromaDB persists its local index in `./chroma_store`.
- The demo's hybrid score is a simple weighted combination:
  `0.75 * semantic_similarity + 0.25 * keyword_overlap`.
- This is an educational baseline. It is not a full production search engine and does not
  implement a learned cross-encoder reranker, authentication, or advanced PDF OCR.
- If you re-upload the same file, it adds another set of chunks. For a clean reset, stop the
  app and delete the `chroma_store` folder.

## Troubleshooting
- PDF extraction works for PDFs with selectable text. Scanned PDFs need OCR.
- First model download can take time.
- If PowerShell blocks activation, run:
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
  and activate again.

## What this project demonstrates

- **Pandas:** organizes retrieved results into a DataFrame and exports CSV.
- **NumPy:** works with embedding vectors through the embedding model's numerical output.
- **Text preprocessing:** removes URLs, null characters and excess whitespace.
- **Chunking:** splits long documents into overlapping sections.
- **Embeddings:** Sentence Transformers represents each chunk as a numerical vector.
- **ChromaDB:** stores document chunks, metadata and vectors for similarity search.
- **Semantic search:** retrieves passages with related meaning, even when wording differs.
- **Keyword search:** checks query-term overlap.
- **Hybrid retrieval:** combines semantic similarity and keyword overlap to rank results.
- **Metadata:** each result retains its source filename and chunk number.


