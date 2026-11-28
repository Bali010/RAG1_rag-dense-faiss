# RAG Approach 1 — Dense Vector RAG (Sentence-Transformers + FAISS)

A complete, minimal **Retrieval-Augmented Generation** system built on **dense semantic retrieval**.
Documents are split into chunks, converted to embedding vectors, stored in a **FAISS** index, and the
chunks closest in meaning to the user's question are retrieved and passed to a language model that
writes a grounded answer.

> This is Repository 1 of 2 for the "Practical Implementation – RAG Systems" task.
> Repository 2 implements a different approach: **Hybrid RAG (BM25 + dense + RRF + cross-encoder re-ranking)**.

---

## 1. Approach

```
 ┌───────────┐   ┌──────────┐   ┌──────────────────┐   ┌─────────────┐
 │ Documents │──▶│ Chunking │──▶│ Embedding model  │──▶│ FAISS index │   (offline: `ingest`)
 │ (.txt/.md │   │ sentence │   │ all-MiniLM-L6-v2 │   │ IndexFlatIP │
 │  /.pdf)   │   │ window   │   │ 384-dim, L2-norm │   └──────┬──────┘
 └───────────┘   └──────────┘   └──────────────────┘          │
                                                              │ top-k by cosine
 ┌──────────┐   ┌──────────────────┐                          ▼
 │ Question │──▶│ Same embedding   │──────────────▶ retrieved chunks ──▶ prompt ──▶ LLM ──▶ answer
 └──────────┘   │ model            │                                                (online: `ask`)
                └──────────────────┘
```

| Stage | What happens | File |
|---|---|---|
| **Document processing** | Reads `.txt`, `.md`, `.pdf` files from `data/documents/` | `src/loader.py` |
| **Chunking** | Sentence-aware sliding window: ~100 words per chunk, 25-word overlap | `src/chunker.py` |
| **Indexing** | Each chunk → 384-d normalised vector → `faiss.IndexFlatIP` (inner product = cosine) | `src/indexer.py` |
| **Retrieval** | Question embedded with the same model; top-*k* nearest chunks returned with scores | `src/retriever.py` |
| **Generation** | Chunks + question placed in a prompt; answer produced by the chosen LLM back-end | `src/generator.py` |
| **Orchestration / CLI** | Glue code and command line | `src/pipeline.py`, `main.py` |

**Why dense retrieval?** Embeddings capture *meaning*, so a question like *"How can a model avoid memorising
its training set?"* can match a passage about *overfitting and regularisation* even though they share few
words. Its weakness is exact keywords/identifiers — which is what Repository 2 addresses.

### Document collection
`data/documents/` contains 6 short explanatory articles on AI topics (machine learning basics, neural networks,
Transformers/LLMs, RAG, embeddings & vector search, AI ethics). `data/eval_questions.json` holds 8 test questions
with the document that should answer each, used for the retrieval evaluation. You can drop in your own
`.txt` / `.md` / `.pdf` files and re-run `ingest`.

### Generator back-ends
| `--backend` | Model | Needs |
|---|---|---|
| `hf` *(default)* | `google/flan-t5-base` running locally | nothing (≈1 GB download on first run) |
| `anthropic` | Claude (default `claude-haiku-5-5`, override with `ANTHROPIC_MODEL`) | `ANTHROPIC_API_KEY` |
| `extractive` | none — returns the best retrieved passage | nothing; useful for quick offline tests |

---

## 2. Setup

Requires **Python 3.9+**.

```bash
git clone https://github.com/Bali010/rag-dense-faiss.git
cd rag-dense-faiss

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

**Dependencies** (`requirements.txt`): `sentence-transformers`, `faiss-cpu`, `transformers`, `torch`, `numpy`,
`sentencepiece`; optional `anthropic` (Claude back-end) and `pypdf` (PDF input).

Optional, for the Claude back-end:
```bash
export ANTHROPIC_API_KEY="sk-ant-..."      # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
```

---

## 3. How to run

```bash
# Step 1 - process, chunk, embed and index the documents (run once)
python main.py ingest

# Step 2 - ask a question (retrieves chunks, then generates an answer)
python main.py ask "What are the stages of a RAG pipeline?"

# Use Claude instead of the local model
python main.py ask "What is overfitting?" --backend anthropic

# Retrieve more chunks
python main.py ask "How does HNSW work?" --k 5

# Interactive chat
python main.py chat

# Retrieval quality on the 8 sample questions (Hit@k and MRR)
python main.py evaluate

# Full demo: retrieval + generation for every sample question
python main.py demo
```

### Example output (format)
```
Q: What are the stages of a RAG pipeline?
----------------------------------------------------------------------
  #1 score=0.7xx  [04_retrieval_augmented_generation.txt::1]  ...
  #2 score=0.5xx  [04_retrieval_augmented_generation.txt::0]  ...
  #3 score=0.4xx  [...]
----------------------------------------------------------------------
A: <answer generated from the retrieved chunks>
```
Each result shows the rank, cosine similarity score and chunk id, so you can see exactly *which* evidence the
answer was based on.

---

## 4. Project structure
```
rag-dense-faiss/
├── main.py                  # CLI: ingest | ask | chat | evaluate | demo
├── requirements.txt
├── data/
│   ├── documents/           # the document collection (6 .txt files)
│   └── eval_questions.json  # sample questions + expected source document
├── src/
│   ├── loader.py            # load documents
│   ├── chunker.py           # sentence-window chunking with overlap
│   ├── indexer.py           # embeddings + FAISS index (build/save/load)
│   ├── retriever.py         # top-k semantic search
│   ├── generator.py         # prompt building + LLM answer (hf / anthropic / extractive)
│   └── pipeline.py          # ingest() and DenseRAG class
└── index/                   # generated: faiss.index + chunks.json (git-ignored)
```

## 5. Tunable parameters
| Parameter | Where | Default | Effect |
|---|---|---|---|
| `--chunk-size` | `ingest` | 100 words | larger = more context per chunk, less precise matching |
| `--overlap` | `ingest` | 25 words | preserves meaning across chunk boundaries |
| `--k` | `ask/chat/demo` | 3 | number of chunks given to the generator |
| `HF_MODEL` env var | generator | `google/flan-t5-base` | e.g. `google/flan-t5-large` for better answers |

## 6. Limitations
* Dense retrieval can miss exact keywords, rare names and codes (see the Hybrid RAG repository).
* `IndexFlatIP` is an exact search — perfect for small collections; for millions of vectors switch to
  `IndexHNSWFlat` or `IndexIVFFlat`.
* `flan-t5-base` has a 512-token input limit and gives short answers; use the Claude back-end or a larger
  model for fluent, longer answers.
