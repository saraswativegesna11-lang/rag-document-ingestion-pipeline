# RAG Document Ingestion Pipeline (chunking · embeddings · vector search · evaluation)

![CI](https://github.com/saraswativegesna11-lang/rag-document-ingestion-pipeline/actions/workflows/ci.yml/badge.svg)

The data-engineering side of Retrieval-Augmented Generation: load documents, split them into heading-aware chunks, embed them, keep a vector index **incrementally** in sync with the source folder, retrieve with citations, and **measure retrieval quality** in CI. A Databricks notebook shows the same chunks served by **Mosaic AI Vector Search** (Delta Sync index).

> **Representative portfolio project.** Written from scratch. The sample documents describe a fictional company ("Northwind Analytics") and were written for this demo. No employer or client documents, code or data are included.

## Business problem

Answers from a GenAI assistant can only be as good as the context it retrieves. In practice most RAG quality problems are data problems:

- chunks that cut across sections, so retrieval returns half-relevant text
- stale indexes: documents change, but old chunks are still served
- no measurement, so nobody can tell whether a chunking or embedding change made retrieval better or worse

## Architecture

```mermaid
flowchart LR
    D[Documents<br/>.md / .txt] --> L[load + normalize<br/>content hash]
    L --> CH{hash changed?}
    CH -- no --> SKIP[skip]
    CH -- yes / new --> C[heading-aware chunking<br/>sentence windows + overlap]
    C --> E[Embedder<br/>Hashing / SentenceTransformer / Databricks endpoint]
    E --> I[(Vector index<br/>vectors + chunk metadata + doc hashes)]
    L -- deleted docs --> RM[remove stale chunks] --> I
    Q[Question] --> QE[embed] --> S[top-k cosine search] --> P[grounded prompt<br/>with numbered citations]
    I --> S
    EV[eval set<br/>questions.jsonl] --> M[hit-rate@k, MRR<br/>CI quality gate]
    I --> M
```

| Component | Notes |
|---|---|
| `documents.py` | Normalizes whitespace and computes a SHA-256 content hash per document |
| `chunking.py` | Splits by Markdown headings first, then sentence windows (`max_words`, `overlap_words`). Keeps the section path, which is used in embeddings and citations. Chunk IDs are stable. |
| `embeddings.py` | One `Embedder` interface. The default `HashingEmbedder` is deterministic and offline, so CI is reproducible. You can swap in Sentence-Transformers or a Databricks Model Serving embedding endpoint (credentials come from the environment). |
| `index.py` | Local vector index with add / remove-by-document / search / save / load. It tracks document hashes, the same contract as a Delta Sync index on a CDF-enabled Delta table. |
| `pipeline.py` | `ingest` (incremental), `retrieve`, `build_prompt` (citations, "say you don't know" instruction), `evaluate` (hit-rate@k, MRR) |
| `databricks/vector_search_setup.py` | Reference notebook: chunks → Delta table (CDF on) → Vector Search endpoint + Delta Sync index with managed embeddings → `similarity_search` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export PYTHONPATH=src
python -m ragpipe.pipeline ingest --docs data/docs --index index
python -m ragpipe.pipeline query  --index index "How long is raw landing data retained?"
python -m ragpipe.pipeline eval   --index index
```

Sample output:

```text
0.418  data_access_standard.md > ... > Retention: Raw landing data is retained for 13 months. ...
0.110  data_access_standard.md > ... > Data classification: ...
{"questions": 10, "hit_rate@3": 1.0, "mrr": 1.0}
```

The evaluation set is small (10 questions, 3 documents, scored at document level). It's there as a regression gate, not as a benchmark. CI fails if hit-rate@3 drops below 0.8.

## Tests

`pytest -v` covers: heading boundaries and section paths, overlap between windows, stable chunk IDs, deterministic normalized embeddings, retrieval with citations, **incremental ingest** (unchanged docs aren't re-embedded, updated docs are replaced, deleted docs' chunks are removed), index save/load, and the quality gate.

## Security and responsible-AI notes

- No API keys in code or config. The Databricks embedder reads `DATABRICKS_HOST` / `DATABRICKS_TOKEN` from the environment (or a CLI profile).
- The prompt tells the model to answer only from the cited sources and to say when it doesn't know.
- For real documents, apply access controls at retrieval time (for example, filter by the user's groups) and mask restricted fields before indexing.

## Limitations and next steps

- Exact (brute-force) search is fine for thousands of chunks. Use Vector Search or an ANN index beyond that.
- Add PDF/HTML loaders and table-aware chunking.
- Add answer-level evaluation (groundedness, citation accuracy) with an LLM judge, alongside the retrieval metrics.
- Hybrid search (BM25 + vectors) and re-ranking.

## License

MIT
