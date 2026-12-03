"""Ingestion + retrieval orchestration and a small CLI.

    python -m ragpipe.pipeline ingest --docs data/docs --index index
    python -m ragpipe.pipeline query  --index index "How long is raw data retained?"
    python -m ragpipe.pipeline eval   --index index --questions data/eval/questions.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from ragpipe.chunking import chunk_document
from ragpipe.documents import load_directory
from ragpipe.embeddings import Embedder, HashingEmbedder
from ragpipe.index import LocalVectorIndex, SearchHit

log = logging.getLogger("ragpipe")


@dataclass
class IngestStats:
    added_docs: int = 0
    updated_docs: int = 0
    unchanged_docs: int = 0
    deleted_docs: int = 0
    chunks_embedded: int = 0


def ingest(docs_dir: str, index: LocalVectorIndex, embedder: Embedder, max_words: int = 120,
           overlap_words: int = 20) -> IngestStats:
    stats = IngestStats()
    docs = {d.doc_id: d for d in load_directory(docs_dir)}

    deleted = set(index.doc_hashes) - set(docs)
    if deleted:
        index.remove_documents(deleted)
        stats.deleted_docs = len(deleted)

    for doc_id, doc in docs.items():
        previous = index.doc_hashes.get(doc_id)
        if previous == doc.content_hash:
            stats.unchanged_docs += 1
            continue
        if previous is None:
            stats.added_docs += 1
        else:
            stats.updated_docs += 1
            index.remove_documents({doc_id})
        chunks = chunk_document(doc, max_words, overlap_words)
        if chunks:
            index.add(chunks, embedder.embed([c.embed_text for c in chunks]))
            stats.chunks_embedded += len(chunks)
        index.doc_hashes[doc_id] = doc.content_hash
    log.info("ingest: %s", stats)
    return stats


def retrieve(question: str, index: LocalVectorIndex, embedder: Embedder, k: int = 3,
             min_score: float = 0.05) -> list[SearchHit]:
    return index.search(embedder.embed([question])[0], k=k, min_score=min_score)


def build_prompt(question: str, hits: list[SearchHit]) -> str:
    """Grounded prompt with numbered sources, ready for any chat LLM endpoint."""
    context = "\n\n".join(
        f"[{i}] ({h.chunk.doc_id} - {h.chunk.section})\n{h.chunk.text}" for i, h in enumerate(hits, 1)
    )
    return (
        "Answer the question using only the sources below. Cite sources as [n]. "
        "If the sources do not contain the answer, say you don't know.\n\n"
        f"Sources:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def evaluate(questions_file: str, index: LocalVectorIndex, embedder: Embedder, k: int = 3) -> dict:
    """Retrieval quality on a labelled question set: hit rate@k and MRR."""
    rows = [json.loads(line) for line in Path(questions_file).read_text().splitlines() if line.strip()]
    hits_at_k, rr = 0, 0.0
    for r in rows:
        sources = [h.chunk.doc_id for h in retrieve(r["question"], index, embedder, k=k, min_score=0)]
        if r["expected_source"] in sources:
            hits_at_k += 1
            rr += 1 / (sources.index(r["expected_source"]) + 1)
    n = len(rows)
    return {"questions": n, f"hit_rate@{k}": round(hits_at_k / n, 3), "mrr": round(rr / n, 3)}


def main() -> None:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest")
    a.add_argument("--docs", default="data/docs")
    a.add_argument("--index", default="index")
    q = sub.add_parser("query")
    q.add_argument("--index", default="index")
    q.add_argument("question")
    e = sub.add_parser("eval")
    e.add_argument("--index", default="index")
    e.add_argument("--questions", default="data/eval/questions.jsonl")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    emb = HashingEmbedder()

    if args.cmd == "ingest":
        path = Path(args.index)
        idx = LocalVectorIndex.load(path) if (path / "manifest.json").exists() else LocalVectorIndex(emb.dim)
        print(ingest(args.docs, idx, emb))
        idx.save(path)
    elif args.cmd == "query":
        idx = LocalVectorIndex.load(args.index)
        hits = retrieve(args.question, idx, emb)
        for h in hits:
            print(f"{h.score:.3f}  {h.chunk.doc_id} > {h.chunk.section}: {h.chunk.text[:100]}...")
        print("\n--- prompt ---\n" + build_prompt(args.question, hits))
    else:
        print(json.dumps(evaluate(args.questions, LocalVectorIndex.load(args.index), emb), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
