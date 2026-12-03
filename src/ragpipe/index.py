"""Vector index with incremental upserts.

``LocalVectorIndex`` stores vectors (NumPy) and chunk metadata (JSONL) on disk
and does exact cosine search. It tracks each document's content hash so a
re-ingest only re-embeds changed documents and removes chunks of deleted ones,
which is the same contract as a Databricks Vector Search Delta Sync index
backed by a Delta table with Change Data Feed (see databricks/vector_search_setup.py).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ragpipe.chunking import Chunk


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


class LocalVectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.doc_hashes: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self.chunks)

    def remove_documents(self, doc_ids: set[str]) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id not in doc_ids]
        removed = len(self.chunks) - len(keep)
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, self.dim), dtype=np.float32)
        for d in doc_ids:
            self.doc_hashes.pop(d, None)
        return removed

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if vectors.shape != (len(chunks), self.dim):
            raise ValueError(f"expected vectors of shape {(len(chunks), self.dim)}, got {vectors.shape}")
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])

    def search(self, query_vec: np.ndarray, k: int = 3, min_score: float = 0.0) -> list[SearchHit]:
        if not self.chunks:
            return []
        scores = self.vectors @ query_vec.reshape(-1)
        top = np.argsort(-scores)[:k]
        return [SearchHit(self.chunks[i], float(scores[i])) for i in top if scores[i] >= min_score]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.save(p / "vectors.npy", self.vectors)
        with (p / "chunks.jsonl").open("w") as fh:
            for c in self.chunks:
                fh.write(json.dumps(asdict(c)) + "\n")
        (p / "manifest.json").write_text(json.dumps({"dim": self.dim, "doc_hashes": self.doc_hashes}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> LocalVectorIndex:
        p = Path(path)
        manifest = json.loads((p / "manifest.json").read_text())
        idx = cls(manifest["dim"])
        idx.doc_hashes = manifest["doc_hashes"]
        idx.vectors = np.load(p / "vectors.npy")
        idx.chunks = [Chunk(**json.loads(line)) for line in (p / "chunks.jsonl").read_text().splitlines()]
        return idx
