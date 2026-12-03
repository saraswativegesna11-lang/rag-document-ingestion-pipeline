import shutil
from pathlib import Path

import numpy as np

from ragpipe.embeddings import HashingEmbedder
from ragpipe.index import LocalVectorIndex
from ragpipe.pipeline import build_prompt, evaluate, ingest, retrieve

DATA = Path(__file__).resolve().parents[1] / "data"


def test_embedder_is_deterministic_and_normalized():
    e = HashingEmbedder(256)
    a, b = e.embed(["meal allowance"]), e.embed(["meal allowance"])
    assert np.allclose(a, b)
    assert abs(np.linalg.norm(a[0]) - 1) < 1e-5


def test_retrieval_finds_right_document_with_citation():
    emb = HashingEmbedder()
    idx = LocalVectorIndex(emb.dim)
    ingest(str(DATA / "docs"), idx, emb)
    hits = retrieve("How long is raw landing data retained?", idx, emb)
    assert hits[0].chunk.doc_id == "data_access_standard.md"
    assert "13 months" in hits[0].chunk.text
    prompt = build_prompt("q", hits)
    assert "[1] (data_access_standard.md" in prompt


def test_incremental_ingest_only_reembeds_changes(tmp_path):
    docs = tmp_path / "docs"
    shutil.copytree(DATA / "docs", docs)
    emb = HashingEmbedder()
    idx = LocalVectorIndex(emb.dim)

    first = ingest(str(docs), idx, emb)
    assert first.added_docs == 3

    again = ingest(str(docs), idx, emb)
    assert again.unchanged_docs == 3 and again.chunks_embedded == 0

    (docs / "incident_runbook.md").write_text("# Runbook\n\nUpdated content only.")
    (docs / "travel_expense_policy.md").unlink()
    third = ingest(str(docs), idx, emb)
    assert (third.updated_docs, third.deleted_docs, third.unchanged_docs) == (1, 1, 1)
    assert {c.doc_id for c in idx.chunks} == {"incident_runbook.md", "data_access_standard.md"}
    assert len(idx.chunks) == idx.vectors.shape[0]


def test_index_roundtrip(tmp_path):
    emb = HashingEmbedder()
    idx = LocalVectorIndex(emb.dim)
    ingest(str(DATA / "docs"), idx, emb)
    idx.save(tmp_path / "ix")
    loaded = LocalVectorIndex.load(tmp_path / "ix")
    assert len(loaded) == len(idx) and loaded.doc_hashes == idx.doc_hashes


def test_eval_quality_gate():
    emb = HashingEmbedder()
    idx = LocalVectorIndex(emb.dim)
    ingest(str(DATA / "docs"), idx, emb)
    metrics = evaluate(str(DATA / "eval" / "questions.jsonl"), idx, emb, k=3)
    assert metrics["hit_rate@3"] >= 0.8
