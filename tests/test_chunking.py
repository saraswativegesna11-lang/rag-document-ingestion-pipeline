from ragpipe.chunking import chunk_document
from ragpipe.documents import Document, normalize


def _doc(text: str) -> Document:
    return Document("d.md", normalize(text), "h")


def test_chunks_respect_headings_and_keep_section_path():
    doc = _doc("# Policy\n\nIntro line.\n\n## Meals\n\nMeal text here.\n\n## Travel\n\nTravel text here.")
    chunks = chunk_document(doc)
    assert [c.section for c in chunks] == ["Policy", "Policy > Meals", "Policy > Travel"]
    assert all("Travel" not in c.text for c in chunks if c.section.endswith("Meals"))


def test_long_section_split_with_overlap():
    sentences = " ".join(f"Sentence number {i} has five words." for i in range(60))
    chunks = chunk_document(_doc(f"# S\n\n{sentences}"), max_words=50, overlap_words=10)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 60 for c in chunks)
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]  # overlap carried over


def test_chunk_ids_are_stable():
    d = _doc("# A\n\nSame text.")
    assert [c.chunk_id for c in chunk_document(d)] == [c.chunk_id for c in chunk_document(d)]


def test_invalid_overlap_rejected():
    import pytest

    with pytest.raises(ValueError):
        chunk_document(_doc("x"), max_words=10, overlap_words=10)
