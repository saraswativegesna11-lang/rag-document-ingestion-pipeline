"""Heading-aware chunking with overlap.

Markdown is first split by headings so a chunk never mixes two sections, then
long sections are split on sentence boundaries into windows of ~``max_words``
with ``overlap_words`` carried over. Each chunk keeps its heading path, which
is prepended at embed time (better retrieval) and shown in citations.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from ragpipe.documents import Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    position: int

    @property
    def embed_text(self) -> str:
        return f"{self.section}\n{self.text}" if self.section else self.text


def _sections(text: str) -> list[tuple[str, str]]:
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [("", text)]
    out, path = [], {}
    pre = text[: matches[0].start()].strip()
    if pre:
        out.append(("", pre))
    for i, m in enumerate(matches):
        level, title = len(m.group(1)), m.group(2).strip()
        path = {k: v for k, v in path.items() if k < level}
        path[level] = title
        body = text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)].strip()
        if body:
            out.append((" > ".join(path[k] for k in sorted(path)), body))
    return out


def chunk_document(doc: Document, max_words: int = 120, overlap_words: int = 20) -> list[Chunk]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")
    chunks: list[Chunk] = []
    for section, body in _sections(doc.text):
        sentences = [s for s in _SENTENCE.split(body) if s.strip()]
        window: list[str] = []
        for sent in sentences:
            words = sent.split()
            if window and len(window) + len(words) > max_words:
                chunks.append(_make(doc, section, window, len(chunks)))
                window = window[-overlap_words:] if overlap_words else []
            window.extend(words)
        if window:
            chunks.append(_make(doc, section, window, len(chunks)))
    return chunks


def _make(doc: Document, section: str, words: list[str], pos: int) -> Chunk:
    text = " ".join(words)
    cid = hashlib.sha1(f"{doc.doc_id}|{pos}|{text}".encode()).hexdigest()[:16]
    return Chunk(cid, doc.doc_id, section, text, pos)
