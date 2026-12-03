from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".txt"}


@dataclass(frozen=True)
class Document:
    doc_id: str          # file name, stable across runs
    text: str
    content_hash: str    # drives incremental re-indexing


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_directory(path: str | Path) -> list[Document]:
    docs = []
    for f in sorted(Path(path).rglob("*")):
        if f.suffix.lower() in SUPPORTED and f.is_file():
            text = normalize(f.read_text(encoding="utf-8"))
            docs.append(Document(f.name, text, hashlib.sha256(text.encode()).hexdigest()))
    return docs
