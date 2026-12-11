from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .util import tokenize

Embedder = Callable[[Sequence[str]], list[list[float]]]

STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "ini", "itu", "apa", "berapa",
    "bagaimana", "gimana", "kalau", "jika", "saya", "aku", "kita", "kami", "kak", "ya", "dong",
    "tolong", "mohon", "bisa", "adalah", "ada", "atau", "juga", "sudah", "belum", "masih", "nya",
    "per", "the", "a", "an", "is", "are", "of", "to", "in", "what", "how",
}


def _terms(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def _split_chunks(title: str, body: str, target: int = 5000) -> list[str]:
    """Paragraph-aware chunking; keeps each chunk readable as a citation."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paras:
        if buf and len(buf) + len(para) > target:
            chunks.append(buf.strip())
            buf = para
        else:
            buf = f"{buf}\n\n{para}".strip()
    if buf:
        chunks.append(buf.strip())
    return chunks or [title]


@dataclass
class Chunk:
    id: str
    title: str
    dept: str
    text: str
    score: float = 0.0
    raw: float = 0.0
    coverage: float = 0.0
    unknown: float = 0.0
    source: str = "lexical"


@dataclass
class KnowledgeBase:
    chunks: list[Chunk] = field(default_factory=list)
    df: Counter = field(default_factory=Counter)
    avg_len: float = 0.0
    vocab: set[str] = field(default_factory=set)
    vectors: list[list[float]] = field(default_factory=list)
    embedder: Embedder | None = None

    def __post_init__(self) -> None:
        for c in self.chunks:
            c.tokens = _terms(f"{self._title_tokens(c)} {self._title_tokens(c)} {c.text}")  # type: ignore[attr-defined]
            c.len = len(c.tokens)  # type: ignore[attr-defined]
        for c in self.chunks:
            for t in set(c.tokens):  # type: ignore[attr-defined]
                self.df[t] += 1
        self.vocab = set(self.df)
        self.avg_len = sum(c.len for c in self.chunks) / max(len(self.chunks), 1)  # type: ignore[attr-defined]
        if self.embedder:
            texts = [f"{c.title}. {c.text}" for c in self.chunks]
            self.vectors = self.embedder(texts)

    @staticmethod
    def _title_tokens(c: Chunk) -> str:
        return c.title.replace("-", " ")

    def _bm25(self, terms: list[str]) -> list[float]:
        n = len(self.chunks) or 1
        k1, b = 1.5, 0.75
        scores = []
        for c in self.chunks:
            tf = Counter(c.tokens)  # type: ignore[attr-defined]
            s = 0.0
            for t in terms:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                denom = tf[t] + k1 * (1 - b + b * c.len / max(self.avg_len, 1e-6))  # type: ignore[attr-defined]
                s += idf * tf[t] * (k1 + 1) / denom
            scores.append(s)
        return scores

    def search(self, query: str, dept: str | None = None, top_k: int = 3) -> list[Chunk]:
        terms = _terms(query)
        unique = list(dict.fromkeys(terms))
        lexical = self._bm25(terms) if terms else [0.0] * len(self.chunks)
        semantic: list[float] = []
        if self.embedder and self.vectors:
            qv = self.embedder([query])[0]
            semantic = [_cosine(qv, v) for v in self.vectors]
        best = max(lexical) or 1.0
        results: list[Chunk] = []
        for i, c in enumerate(self.chunks):
            if dept and c.dept != dept:
                continue
            coverage = _coverage(unique, c.tokens)  # type: ignore[attr-defined]
            unknown = _unknown(unique, self.vocab)
            score = lexical[i] / best
            source = "lexical"
            if semantic:
                score = 0.6 * score + 0.4 * max(semantic[i], 0.0)
                source = "hybrid"
            if score <= 0 and coverage == 0:
                continue
            results.append(Chunk(c.id, c.title, c.dept, c.text, round(score, 4), round(lexical[i], 4), coverage, unknown, source))
        results.sort(key=lambda x: (x.score, x.coverage), reverse=True)
        return results[:top_k]


def _hit(term: str, tokens: set[str]) -> bool:
    if term in tokens:
        return True
    if len(term) < 4:
        return False
    return any(
        len(w) >= 4 and (w.startswith(term) or term.startswith(w) or term in w)
        for w in tokens
    )


def _coverage(terms: list[str], tokens: list[str]) -> float:
    if not terms:
        return 0.0
    token_set = set(tokens)
    return round(sum(1 for t in terms if _hit(t, token_set)) / len(terms), 4)


MONEY_WORDS = {"juta", "ribu", "rbu", "miliar", "milyar", "rb"}


def _unknown(terms: list[str], vocab: set[str]) -> float:
    """Share of query words that appear nowhere in the corpus: out-of-domain signal."""
    content = [t for t in terms if not t.isdigit() and t not in MONEY_WORDS]
    if not content:
        return 0.0
    return round(sum(1 for t in content if not _hit(t, vocab)) / len(content), 4)


def terms(text: str) -> list[str]:
    return _terms(text)


def coverage(query: str, text: str) -> float:
    return _coverage(list(dict.fromkeys(_terms(query))), tokenize(text))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def load(conn: sqlite3.Connection, embedder: Embedder | None = None) -> KnowledgeBase:
    chunks: list[Chunk] = []
    for row in conn.execute("SELECT id, dept, title, body FROM knowledge ORDER BY id"):
        for i, text in enumerate(_split_chunks(row["title"], row["body"])):
            chunks.append(Chunk(f"{row['id']}#{i}", row["title"], row["dept"], text))
    return KnowledgeBase(chunks, embedder=embedder)
