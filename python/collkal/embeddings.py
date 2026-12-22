"""Local text embedding utilities (TF-IDF + feature hashing + similarity helpers)."""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from .bm25 import DEFAULT_STOP_WORDS, tokenize

_WS_RE = re.compile(r"\s+")


def _hash_u32(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of vector (falls back to unit e_0 for zero vector)."""
    norm_sq = sum(float(x) * float(x) for x in vector)
    if norm_sq <= 1e-18:
        out = [0.0] * len(vector)
        if out:
            out[0] = 1.0
        return out
    inv = 1.0 / math.sqrt(norm_sq)
    return [float(x) * inv for x in vector]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    denom = na * nb
    return dot / denom if denom > 0.0 else 0.0


def hash_embed(
    text: str,
    dimension: int = 64,
    *,
    char_ngrams: tuple[int, int] = (3, 4),
    word_bigrams: bool = True,
    stop_words: frozenset[str] = DEFAULT_STOP_WORDS,
) -> list[float]:
    """Deterministic signed feature-hashing embedder with subword n-grams & bigrams."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    vec = [0.0] * dimension
    tokens = tokenize(text, stop_words=stop_words, stem=True)

    def add(feature: str, weight: float) -> None:
        h = _hash_u32(feature)
        idx = h % dimension
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    n_lo, n_hi = char_ngrams
    for i, tok in enumerate(tokens):
        add(f"w:{tok}", 2.5)
        for n in range(n_lo, n_hi + 1):
            if len(tok) >= n:
                for pos in range(len(tok) - n + 1):
                    add(f"c{n}:{tok[pos:pos + n]}", 0.45 / n)
        if word_bigrams and i + 1 < len(tokens):
            add(f"bg:{tok}_{tokens[i + 1]}", 1.25)

    return l2_normalize(vec)


def batch_hash_embed(texts: Iterable[str], dimension: int = 64) -> list[list[float]]:
    return [hash_embed(t, dimension) for t in texts]


@dataclass
class TFIDFStats:
    vocab_size: int
    documents_seen: int
    dimension: int


class TFIDFEmbedder:
    """Lightweight corpus-fitted TF-IDF embedder projected into fixed dimension via hashing."""

    def __init__(self, dimension: int = 128, *, min_df: int = 1, sublinear_tf: bool = True) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.min_df = max(1, min_df)
        self.sublinear_tf = sublinear_tf
        self._idf: dict[str, float] = {}
        self._doc_count: int = 0
        self.fitted = False

    def fit(self, corpus: Sequence[str]) -> "TFIDFEmbedder":
        df: Counter[str] = Counter()
        for doc in corpus:
            terms = set(tokenize(doc, stem=True))
            for term in terms:
                df[term] += 1
        n_docs = len(corpus)
        self._doc_count = n_docs
        self._idf = {
            term: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0
            for term, count in df.items()
            if count >= self.min_df
        }
        self.fitted = True
        return self

    def transform(self, text: str) -> list[float]:
        if not self.fitted:
            return hash_embed(text, self.dimension)
        tokens = tokenize(text, stem=True)
        counts = Counter(tokens)
        vec = [0.0] * self.dimension
        for term, tf in counts.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf_w = (1.0 + math.log(tf)) if self.sublinear_tf else float(tf)
            h = _hash_u32(f"tfidf:{term}")
            sign = 1.0 if ((h >> 17) & 1) == 0 else -1.0
            vec[h % self.dimension] += sign * tf_w * idf
        return l2_normalize(vec)

    def fit_transform(self, corpus: Sequence[str]) -> list[list[float]]:
        self.fit(corpus)
        return [self.transform(doc) for doc in corpus]

    def stats(self) -> TFIDFStats:
        return TFIDFStats(
            vocab_size=len(self._idf),
            documents_seen=self._doc_count,
            dimension=self.dimension,
        )


def normalize_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()
