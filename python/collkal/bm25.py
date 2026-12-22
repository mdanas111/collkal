"""Pure-Python Okapi BM25 inverted index and Reciprocal Rank Fusion (RRF).

Provides zero-dependency lexical search with stopword removal, lightweight
suffix normalization, multi-field document weighting, snippet highlighting,
and RRF fusion with dense vector rankings.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

DEFAULT_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
        "does", "for", "from", "had", "has", "have", "how", "if", "in", "into",
        "is", "it", "its", "may", "no", "not", "of", "on", "or", "our", "out",
        "should", "so", "such", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "this", "to", "up", "use", "used", "using",
        "was", "were", "what", "when", "where", "which", "while", "who", "why",
        "will", "with", "would", "you", "your",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*", re.IGNORECASE)
_SUFFIXES = ("ization", "ational", "fulness", "ousness", "iveness", "ements", "ation", "ment", "ness", "ing", "ies", "ied", "ers", "est", "ion", "ize", "ise", "ful", "ous", "ive", "able", "ible", "ed", "er", "es", "ly", "s")


def stem_token(token: str) -> str:
    """Apply lightweight deterministic suffix stripping for recall."""
    if len(token) <= 4 or token.isdigit():
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return token[: -len(suffix)] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(
    text: str,
    *,
    stop_words: frozenset[str] = DEFAULT_STOP_WORDS,
    stem: bool = True,
    min_length: int = 2,
) -> list[str]:
    """Tokenize free text into normalized lowercase terms."""
    out: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        raw = match.group(0).strip("_-")
        if len(raw) < min_length or raw in stop_words:
            continue
        term = stem_token(raw) if stem else raw
        if len(term) >= min_length and term not in stop_words:
            out.append(term)
    return out


def extract_document_text(
    payload: Mapping[str, Any] | None,
    *,
    fields: Iterable[str] | None = None,
) -> str:
    """Flatten string/list metadata payload fields into searchable text."""
    if not payload:
        return ""
    keys = list(fields) if fields is not None else sorted(payload.keys())
    parts: list[str] = []
    for key in keys:
        value = payload.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, (str, int, float)):
                    parts.append(str(item))
        elif isinstance(value, (int, float)):
            parts.append(str(value))
    return " ".join(parts)


@dataclass
class BM25Hit:
    id: str
    score: float
    matched_terms: list[str] = field(default_factory=list)
    snippet: str = ""


@dataclass
class FusionHit:
    id: str
    rrf_score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None
    vector_distance: float | None = None
    bm25_score: float | None = None


class BM25Index:
    """In-memory Okapi BM25 inverted index with incremental add/remove/update."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5,
        stem: bool = True,
        stop_words: frozenset[str] = DEFAULT_STOP_WORDS,
        field_weights: Mapping[str, float] | None = None,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.stem = stem
        self.stop_words = stop_words
        self.field_weights: dict[str, float] = dict(field_weights or {"title": 2.2, "tags": 1.6})

        self._postings: dict[str, dict[str, float]] = {}
        self._doc_lengths: dict[str, float] = {}
        self._doc_raw_text: dict[str, str] = {}
        self._total_length: float = 0.0

    def __len__(self) -> int:
        return len(self._doc_lengths)

    @property
    def avg_doc_length(self) -> float:
        return self._total_length / len(self._doc_lengths) if self._doc_lengths else 0.0

    def vocab_size(self) -> int:
        return len(self._postings)

    def clear(self) -> None:
        self._postings.clear()
        self._doc_lengths.clear()
        self._doc_raw_text.clear()
        self._total_length = 0.0

    def _compute_weighted_tf(
        self,
        text_or_payload: str | Mapping[str, Any],
    ) -> tuple[dict[str, float], float, str]:
        tf: dict[str, float] = {}
        if isinstance(text_or_payload, str):
            tokens = tokenize(text_or_payload, stop_words=self.stop_words, stem=self.stem)
            for tok in tokens:
                tf[tok] = tf.get(tok, 0.0) + 1.0
            return tf, float(len(tokens)), text_or_payload

        total_weight = 0.0
        snippets: list[str] = []
        for key, value in text_or_payload.items():
            if value is None:
                continue 
            field_text = (
                " ".join(str(x) for x in value)
                if isinstance(value, (list, tuple))
                else str(value)
            )
            if not field_text.strip():
                continue
            snippets.append(field_text)
            weight = float(self.field_weights.get(key, 1.0))
            tokens = tokenize(field_text, stop_words=self.stop_words, stem=self.stem)
            for tok in tokens:
                tf[tok] = tf.get(tok, 0.0) + weight
            total_weight += weight * len(tokens)
        return tf, total_weight, " | ".join(snippets)

    def index_document(self, doc_id: str, content: str | Mapping[str, Any]) -> None:
        """Add or replace a document in the inverted index."""
        if doc_id in self._doc_lengths:
            self.remove_document(doc_id)
        tf, doc_len, raw_text = self._compute_weighted_tf(content)
        self._doc_lengths[doc_id] = doc_len
        self._doc_raw_text[doc_id] = raw_text
        self._total_length += doc_len
        for term, freq in tf.items():
            bucket = self._postings.setdefault(term, {})
            bucket[doc_id] = freq

    def remove_document(self, doc_id: str) -> bool:
        """Delete a document from the inverted index."""
        doc_len = self._doc_lengths.pop(doc_id, None)
        if doc_len is None:
            return False
        self._total_length = max(0.0, self._total_length - doc_len)
        self._doc_raw_text.pop(doc_id, None)
        empty_terms: list[str] = []
        for term, postings in self._postings.items():
            postings.pop(doc_id, None)
            if not postings:
                empty_terms.append(term)
        for term in empty_terms:
            del self._postings[term]
        return True

    def _idf(self, term: str) -> float:
        n_docs = len(self._doc_lengths)
        df = len(self._postings.get(term, ()))
        if n_docs == 0 or df == 0:
            return 0.0
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def _build_snippet(self, doc_id: str, raw_terms: list[str], window: int = 160) -> str:
        raw = self._doc_raw_text.get(doc_id, "")
        if not raw:
            return ""
        if len(raw) <= window:
            return raw
        lowered = raw.lower()
        pos = -1
        for term in raw_terms:
            idx = lowered.find(term.lower())
            if idx != -1:
                pos = idx
                break
        if pos == -1:
            return raw[:window].rstrip() + "..."
        start = max(0, pos - window // 3)
        end = min(len(raw), start + window)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(raw) else ""
        return f"{prefix}{raw[start:end].strip()}{suffix}"

    def search(
        self,
        query: str,
        *,
        k: int = 10,
        min_score: float = 0.0,
        include_snippet: bool = True,
    ) -> list[BM25Hit]:
        """Rank documents against a lexical query using Okapi BM25+."""
        if k <= 0 or not self._doc_lengths:
            return []
        raw_terms = [
            m.group(0).strip("_-")
            for m in _TOKEN_RE.finditer(query.lower())
            if len(m.group(0).strip("_-")) >= 2
        ]
        terms = tokenize(query, stop_words=self.stop_words, stem=self.stem)
        if not terms:
            return []

        unique_terms = list(dict.fromkeys(terms))
        avg_dl = self.avg_doc_length or 1.0
        scores: dict[str, float] = {}
        matched: dict[str, list[str]] = {}

        for term in unique_terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for doc_id, tf in postings.items():
                dl = self._doc_lengths[doc_id]
                norm = 1.0 - self.b + self.b * (dl / avg_dl)
                denom = tf + self.k1 * norm
                contrib = idf * (((tf * (self.k1 + 1.0)) / denom) + self.delta)
                scores[doc_id] = scores.get(doc_id, 0.0) + contrib
                matched.setdefault(doc_id, []).append(term)

        hits = [
            BM25Hit(
                id=doc_id,
                score=score,
                matched_terms=matched.get(doc_id, []),
                snippet=self._build_snippet(doc_id, raw_terms) if include_snippet else "",
            )
            for doc_id, score in scores.items()
            if score > min_score
        ]
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits[:k]

    def stats(self) -> dict[str, Any]:
        return {
            "documents": len(self._doc_lengths),
            "vocabulary": len(self._postings),
            "avgDocLength": round(self.avg_doc_length, 3),
            "k1": self.k1,
            "b": self.b,
            "delta": self.delta,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "delta": self.delta,
            "stem": self.stem,
            "fieldWeights": self.field_weights,
            "docLengths": self._doc_lengths,
            "docRawText": self._doc_raw_text,
            "postings": self._postings,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BM25Index":
        idx = cls(
            k1=float(data.get("k1", 1.5)),
            b=float(data.get("b", 0.75)),
            delta=float(data.get("delta", 0.5)),
            stem=bool(data.get("stem", True)),
            field_weights=data.get("fieldWeights"),
        )
        idx._doc_lengths = {str(k): float(v) for k, v in (data.get("docLengths") or {}).items()}
        idx._doc_raw_text = {str(k): str(v) for k, v in (data.get("docRawText") or {}).items()}
        idx._postings = {
            str(term): {str(doc_id): float(tf) for doc_id, tf in postings.items()}
            for term, postings in (data.get("postings") or {}).items()
        }
        idx._total_length = sum(idx._doc_lengths.values())
        return idx


def reciprocal_rank_fusion(
    vector_results: Iterable[tuple[str, float]],
    bm25_results: Iterable[tuple[str, float]],
    *,
    vector_weight: float = 0.65,
    bm25_weight: float = 0.35,
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[FusionHit]:
    """Combine dense vector rankings (distance ascending) and BM25 rankings (score descending)."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    by_id: dict[str, FusionHit] = {}

    for rank, (doc_id, dist) in enumerate(vector_results, start=1):
        hit = by_id.setdefault(doc_id, FusionHit(id=doc_id, rrf_score=0.0))
        hit.vector_rank = rank
        hit.vector_distance = float(dist)
        hit.rrf_score += vector_weight / (rrf_k + rank)

    for rank, (doc_id, score) in enumerate(bm25_results, start=1):
        hit = by_id.setdefault(doc_id, FusionHit(id=doc_id, rrf_score=0.0))
        hit.bm25_rank = rank
        hit.bm25_score = float(score)
        hit.rrf_score += bm25_weight / (rrf_k + rank)

    fused = list(by_id.values())
    fused.sort(key=lambda h: (-h.rrf_score, h.vector_distance if h.vector_distance is not None else float("inf"), h.id))
    return fused[:top_k]


def rank_bm25(
    documents: Mapping[str, Mapping[str, Any]],
    query: str,
    *,
    k: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[BM25Hit]:
    """Convenience one-shot Okapi BM25 ranking over a mapping of id -> payload."""
    index = BM25Index(k1=k1, b=b)
    for doc_id, payload in documents.items():
        index.index_document(doc_id, payload)
    return index.search(query, k=k)
