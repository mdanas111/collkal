"""Local text analysis, near-duplicate detection, and keyword extraction.

Zero-dependency utilities complementing Collkal's local embeddings and BM25:
tokenization, TF-IDF corpus stats, PMI bigram collocations, MinHash signatures,
64-bit SimHash fingerprints, Jaccard similarity, and readability metrics.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*", re.IGNORECASE)
SENTENCE_RE = re.compile(r"[.!?]+(?:\s+|$)")
VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)

DEFAULT_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "our",
        "that", "the", "their", "then", "there", "these", "this", "to", "was",
        "were", "will", "with", "you", "your",
    }
)


def tokenize(
    text: str,
    *,
    lowercase: bool = True,
    remove_stopwords: bool = False,
    min_len: int = 1,
    stopwords: frozenset[str] = DEFAULT_STOPWORDS,
) -> list[str]:
    """Extract normalized alphanumeric tokens from ``text``."""
    raw = TOKEN_RE.findall(text.lower() if lowercase else text)
    out: list[str] = []
    for tok in raw:
        if len(tok) < min_len:
            continue
        if remove_stopwords and tok.lower() in stopwords:
            continue
        out.append(tok)
    return out


def ngrams(tokens: Sequence[str], n: int = 2) -> list[tuple[str, ...]]:
    """Build contiguous token n-grams."""
    if n <= 0:
        raise ValueError("n must be positive")
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def char_shingles(text: str, k: int = 5) -> set[str]:
    """Return normalized overlapping character k-shingles for deduplication."""
    if k <= 0:
        raise ValueError("k must be positive")
    normalized = " ".join(text.lower().split())
    if not normalized:
        return set()
    if len(normalized) <= k:
        return {normalized}
    return {normalized[i : i + k] for i in range(len(normalized) - k + 1)}


def jaccard_similarity(a: set[str] | frozenset[str], b: set[str] | frozenset[str]) -> float:
    """Compute exact Jaccard similarity between two token/shingle sets."""
    if not a and not b:
        return 1.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


class MinHash:
    """Compact MinHash signature generator using seeded BLAKE2b permutations."""

    def __init__(self, num_perm: int = 64, seed: int = 17) -> None:
        if num_perm <= 0:
            raise ValueError("num_perm must be positive")
        self._num_perm = num_perm
        self._seeds = [
            int.from_bytes(
                hashlib.blake2b(f"{seed}:{i}".encode("ascii"), digest_size=8).digest(),
                "big",
            )
            for i in range(num_perm)
        ]

    @property
    def num_perm(self) -> int:
        return self._num_perm

    def signature(self, items: Iterable[str]) -> tuple[int, ...]:
        """Compute a MinHash signature tuple for a set/stream of strings."""
        unique = list(dict.fromkeys(items))
        if not unique:
            return tuple([0xFFFFFFFFFFFFFFFF] * self._num_perm)
        hashes = [
            int.from_bytes(hashlib.blake2b(item.encode("utf-8"), digest_size=8).digest(), "big")
            for item in unique
        ]
        mask = 0xFFFFFFFFFFFFFFFF
        sig: list[int] = []
        for s in self._seeds:
            min_val = min(((h * 0x9E3779B97F4A7C15 + s) & mask) for h in hashes)
            sig.append(min_val)
        return tuple(sig)

    @staticmethod
    def estimate_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
        """Estimate Jaccard similarity from two equal-length MinHash signatures."""
        if len(sig_a) != len(sig_b):
            raise ValueError("MinHash signatures must have equal length")
        if not sig_a:
            return 1.0
        matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
        return matches / len(sig_a)


def simhash64(text: str, *, weighted: bool = True) -> int:
    """Compute a 64-bit Charikar SimHash fingerprint for near-duplicate checks."""
    tokens = tokenize(text, remove_stopwords=True, min_len=2)
    if not tokens:
        return 0
    weights = Counter(tokens) if weighted else {tok: 1 for tok in set(tokens)}
    acc = [0] * 64
    for tok, w in weights.items():
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            if (h >> bit) & 1:
                acc[bit] += w
            else:
                acc[bit] -= w
    fingerprint = 0
    for bit, total in enumerate(acc):
        if total >= 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance64(a: int, b: int) -> int:
    """Count differing bits between two 64-bit integers."""
    return ((a ^ b) & 0xFFFFFFFFFFFFFFFF).bit_count()


def find_near_duplicates(
    documents: Sequence[tuple[str, str]],
    *,
    max_hamming: int = 12,
) -> list[tuple[str, str, int]]:
    """Return ``(id_a, id_b, hamming_dist)`` pairs within ``max_hamming`` bits."""
    fps = [(doc_id, simhash64(text)) for doc_id, text in documents]
    pairs: list[tuple[str, str, int]] = []
    for i in range(len(fps)):
        id_a, fp_a = fps[i]
        for j in range(i + 1, len(fps)):
            id_b, fp_b = fps[j]
            dist = hamming_distance64(fp_a, fp_b)
            if dist <= max_hamming:
                pairs.append((id_a, id_b, dist))
    pairs.sort(key=lambda item: item[2])
    return pairs


@dataclass(frozen=True)
class Collocation:
    """Bigram scored by Pointwise Mutual Information (PMI)."""

    bigram: tuple[str, str]
    count: int
    pmi: float


class CorpusAnalyzer:
    """TF-IDF vocabulary statistics, keyword extraction, and PMI collocations."""

    def __init__(self, documents: Sequence[str] = ()) -> None:
        self._num_docs = 0
        self._df: Counter[str] = Counter()
        self._tf: Counter[str] = Counter()
        self._bigrams: Counter[tuple[str, str]] = Counter()
        self._total_tokens = 0
        self._total_bigrams = 0
        for doc in documents:
            self.add_document(doc)

    @property
    def num_docs(self) -> int:
        return self._num_docs

    @property
    def vocab_size(self) -> int:
        return len(self._df)

    def add_document(self, text: str) -> None:
        """Update corpus frequencies with a new document."""
        tokens = tokenize(text, remove_stopwords=True, min_len=2)
        self._num_docs += 1
        self._total_tokens += len(tokens)
        self._tf.update(tokens)
        for tok in set(tokens):
            self._df[tok] += 1
        bgs = [(a, b) for a, b in ngrams(tokens, 2)]
        self._bigrams.update(bgs)
        self._total_bigrams += len(bgs)

    def idf(self, term: str) -> float:
        """Smoothed inverse document frequency."""
        df = self._df.get(term, 0)
        return math.log((1.0 + self._num_docs) / (1.0 + df)) + 1.0

    def extract_keywords(self, text: str, top_k: int = 8) -> list[tuple[str, float]]:
        """Rank salient terms in ``text`` by TF-IDF against the analyzed corpus."""
        if top_k <= 0:
            return []
        tokens = tokenize(text, remove_stopwords=True, min_len=2)
        if not tokens:
            return []
        counts = Counter(tokens)
        denom = float(len(tokens))
        scored = [
            (term, (freq / denom) * self.idf(term))
            for term, freq in counts.items()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]

    def top_collocations(self, min_count: int = 2, top_k: int = 10) -> list[Collocation]:
        """Return top bigrams ranked by Pointwise Mutual Information."""
        if self._total_tokens == 0 or self._total_bigrams == 0 or top_k <= 0:
            return []
        results: list[Collocation] = []
        for (a, b), count in self._bigrams.items():
            if count < min_count:
                continue
            p_ab = count / self._total_bigrams
            p_a = self._tf[a] / self._total_tokens
            p_b = self._tf[b] / self._total_tokens
            if p_a > 0.0 and p_b > 0.0:
                pmi = math.log2(p_ab / (p_a * p_b))
                results.append(Collocation(bigram=(a, b), count=count, pmi=pmi))
        results.sort(key=lambda c: (-c.pmi, -c.count, c.bigram))
        return results[:top_k]


def estimate_syllables(word: str) -> int:
    """Heuristic English syllable count used for readability metrics."""
    clean = re.sub(r"[^a-z]", "", word.lower())
    if not clean:
        return 0
    if len(clean) <= 3:
        return 1
    groups = VOWEL_GROUP_RE.findall(clean)
    count = len(groups)
    if clean.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def readability_report(text: str) -> dict[str, float]:
    """Compute basic readability indicators for a chunk of prose."""
    words = re.findall(r"[A-Za-z0-9']+", text)
    if not words:
        return {
            "words": 0.0,
            "sentences": 0.0,
            "avg_sentence_len": 0.0,
            "avg_syllables_per_word": 0.0,
            "flesch_reading_ease": 0.0,
            "lexical_diversity": 0.0,
        }
    sentences = max(1, len([s for s in SENTENCE_RE.split(text.strip()) if s.strip()]))
    syllables = sum(estimate_syllables(w) for w in words)
    asl = len(words) / sentences
    asw = syllables / len(words)
    flesch = 206.835 - 1.015 * asl - 84.6 * asw
    unique_words = len({w.lower() for w in words})
    return {
        "words": float(len(words)),
        "sentences": float(sentences),
        "avg_sentence_len": round(asl, 3),
        "avg_syllables_per_word": round(asw, 3),
        "flesch_reading_ease": round(flesch, 3),
        "lexical_diversity": round(unique_words / len(words), 4),
    }
