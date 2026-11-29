from collections import Counter
from decimal import Decimal
from fractions import Fraction
from math import log1p
import re

from .chunk import Chunk


_CHINESE = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af"
_RUNS = re.compile(rf"[{_CHINESE}]+|[a-z0-9]+")
_BM25_RUNS = re.compile(rf"[0-9]+(?:\.[0-9]+)+(?![a-z0-9]|\.[0-9])|{_RUNS.pattern}")
_BIGRAM_RUNS = re.compile(rf"[{_CHINESE}a-z0-9]+")
_FULLWIDTH_ALNUM = str.maketrans(
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ０１２３４５６７８９",
    "abcdefghijklmnopqrstuvwxyz0123456789",
)
DEFAULT_EXPANSION_WEIGHT = 0.5
ExpansionWeight = float | Decimal
Ranked = list[tuple[Chunk, int | float | Fraction]]


def expand_query(question: str, synonyms: dict[str, list[str]]) -> str:
    question = question.lower().translate(_FULLWIDTH_ALNUM)
    runs = set(_RUNS.findall(question))
    expansion = []
    for wording, phrases in synonyms.items():
        key = wording.lower().translate(_FULLWIDTH_ALNUM)
        if key.isascii() and key.isalnum() and not (key.isalpha() or key.isdigit()):
            matches = key in runs
        else:
            matches = key in question
        if matches:
            expansion.extend(phrases)
    return " ".join(expansion)


def _bigrams(run: str):
    return (run[i : i + 2] for i in range(len(run) - 1))


def bm25_terms(text: str) -> list[str]:
    terms = []
    for run in _BM25_RUNS.findall(text.lower().translate(_FULLWIDTH_ALNUM)):
        if run.isascii():
            terms.append(run)
        else:
            terms.extend(run)
            terms.extend(_bigrams(run))
    return terms


def _rank(scored: Ranked) -> Ranked:
    return sorted(scored, key=lambda item: (-item[1], item[0].document, item[0].start))


class BM25:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.counts = [Counter(bm25_terms(chunk.text)) for chunk in chunks]
        lengths = [sum(counts.values()) for counts in self.counts]
        average_length = (sum(lengths) / len(lengths) if lengths else 0) or 1
        self.k1 = 1.2
        b = 0.75
        self.length_norms = [self.k1 * (1 - b + b * length / average_length) for length in lengths]
        frequencies = Counter(term for counts in self.counts for term in counts)
        self.idf = {
            term: log1p((len(chunks) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in frequencies.items()
        }

    def rank(self, question: str, *, expansion: str = "", expansion_weight: ExpansionWeight = DEFAULT_EXPANSION_WEIGHT) -> Ranked:
        weights = dict.fromkeys(bm25_terms(expansion), float(expansion_weight))
        weights.update(dict.fromkeys(bm25_terms(question), 1))
        terms = sorted(weights.keys() & self.idf.keys())
        scored = []
        for chunk, counts, length_norm in zip(self.chunks, self.counts, self.length_norms):
            score = sum(
                self.idf[term] * counts[term] * (self.k1 + 1) / (counts[term] + length_norm) * weights[term]
                for term in terms
                if counts[term]
            )
            scored.append((chunk, score))
        return _rank(scored)


def bigram_set(text: str) -> set[str]:
    runs = _BIGRAM_RUNS.findall(text.lower().translate(_FULLWIDTH_ALNUM))
    return {pair for run in runs for pair in _bigrams(run)}


class BigramOverlap:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.terms = [bigram_set(chunk.text) for chunk in chunks]

    def rank(self, question: str, *, expansion: str = "", expansion_weight: ExpansionWeight = DEFAULT_EXPANSION_WEIGHT) -> Ranked:
        query = bigram_set(question)
        added = bigram_set(expansion) - query
        weight = Fraction(str(expansion_weight)) if added else None
        scored = []
        for chunk, terms in zip(self.chunks, self.terms):
            score = len(query & terms)
            if weight is not None:
                score += weight * len(added & terms)
            scored.append((chunk, score))
        return _rank(scored)
