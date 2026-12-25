"""Turning text into index terms: tokenizer, normalizer, stop words, stemmer.

The same ``Analyzer`` runs over documents at index time and over queries at
search time. If the two ever disagree, searches silently miss, so the
analyzer's settings are saved in the index manifest and loaded back.

Pipeline for each piece of text:

1. **Tokenize.** A token is a run of Unicode letters, digits and combining
   marks. Everything else (spaces, punctuation, emoji, underscores) separates
   tokens. Marks are included so that words in scripts such as Devanagari,
   where vowels are written as marks, are not cut into pieces.
2. **Normalize.** Unicode NFKC plus case folding, so "ＡＢＣ", "ABC" and "abc"
   are one term and a decomposed "e" + accent equals the single character.
3. **Drop stop words.** The 33 English words Lucene's ``EnglishAnalyzer``
   drops. A dropped word still uses up a position, so the phrase
   "state of the art" keeps its two-word hole.
4. **Stem.** Porter's algorithm, for ASCII alphabetic tokens only.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator

from findex.stemmer import stem as porter_stem

# The default stop set of Lucene's EnglishAnalyzer (ENGLISH_STOP_WORDS_SET):
# https://github.com/apache/lucene/blob/main/lucene/analysis/common/src/java/org/apache/lucene/analysis/en/EnglishAnalyzer.java
ENGLISH_STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their "
    "then there these they this to was will with".split()
)

MAX_TOKEN_LENGTH = 64
_CACHE_LIMIT = 200_000

_ASCII_WORD = re.compile(r"[A-Za-z0-9]+")
_unicode_word_re: re.Pattern[str] | None = None


def _unicode_word() -> re.Pattern[str]:
    """Regex for a run of letters, numbers and marks in any script (built on first use)."""
    global _unicode_word_re
    if _unicode_word_re is None:
        ranges: list[str] = []
        start = None
        category = unicodedata.category
        for code in range(0x110000):
            wordy = category(chr(code))[0] in "LNM"
            if wordy and start is None:
                start = code
            elif not wordy and start is not None:
                ranges.append(f"\\U{start:08x}-\\U{code - 1:08x}")
                start = None
        if start is not None:
            ranges.append(f"\\U{start:08x}-\\U{0x10FFFF:08x}")
        _unicode_word_re = re.compile("[" + "".join(ranges) + "]+")
    return _unicode_word_re


def _word_pattern(text: str) -> re.Pattern[str]:
    return _ASCII_WORD if text.isascii() else _unicode_word()


def normalize(raw: str) -> str:
    """Case-fold one token and bring it to Unicode NFKC form."""
    if raw.isascii():
        return raw.lower()
    folded = unicodedata.normalize("NFKC", raw).casefold()
    return unicodedata.normalize("NFKC", folded)


class Analyzer:
    """Text to terms. ``stem`` and ``stopwords`` are the only two switches."""

    def __init__(self, stem: bool = True, stopwords: bool = True) -> None:
        self.stem = bool(stem)
        self.stopwords = bool(stopwords)
        self._stop = ENGLISH_STOP_WORDS if stopwords else frozenset()
        self._cache: dict[str, str] = {}

    # -- settings saved in the index ------------------------------------
    def config(self) -> dict[str, bool]:
        return {"stem": self.stem, "stopwords": self.stopwords}

    @classmethod
    def from_config(cls, config: dict[str, object]) -> Analyzer:
        return cls(
            stem=bool(config.get("stem", True)), stopwords=bool(config.get("stopwords", True))
        )

    # -- one token --------------------------------------------------------
    def term(self, raw: str) -> str:
        """The index term for one raw token, or "" if the token is dropped."""
        cached = self._cache.get(raw)
        if cached is not None:
            return cached
        token = normalize(raw)
        if len(token) > MAX_TOKEN_LENGTH or token in self._stop:
            token = ""
        elif self.stem and token.isascii() and token.isalpha():
            token = porter_stem(token)
        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[raw] = token
        return token

    # -- whole texts ------------------------------------------------------
    def tokens(self, text: str) -> Iterator[tuple[str, int, int, int]]:
        """Yield ``(term, position, start, end)``; offsets point into ``text``."""
        position = 0
        term = self.term
        for match in _word_pattern(text).finditer(text):
            token = term(match.group())
            if token:
                yield token, position, match.start(), match.end()
            position += 1

    def terms(self, text: str) -> list[tuple[str, int]]:
        """``(term, position)`` for every kept token, in order."""
        out = []
        position = 0
        term = self.term
        for raw in _word_pattern(text).findall(text):
            token = term(raw)
            if token:
                out.append((token, position))
            position += 1
        return out

    def positions_by_term(self, text: str) -> tuple[dict[str, list[int]], int, list[str]]:
        """What the indexer needs for one field of one document.

        Returns the positions of each term, the number of kept tokens (the
        field length used by BM25) and the raw tokens (for the spelling
        dictionary).
        """
        raws = _word_pattern(text).findall(text)
        by_term: dict[str, list[int]] = {}
        kept = 0
        get = self._cache.get
        term = self.term
        for position, raw in enumerate(raws):
            token = get(raw)
            if token is None:
                token = term(raw)
            if token:
                positions = by_term.get(token)
                if positions is None:
                    by_term[token] = [position]
                else:
                    positions.append(position)
                kept += 1
        return by_term, kept, raws

    def surface(self, raw: str) -> str:
        """The unstemmed word kept for spelling suggestions, or "" to skip it."""
        word = normalize(raw)
        if len(word) < 3 or len(word) > MAX_TOKEN_LENGTH or word in self._stop:
            return ""
        return word if word.isalpha() else ""
