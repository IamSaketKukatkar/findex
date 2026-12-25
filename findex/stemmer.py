"""The Porter stemming algorithm, written from the 1980 paper.

M.F. Porter, "An algorithm for suffix stripping", Program 14(3), 1980.
The text of the paper: https://tartarus.org/martin/PorterStemmer/def.txt

A stemmer cuts English word endings so that "connect", "connected",
"connecting" and "connection" all become "connect" and match each other in
a search. It is a list of rewrite rules applied in five steps, not a
dictionary, so the result is often not a real word ("relational" becomes
"relat"). That is fine: both the documents and the query go through the
same rules.

This follows the paper plus the two small departures that Porter's own
reference implementations make and that his test vocabulary expects
(https://tartarus.org/martin/PorterStemmer/): step 2 uses "bli" -> "ble"
instead of "abli" -> "able", and adds "logi" -> "log". Words of one or two
letters are left alone.

The key idea is the *measure* m of a stem: write the stem as
[C](VC)^m[V] where C is a run of consonants and V a run of vowels; m counts
the VC pairs. "tree" has m=0, "trouble" m=1, "troubles" m=2. Most rules only
fire when what would be left is long enough (m > 0 or m > 1).
"""

from __future__ import annotations

_VOWELS = frozenset("aeiou")


def _is_consonant(word: str, i: int) -> bool:
    ch = word[i]
    if ch in _VOWELS:
        return False
    if ch == "y":
        # y is a vowel after a consonant ("happy"), a consonant otherwise ("toy").
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _measure(stem: str) -> int:
    """Count the vowel-consonant pairs in ``stem``."""
    n = len(stem)
    i = 0
    while i < n and _is_consonant(stem, i):
        i += 1
    count = 0
    while i < n:
        while i < n and not _is_consonant(stem, i):
            i += 1
        if i >= n:
            break
        count += 1
        while i < n and _is_consonant(stem, i):
            i += 1
    return count


def _has_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _ends_double_consonant(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _ends_cvc(word: str) -> bool:
    """True for consonant-vowel-consonant endings where the last is not w, x or y."""
    n = len(word)
    if n < 3:
        return False
    return (
        _is_consonant(word, n - 3)
        and not _is_consonant(word, n - 2)
        and _is_consonant(word, n - 1)
        and word[-1] not in "wxy"
    )


# Longer suffixes come before shorter ones that they end with, because the
# first suffix that matches is the only one considered (even if its
# condition then fails).
_STEP2 = (
    ("ational", "ate"),
    ("tional", "tion"),
    ("enci", "ence"),
    ("anci", "ance"),
    ("izer", "ize"),
    ("bli", "ble"),
    ("alli", "al"),
    ("entli", "ent"),
    ("eli", "e"),
    ("ousli", "ous"),
    ("ization", "ize"),
    ("ation", "ate"),
    ("ator", "ate"),
    ("alism", "al"),
    ("iveness", "ive"),
    ("fulness", "ful"),
    ("ousness", "ous"),
    ("aliti", "al"),
    ("iviti", "ive"),
    ("biliti", "ble"),
    ("logi", "log"),
)

_STEP3 = (
    ("icate", "ic"),
    ("ative", ""),
    ("alize", "al"),
    ("iciti", "ic"),
    ("ical", "ic"),
    ("ful", ""),
    ("ness", ""),
)

_STEP4 = (
    "al",
    "ance",
    "ence",
    "er",
    "ic",
    "able",
    "ible",
    "ant",
    "ement",
    "ment",
    "ent",
    "ion",
    "ou",
    "ism",
    "ate",
    "iti",
    "ous",
    "ive",
    "ize",
)


def _step1(word: str) -> str:
    # 1a: plurals.
    if word.endswith("sses") or word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s"):
        word = word[:-1]

    # 1b: -eed, -ed, -ing.
    if word.endswith("eed"):
        if _measure(word[:-3]) > 0:
            word = word[:-1]
    else:
        stem = None
        if word.endswith("ed"):
            stem = word[:-2]
        elif word.endswith("ing"):
            stem = word[:-3]
        if stem is not None and _has_vowel(stem):
            word = stem
            if word.endswith(("at", "bl", "iz")):
                word += "e"
            elif _ends_double_consonant(word):
                if word[-1] not in "lsz":
                    word = word[:-1]
            elif _measure(word) == 1 and _ends_cvc(word):
                word += "e"

    # 1c: a final y becomes i when there is another vowel in the stem.
    if word.endswith("y") and _has_vowel(word[:-1]):
        word = word[:-1] + "i"
    return word


def _replace_first_match(word: str, rules: tuple[tuple[str, str], ...]) -> str:
    for suffix, replacement in rules:
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if _measure(stem) > 0:
                return stem + replacement
            return word
    return word


def _step4(word: str) -> str:
    for suffix in _STEP4:
        if word.endswith(suffix):
            stem = word[: -len(suffix)]
            if suffix == "ion" and not stem.endswith(("s", "t")):
                # "-ion" only counts after s or t; keep looking at later rules.
                continue
            if _measure(stem) > 1:
                return stem
            return word
    return word


def _step5(word: str) -> str:
    if word.endswith("e"):
        stem = word[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _ends_cvc(stem)):
            word = stem
    if word.endswith("ll") and _measure(word) > 1:
        word = word[:-1]
    return word


def stem(word: str) -> str:
    """Return the Porter stem of a lower-case ASCII word."""
    if len(word) <= 2:
        return word
    word = _step1(word)
    word = _replace_first_match(word, _STEP2)
    word = _replace_first_match(word, _STEP3)
    word = _step4(word)
    return _step5(word)
