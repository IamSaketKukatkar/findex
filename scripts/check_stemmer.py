"""Compare the stemmer with Martin Porter's full test vocabulary.

    python scripts/check_stemmer.py voc.txt output.txt

Both files are at https://tartarus.org/martin/PorterStemmer/ : ``voc.txt`` has
one word per line and ``output.txt`` the stem his reference code gives.
"""

from __future__ import annotations

import sys

from findex.stemmer import stem


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: check_stemmer.py voc.txt output.txt", file=sys.stderr)
        return 2
    try:
        with open(argv[1], encoding="utf-8") as handle:
            words = handle.read().split()
        with open(argv[2], encoding="utf-8") as handle:
            expected = handle.read().split()
    except OSError as exc:
        print(f"check_stemmer: cannot read {exc.filename}: {exc.strerror}", file=sys.stderr)
        return 2
    if len(words) != len(expected):
        print("check_stemmer: the two files have different numbers of lines", file=sys.stderr)
        return 2
    wrong = [(w, e, stem(w)) for w, e in zip(words, expected, strict=True) if stem(w) != e]
    for word, want, got in wrong[:10]:
        print(f"{word}: expected {want}, got {got}")
    print(f"{len(words):,} words, {len(wrong)} differences")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
