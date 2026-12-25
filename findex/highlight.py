"""Snippets: the part of a document that shows why it matched.

The text is run through the same analyzer as at index time, this time
keeping character offsets, so a search for "running" can mark the word
"runs" in the original text. The snippet is the window of about ``width``
characters that contains the most different query words (then the most
matches), cut at word boundaries.
"""

from __future__ import annotations

import html

from findex.analysis import Analyzer, normalize


def find_matches(
    text: str, analyzer: Analyzer, terms: set[str], prefixes: set[str] | None = None
) -> list[tuple[int, int, str]]:
    """``(start, end, term)`` of every token of ``text`` that the query looks for."""
    wanted_prefixes = tuple(prefixes or ())
    matches = []
    for term, _, start, end in analyzer.tokens(text):
        if term in terms:
            matches.append((start, end, term))
        elif wanted_prefixes and normalize(text[start:end]).startswith(wanted_prefixes):
            matches.append((start, end, "*"))
    return matches


def snippet(
    text: str,
    analyzer: Analyzer,
    terms: set[str],
    prefixes: set[str] | None = None,
    *,
    width: int = 160,
    pre: str = "**",
    post: str = "**",
    escape_html: bool = False,
) -> str:
    """Best window of ``text`` with matches wrapped in ``pre``/``post``.

    With ``escape_html`` the text is HTML-escaped and only the markers are
    left as markup, so the result can be put into a page safely.
    """
    if width < 20:
        raise ValueError("width must be at least 20")
    matches = find_matches(text, analyzer, terms, prefixes)
    if not matches:
        start, end = 0, min(len(text), width)
    else:
        # Slide over the matches: the best window starts at some match.
        best = (0, 0, 0)
        j = 0
        for i, (start_i, _, _) in enumerate(matches):
            if j < i:
                j = i
            while j < len(matches) and matches[j][1] - start_i <= width:
                j += 1
            inside = matches[i:j] or matches[i : i + 1]
            key = (len({term for _, _, term in inside}), len(inside), -i)
            if key > best:
                best = key
                window = (start_i, inside[-1][1])
        start, end = window
        # Centre the matches in the window and grow it to the full width.
        spare = max(0, width - (end - start))
        start = max(0, start - spare // 2)
        end = min(len(text), start + max(width, end - start))
        start = max(0, min(start, end - width))
    # Do not cut words in half.
    if start > 0:
        while start < len(text) and not text[start - 1].isspace() and not text[start].isspace():
            start += 1
            if any(m_start < start <= m_end for m_start, m_end, _ in matches):
                start = next(m_start for m_start, m_end, _ in matches if m_start < start <= m_end)
                break
    if end < len(text):
        while end > start and not text[end - 1].isspace() and not text[end].isspace():
            end -= 1
            if any(m_start <= end < m_end for m_start, m_end, _ in matches):
                end = next(m_end for m_start, m_end, _ in matches if m_start <= end < m_end)
                break
    clean = html.escape if escape_html else (lambda value: value)
    out = []
    cursor = start
    for m_start, m_end, _ in matches:
        if m_start < start or m_end > end:
            continue
        out.append(clean(text[cursor:m_start]))
        out.append(pre + clean(text[m_start:m_end]) + post)
        cursor = m_end
    out.append(clean(text[cursor:end]))
    body = " ".join("".join(out).split())
    return ("... " if start > 0 else "") + body + (" ..." if end < len(text) else "")
