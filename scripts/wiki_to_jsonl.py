"""Turn a Wikipedia ``pages-articles`` dump into JSON Lines for ``findex index``.

    python scripts/wiki_to_jsonl.py simplewiki-latest-pages-articles.xml.bz2 wiki.jsonl

Keeps real articles only (namespace 0, not a redirect) and writes one line
per article: ``{"id": "...", "title": "...", "text": "..."}``.

The dump is read as lines of text, not through an XML parser: the export
format puts ``<title>``, ``<ns>``, ``<id>`` and ``<text>`` at fixed places,
and a line reader cannot be attacked with XML entity tricks.

The wiki markup is cleaned with a handful of regular expressions: templates,
tables, references, files and categories are dropped, links keep their
visible text. This is rough (a real parser for wiki markup is a project of
its own) but good enough to give the search engine ordinary prose.
"""

from __future__ import annotations

import argparse
import bz2
import html
import json
import re
import sys

MAX_ARTICLE_CHARS = 200_000

_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_REF = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_BLOCK_TAGS = re.compile(
    r"<(gallery|math|timeline|syntaxhighlight|source|nowiki|pre|code)[^>]*>.*?</\1>",
    re.DOTALL | re.IGNORECASE,
)
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_TABLE = re.compile(r"\{\|[^{}]*?\|\}", re.DOTALL)
_LINK = re.compile(r"\[\[([^\[\]]*)\]\]")
_EXTERNAL = re.compile(r"\[(?:https?:)?//[^\s\]]+\s*([^\]]*)\]")
_TAG = re.compile(r"<[^>]{0,200}>")
_QUOTES = re.compile(r"'{2,}")
_HEADING = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.MULTILINE)
_LIST = re.compile(r"^[*#:;]+\s*", re.MULTILINE)
_BLANK = re.compile(r"\n{3,}")
_NAMESPACE = re.compile(r"[A-Za-z][A-Za-z _-]{1,30}:")
_TITLE = re.compile(r"\s*<title>(.*)</title>")
_NS = re.compile(r"\s*<ns>(-?\d+)</ns>")
_ID = re.compile(r"\s*<id>(\d+)</id>")
_TEXT_OPEN = re.compile(r"\s*<text[^>]*?(/?)>")


def _link_text(match: re.Match[str]) -> str:
    inner = match.group(1)
    if _NAMESPACE.match(inner) and not inner.startswith(":"):
        return ""  # File:, Image:, Category:, interwiki links
    return inner.rsplit("|", 1)[-1]


def clean(markup: str) -> str:
    """Wiki markup to plain text (roughly)."""
    text = markup[:MAX_ARTICLE_CHARS]
    text = _COMMENT.sub("", text)
    text = _REF.sub("", text)
    text = _BLOCK_TAGS.sub("", text)
    for _ in range(8):  # templates nest; peel them from the inside out
        text, changed = _TEMPLATE.subn("", text)
        if not changed:
            break
    for _ in range(3):
        text, changed = _TABLE.subn("", text)
        if not changed:
            break
    for _ in range(4):  # links nest inside file captions
        text, changed = _LINK.subn(_link_text, text)
        if not changed:
            break
    text = _EXTERNAL.sub(r"\1", text)
    text = _TAG.sub("", text)
    text = _QUOTES.sub("", text)
    text = _HEADING.sub(r"\1", text)
    text = _LIST.sub("", text)
    text = html.unescape(text).replace("\xa0", " ")
    return _BLANK.sub("\n\n", text).strip()


def articles(lines):
    """Yield ``(id, title, markup)`` for every article in a dump, line by line."""
    title = page_id = None
    namespace = None
    redirect = False
    in_text = False
    parts: list[str] = []
    for line in lines:
        if in_text:
            end = line.find("</text>")
            if end >= 0:
                parts.append(line[:end])
                in_text = False
                if namespace == 0 and not redirect and title is not None:
                    yield page_id, title, html.unescape("".join(parts))
                parts = []
            else:
                parts.append(line)
            continue
        stripped = line.lstrip()
        if stripped.startswith("<page>"):
            title = page_id = namespace = None
            redirect = False
        elif stripped.startswith("<title>"):
            match = _TITLE.match(line)
            title = html.unescape(match.group(1)) if match else None
        elif stripped.startswith("<ns>"):
            match = _NS.match(line)
            namespace = int(match.group(1)) if match else None
        elif stripped.startswith("<id>") and page_id is None:
            match = _ID.match(line)
            page_id = match.group(1) if match else None
        elif stripped.startswith("<redirect"):
            redirect = True
        elif stripped.startswith("<text"):
            match = _TEXT_OPEN.match(line)
            if match is None or match.group(1):
                continue  # <text ... /> : an empty page
            rest = line[match.end() :]
            end = rest.find("</text>")
            if end >= 0:
                if namespace == 0 and not redirect and title is not None:
                    yield page_id, title, html.unescape(rest[:end])
            else:
                parts = [rest]
                in_text = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dump", help="pages-articles .xml or .xml.bz2 file")
    parser.add_argument("out", help="JSON Lines file to write ('-' for standard output)")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many articles")
    parser.add_argument("--min-chars", type=int, default=1, help="skip shorter cleaned texts")
    args = parser.parse_args(argv)
    if args.limit < 0 or args.min_chars < 0:
        parser.error("--limit and --min-chars must not be negative")
    opener = bz2.open if args.dump.endswith(".bz2") else open
    try:
        source = opener(args.dump, "rt", encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"wiki_to_jsonl: cannot read {args.dump}: {exc.strerror}", file=sys.stderr)
        return 2
    sink = sys.stdout if args.out == "-" else open(args.out, "w", encoding="utf-8", newline="\n")
    written = 0
    with source, sink:
        for page_id, title, markup in articles(source):
            text = clean(markup)
            if len(text) < args.min_chars:
                continue
            sink.write(
                json.dumps({"id": page_id, "title": title, "text": text}, ensure_ascii=False) + "\n"
            )
            written += 1
            if args.limit and written >= args.limit:
                break
    print(f"wrote {written} articles", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
