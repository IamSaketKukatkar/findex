"""The query language: text in, a small tree of query nodes out.

Syntax::

    apple pie            either word (ranked; documents with both score higher)
    apple AND pie        both words
    apple OR pie         either word
    apple NOT pie        apple, but not pie          (also: apple -pie)
    "apple pie"          the exact phrase
    app*                 any word starting with "app"
    title:apple          only in the field "title"
    title:(apple pie)    a group restricted to one field
    apple^2 pie          count "apple" twice as much
    (a OR b) AND c       brackets

NOT binds tightest, then AND, then OR. Words written next to each other
without an operator are joined with the default operator (OR, or AND when
asked). A NOT clause in such a list, or inside an AND, removes documents
from the rest of the list. In an explicit OR it means "every document that
does not match".

A word without a field searches every default field and adds the scores up.
Words go through the same analyzer as the documents, so "Running" finds
"runs". A word that the analyzer splits ("covid-19") becomes a phrase.
Prefixes are case-folded but not stemmed, because a stem of half a word is
meaningless.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from findex.analysis import Analyzer, normalize


class QueryError(ValueError):
    """The query text could not be understood. The message is one plain line."""


@dataclass(frozen=True)
class Term:
    field: str
    term: str
    boost: float = 1.0


@dataclass(frozen=True)
class Phrase:
    field: str
    terms: tuple[str, ...]
    offsets: tuple[int, ...]  # position of each term relative to the first
    boost: float = 1.0


@dataclass(frozen=True)
class Prefix:
    field: str
    prefix: str
    boost: float = 1.0


@dataclass(frozen=True)
class And:
    children: tuple[Query, ...]


@dataclass(frozen=True)
class Or:
    children: tuple[Query, ...]


@dataclass(frozen=True)
class Not:
    child: Query


Query = Term | Phrase | Prefix | And | Or | Not

_TOKEN = re.compile(
    r"""\s*(?:
        (?P<lparen>\() |
        (?P<rparen>\)) |
        (?P<word>(?:-)?(?:[A-Za-z][A-Za-z0-9_]*:)?(?:"[^"]*"?(?:\^[0-9.]+)?|\(|[^\s()"]+))
    )""",
    re.VERBOSE,
)
_FIELD = re.compile(r"([A-Za-z][A-Za-z0-9_]*):(?=.)")
_BOOST = re.compile(r"\^(\d+(?:\.\d+)?)\Z")
MAX_QUERY_LENGTH = 10_000
MAX_DEPTH = 50


def _join(kind: type, children: list[Query]) -> Query | None:
    if not children:
        return None
    if len(children) == 1 and not (kind is And and isinstance(children[0], Not)):
        return children[0]
    return kind(tuple(children))


def _sequence(items: list[Query], default_and: bool) -> Query | None:
    """Join clauses written next to each other; NOT clauses subtract from the rest."""
    positive = [item for item in items if not isinstance(item, Not)]
    negative = [item for item in items if isinstance(item, Not)]
    if not negative:
        return _join(And if default_and else Or, positive)
    if default_and:
        return And(tuple(positive + negative))
    rest = _join(Or, positive)
    return And(tuple(([rest] if rest is not None else []) + negative))


class _Parser:
    def __init__(
        self,
        text: str,
        analyzer: Analyzer,
        default_fields: list[str],
        known_fields: list[str],
        field_boosts: dict[str, float],
        default_and: bool,
    ) -> None:
        self.text = text
        self.analyzer = analyzer
        self.default_fields = default_fields
        self.known_fields = set(known_fields) | set(default_fields)
        self.field_boosts = field_boosts
        self.default_and = default_and
        self.pos = 0
        self.depth = 0
        self.peeked: tuple[str, str, int] | None = None

    # -- lexer ------------------------------------------------------------
    def peek(self) -> tuple[str, str, int] | None:
        if self.peeked is None:
            match = _TOKEN.match(self.text, self.pos)
            if match is None or match.end() == self.pos or not match.lastgroup:
                if self.text[self.pos :].strip():
                    raise QueryError(
                        f"cannot read the query at position {self.pos + 1}"
                    )  # pragma: no cover - the token pattern accepts any non-space text
                return None
            self.peeked = (match.lastgroup, match.group(match.lastgroup), match.end())
        return self.peeked

    def take(self) -> tuple[str, str, int]:
        token = self.peek()
        assert token is not None  # noqa: S101 - callers peek first
        self.pos = token[2]
        self.peeked = None
        return token

    # -- grammar ------------------------------------------------------------
    def parse(self) -> Query | None:
        result = self.sequence(None)
        token = self.peek()
        if token is not None:
            raise QueryError(f"unexpected ')' at position {token[2]}")
        return result

    def sequence(self, field: str | None) -> Query | None:
        items: list[Query] = []
        while True:
            token = self.peek()
            if token is None or token[0] == "rparen":
                break
            item = self.or_expr(field)
            if item is not None:
                items.append(item)
        return _sequence(items, self.default_and)

    def or_expr(self, field: str | None) -> Query | None:
        parts = [self.and_expr(field)]
        while self._keyword("OR"):
            self.take()
            self._need_operand("OR")
            parts.append(self.and_expr(field))
        return _join(Or, [part for part in parts if part is not None])

    def and_expr(self, field: str | None) -> Query | None:
        parts = [self.not_expr(field)]
        while self._keyword("AND"):
            self.take()
            self._need_operand("AND")
            parts.append(self.not_expr(field))
        if len(parts) == 1:
            return parts[0]
        return _join(And, [part for part in parts if part is not None])

    def not_expr(self, field: str | None) -> Query | None:
        if self._keyword("NOT"):
            self.take()
            self._need_operand("NOT")
            child = self.not_expr(field)
            if child is None:
                return None
            return child.child if isinstance(child, Not) else Not(child)
        return self.primary(field)

    def _keyword(self, word: str) -> bool:
        token = self.peek()
        return token is not None and token[0] == "word" and token[1] == word

    def _need_operand(self, operator: str) -> None:
        token = self.peek()
        if token is None or token[0] == "rparen" or token[1] in ("AND", "OR"):
            raise QueryError(f"{operator} at position {self.pos} needs something after it")

    def primary(self, field: str | None) -> Query | None:
        kind, text, end = self.take()
        if kind == "rparen":  # pragma: no cover - callers stop at ')'
            raise QueryError(f"unexpected ')' at position {end}")
        if kind == "lparen":
            return self.group(field, end)
        if text in ("AND", "OR"):
            raise QueryError(f"{text} at position {end - len(text) + 1} needs something before it")
        negated = False
        if text.startswith("-") and len(text) > 1:
            negated = True
            text = text[1:]
        match = _FIELD.match(text)
        if match and match.group(1) in self.known_fields:
            field = match.group(1)
            text = text[match.end() :]
        if text == "(":
            node = self.group(field, end)
        else:
            node = self.leaf(text, field, end)
        if negated and node is not None:
            return node.child if isinstance(node, Not) else Not(node)
        return node

    def group(self, field: str | None, start: int) -> Query | None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise QueryError(f"brackets are nested more than {MAX_DEPTH} deep")
        inner = self.sequence(field)
        token = self.peek()
        if token is None:
            raise QueryError(f"the '(' at position {start} is never closed")
        self.take()
        self.depth -= 1
        return inner

    def leaf(self, text: str, field: str | None, end: int) -> Query | None:
        boost = 1.0
        match = _BOOST.search(text)
        if match and match.start() > 0:
            boost = float(match.group(1))
            if boost <= 0:
                raise QueryError(f"boost in '{text}' must be greater than 0")
            text = text[: match.start()]
        fields = [field] if field else self.default_fields
        if text.startswith('"'):
            if len(text) < 2 or not text.endswith('"'):
                raise QueryError(f"the quote at position {end - len(text) + 1} is never closed")
            return self.words(text[1:-1], fields, boost)
        if text.endswith("*") and len(text) > 1:
            prefix = normalize(text[:-1])
            if "*" in prefix:
                raise QueryError(f"'{text}': only one '*' at the end of a word is supported")
            return _join(
                Or,
                [Prefix(name, prefix, boost * self.field_boosts.get(name, 1.0)) for name in fields],
            )
        return self.words(text, fields, boost)

    def words(self, text: str, fields: list[str], boost: float) -> Query | None:
        analyzed = self.analyzer.terms(text)
        if not analyzed:
            return None
        nodes: list[Query] = []
        for name in fields:
            weight = boost * self.field_boosts.get(name, 1.0)
            if len(analyzed) == 1:
                nodes.append(Term(name, analyzed[0][0], weight))
            else:
                first = analyzed[0][1]
                nodes.append(
                    Phrase(
                        name,
                        tuple(term for term, _ in analyzed),
                        tuple(position - first for _, position in analyzed),
                        weight,
                    )
                )
        return _join(Or, nodes)


def _check_boosts(field_boosts: dict[str, float] | None) -> dict[str, float]:
    boosts = dict(field_boosts or {})
    for name, value in boosts.items():
        if not value > 0:
            raise QueryError(f"boost for field '{name}' must be greater than 0")
    return boosts


def parse(
    text: str,
    analyzer: Analyzer,
    default_fields: list[str],
    *,
    known_fields: list[str] | None = None,
    field_boosts: dict[str, float] | None = None,
    default_and: bool = False,
) -> Query | None:
    """Parse query text. Returns None when nothing searchable is left (e.g. only stop words)."""
    if len(text) > MAX_QUERY_LENGTH:
        raise QueryError(f"query is longer than {MAX_QUERY_LENGTH} characters")
    parser = _Parser(
        text,
        analyzer,
        list(default_fields),
        list(known_fields or []),
        _check_boosts(field_boosts),
        default_and,
    )
    return parser.parse()


def parse_plain(
    text: str,
    analyzer: Analyzer,
    default_fields: list[str],
    *,
    field_boosts: dict[str, float] | None = None,
) -> Query | None:
    """Treat the text as a bag of words: no operators, every word optional.

    This is what test collections need, because their queries are plain
    sentences full of colons, quotes and brackets that are not operators.
    A word that occurs twice counts twice.
    """
    boosts = _check_boosts(field_boosts)
    nodes: list[Query] = [
        Term(name, term, boosts.get(name, 1.0))
        for term, _ in analyzer.terms(text)
        for name in default_fields
    ]
    return _join(Or, nodes)


def query_terms(query: Query | None) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Terms and prefixes a query looks for, per field (used for highlighting)."""
    terms: dict[str, set[str]] = {}
    prefixes: dict[str, set[str]] = {}

    def walk(node: Query | None, negated: bool) -> None:
        if node is None or negated:
            return
        if isinstance(node, Term):
            terms.setdefault(node.field, set()).add(node.term)
        elif isinstance(node, Phrase):
            terms.setdefault(node.field, set()).update(node.terms)
        elif isinstance(node, Prefix):
            prefixes.setdefault(node.field, set()).add(node.prefix)
        elif isinstance(node, Not):
            walk(node.child, True)
        else:
            for child in node.children:
                walk(child, negated)

    walk(query, False)
    return terms, prefixes
