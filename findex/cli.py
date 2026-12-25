"""Command line interface. See ``findex --help``.

Exit codes: 0 success, 1 nothing found / a check failed / a damaged index,
2 wrong usage or unreadable input, 130 interrupted with Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Iterator

from findex import __version__, faults
from findex.codec import CodecError
from findex.evaluate import DatasetError, build_index, default_paths, evaluate, read_jsonl
from findex.highlight import snippet
from findex.index import FIELD_NAME, IndexError_, IndexReader, IndexWriter
from findex.query import QueryError, query_terms
from findex.search import MODES, Searcher
from findex.segment import IndexCorruptError
from findex.suggest import MAX_DISTANCE, did_you_mean, suggest

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

DEFAULT_EXTENSIONS = (
    ".txt,.md,.rst,.py,.c,.h,.java,.js,.ts,.go,.rs,.html,.css,.json,.toml,.yaml,.yml,"
    ".cfg,.ini,.csv,.tex"
)


class UsageError(Exception):
    """Bad arguments or unreadable input; reported as one line, exit code 2."""


# -- argument helpers ---------------------------------------------------------


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1 (got {value})")
    return value


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative (got {value})")
    return value


def _merge_factor(text: str) -> int:
    value = _positive_int(text)
    if value < 2:
        raise argparse.ArgumentTypeError("must be at least 2")
    return value


def _k1(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number") from None
    if not 0 <= value <= 100:
        raise argparse.ArgumentTypeError("k1 must be between 0 and 100")
    return value


def _b(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number") from None
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("b must be between 0 and 1")
    return value


def _boost(text: str) -> tuple[str, float]:
    name, sep, number = text.partition("=")
    try:
        value = float(number)
    except ValueError:
        value = -1.0
    if not sep or not FIELD_NAME.match(name) or not 0 < value <= 1e6:
        raise argparse.ArgumentTypeError(f"'{text}' is not FIELD=NUMBER with a number above 0")
    return name, value


def _field_list(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    for name in names:
        if not FIELD_NAME.match(name):
            raise argparse.ArgumentTypeError(f"'{name}' is not a valid field name")
    if not names:
        raise argparse.ArgumentTypeError("no field names given")
    return names


def _add_ranking_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--k1", type=_k1, default=1.2, help="BM25 k1 (default 1.2)")
    parser.add_argument("--b", type=_b, default=0.75, help="BM25 b (default 0.75)")
    parser.add_argument(
        "--boost",
        type=_boost,
        action="append",
        default=[],
        metavar="FIELD=NUMBER",
        help="weight of a field, e.g. --boost title=2 (repeatable)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="findex",
        description="A full-text search engine written from scratch (no dependencies).",
    )
    parser.add_argument("--version", action="version", version=f"findex {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("index", help="add a folder of text files or a JSON Lines file to an index")
    p.add_argument("index", help="index folder (created if missing)")
    p.add_argument(
        "source", help="a folder, a .jsonl file, or '-' for JSON Lines on standard input"
    )
    p.add_argument(
        "--fields", type=_field_list, help="JSONL: only index these fields (comma separated)"
    )
    p.add_argument(
        "--id-field", help="JSONL: field holding the document id (default: id, then _id)"
    )
    p.add_argument(
        "--ext",
        default=DEFAULT_EXTENSIONS,
        help="folder: file extensions to read (comma separated, '*' for all)",
    )
    p.add_argument(
        "--max-file-bytes",
        type=_positive_int,
        default=5_000_000,
        help="folder: skip bigger files (default 5000000)",
    )
    p.add_argument("--no-stem", action="store_true", help="do not stem words (new index only)")
    p.add_argument("--no-stopwords", action="store_true", help="keep stop words (new index only)")
    p.add_argument(
        "--buffer-tokens",
        type=_positive_int,
        default=3_000_000,
        help="write a segment after this many tokens (default 3000000)",
    )
    p.add_argument(
        "--merge-factor",
        type=_merge_factor,
        default=8,
        help="merge this many similar segments at a time (default 8)",
    )
    p.add_argument("--no-merge", action="store_true", help="do not merge segments while indexing")
    p.add_argument(
        "--force-merge", action="store_true", help="merge everything into one segment at the end"
    )
    p.add_argument(
        "--skip-bad",
        action="store_true",
        help="JSONL: skip lines that cannot be used instead of stopping",
    )
    p.add_argument("--json", action="store_true", help="print the summary as JSON")

    p = sub.add_parser("search", help="search an index")
    p.add_argument("index")
    p.add_argument("query", nargs="+", help="the query (quote it in the shell)")
    p.add_argument("-k", type=_positive_int, default=10, help="number of results (default 10)")
    p.add_argument(
        "--plain", action="store_true", help="treat the query as plain words, no operators"
    )
    p.add_argument(
        "--and",
        dest="default_and",
        action="store_true",
        help="words next to each other must all match",
    )
    p.add_argument("--fields", type=_field_list, help="fields searched by words without 'field:'")
    p.add_argument(
        "--mode", choices=MODES, default="auto", help="how to find the top k (default auto)"
    )
    p.add_argument("--no-snippets", action="store_true", help="print ids and scores only")
    p.add_argument(
        "--width", type=_positive_int, default=160, help="snippet width in characters (default 160)"
    )
    p.add_argument("--json", action="store_true")
    _add_ranking_options(p)

    p = sub.add_parser("suggest", help="spelling suggestions for a word")
    p.add_argument("index")
    p.add_argument("word")
    p.add_argument("-n", type=_positive_int, default=5, help="number of suggestions (default 5)")
    p.add_argument(
        "--max-distance",
        type=_non_negative_int,
        default=2,
        help=f"edits allowed, 0-{MAX_DISTANCE} (default 2)",
    )
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("delete", help="delete documents by id")
    p.add_argument("index")
    p.add_argument("ids", nargs="+", metavar="ID")

    p = sub.add_parser("merge", help="merge all segments into one and drop deleted documents")
    p.add_argument("index")

    p = sub.add_parser("stats", help="show what is in an index")
    p.add_argument("index")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("verify", help="re-check every checksum in an index")
    p.add_argument("index")

    p = sub.add_parser("eval", help="measure nDCG@10 and recall on a BEIR-format test collection")
    p.add_argument("dataset", help="folder with corpus.jsonl, queries.jsonl and qrels/test.tsv")
    p.add_argument(
        "--index", help="index folder to build or reuse (default: DATASET/findex-LAYOUT)"
    )
    p.add_argument(
        "--layout",
        choices=("flat", "fields"),
        default="flat",
        help="flat: title+text in one field; fields: two fields",
    )
    p.add_argument("--qrels", help="qrels file (default: DATASET/qrels/test.tsv)")
    p.add_argument(
        "--check",
        action="store_true",
        help="also require MaxScore == exhaustive for every query at k=10,100,1000",
    )
    p.add_argument("--json", action="store_true")
    _add_ranking_options(p)

    p = sub.add_parser("bench", help="query latency, MaxScore against exhaustive scoring")
    p.add_argument("index")
    p.add_argument("queries", help="text file with one query per line, or a BEIR queries.jsonl")
    p.add_argument("-k", type=_positive_int, default=10)
    p.add_argument("--limit", type=_positive_int, help="use only the first N queries")
    p.add_argument(
        "--repeats", type=_positive_int, default=3, help="timed runs per query (default 3)"
    )
    p.add_argument(
        "--syntax",
        action="store_true",
        help="queries use the query language (default: plain words)",
    )
    p.add_argument("--json", action="store_true")
    _add_ranking_options(p)

    p = sub.add_parser(
        "difftest", help="compare the engine with a brute-force reference on random indexes"
    )
    p.add_argument(
        "--seeds", type=_positive_int, default=100, help="number of random scenarios (default 100)"
    )
    p.add_argument("--start", type=_non_negative_int, default=0, help="first seed (default 0)")
    p.add_argument(
        "--queries", type=_positive_int, default=40, help="queries per checkpoint (default 40)"
    )
    p.add_argument("--workers", type=_positive_int, default=1, help="processes to use (default 1)")
    p.add_argument(
        "--bug",
        choices=sorted(faults.KNOWN),
        help="switch on a planted bug; the run must then fail",
    )
    p.add_argument("--json", action="store_true")
    return parser


# -- index --------------------------------------------------------------------


def _folder_documents(
    root: str, extensions: str, max_bytes: int, notes: list[str]
) -> Iterator[tuple[str, dict[str, str]]]:
    wanted = (
        None
        if extensions.strip() == "*"
        else {
            ext if ext.startswith(".") else "." + ext
            for ext in (part.strip().lower() for part in extensions.split(","))
            if ext
        }
    )
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and not os.path.islink(os.path.join(folder, d))
        )
        for name in sorted(files):
            path = os.path.join(folder, name)
            if name.startswith(".") or os.path.islink(path):
                continue
            if wanted is not None and os.path.splitext(name)[1].lower() not in wanted:
                continue
            relative = os.path.relpath(path, root).replace(os.sep, "/")
            try:
                if os.path.getsize(path) > max_bytes:
                    notes.append(f"skipped {relative}: larger than {max_bytes} bytes")
                    continue
                with open(path, "rb") as handle:
                    data = handle.read(max_bytes + 1)
            except OSError as exc:
                notes.append(f"skipped {relative}: {exc.strerror}")
                continue
            if b"\0" in data[:8192]:
                notes.append(f"skipped {relative}: looks like a binary file")
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                notes.append(f"skipped {relative}: not UTF-8 text")
                continue
            yield relative, {"path": relative, "text": text}


def _field_text(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or value is None or isinstance(value, dict):
        return None
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, list) and all(isinstance(item, str | int | float) for item in value):
        return "\n".join(str(item) for item in value)
    return None


def _jsonl_documents(
    lines,
    source: str,
    fields: list[str] | None,
    id_field: str | None,
    skip_bad: bool,
    notes: list[str],
) -> Iterator[tuple[str, dict[str, str]]]:
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        problem = None
        record = None
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                problem = "is not a JSON object"
        except ValueError:
            problem = "is not valid JSON"
        doc_id = None
        if problem is None:
            if id_field:
                doc_id = record.get(id_field)
                if doc_id is None:
                    problem = f"has no '{id_field}' field"
            else:
                doc_id = record.get("id", record.get("_id", f"line-{number}"))
            if problem is None and (isinstance(doc_id, dict | list) or str(doc_id) == ""):
                problem = "has an id that is not a simple value"
        if problem is None:
            out = {}
            used_id = id_field or ("id" if "id" in record else "_id")
            for name in fields if fields else record:
                if name == used_id and not fields:
                    continue
                text = _field_text(record.get(name))
                if text is not None and FIELD_NAME.match(name):
                    out[name] = text
            if not out:
                problem = "has no text fields to index"
        if problem is not None:
            message = f"{source} line {number} {problem}"
            if not skip_bad:
                raise UsageError(message + " (use --skip-bad to skip such lines)")
            notes.append("skipped: " + message)
            continue
        yield str(doc_id), out


def cmd_index(args: argparse.Namespace) -> int:
    from findex.analysis import Analyzer

    notes: list[str] = []
    source = args.source
    handle = None
    if source == "-":
        documents = _jsonl_documents(
            sys.stdin, "standard input", args.fields, args.id_field, args.skip_bad, notes
        )
    elif os.path.isdir(source):
        documents = _folder_documents(source, args.ext, args.max_file_bytes, notes)
    else:
        try:
            handle = open(source, encoding="utf-8", errors="replace")  # noqa: SIM115 - closed below
        except OSError as exc:
            raise UsageError(f"cannot read {source}: {exc.strerror}") from None
        documents = _jsonl_documents(
            handle, source, args.fields, args.id_field, args.skip_bad, notes
        )
    is_new = not os.path.exists(os.path.join(args.index, "manifest.json"))
    analyzer = Analyzer(stem=not args.no_stem, stopwords=not args.no_stopwords) if is_new else None
    if not is_new and (args.no_stem or args.no_stopwords):
        raise UsageError("--no-stem and --no-stopwords only apply when creating a new index")
    started = time.perf_counter()
    count = 0
    try:
        with IndexWriter(
            args.index,
            analyzer,
            buffer_tokens=args.buffer_tokens,
            merge_factor=args.merge_factor,
            auto_merge=not args.no_merge,
        ) as writer:
            for doc_id, fields in documents:
                writer.add(doc_id, fields)
                count += 1
            if args.force_merge:
                writer.force_merge()
    finally:
        if handle is not None:
            handle.close()
    seconds = time.perf_counter() - started
    for note in notes[:20]:
        print(f"findex: {note}", file=sys.stderr)
    if len(notes) > 20:
        print(f"findex: ... and {len(notes) - 20} more skipped", file=sys.stderr)
    with IndexReader(args.index) as reader:
        summary = {
            "added": count,
            "skipped": len(notes),
            "seconds": round(seconds, 3),
            "docs": reader.num_docs,
            "segments": len(reader.segments),
            "index_bytes": reader.size_bytes(),
        }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"indexed {count:,} documents in {seconds:.2f} s "
            f"({count / seconds if seconds else 0:,.0f} docs/s); the index now holds "
            f"{summary['docs']:,} documents in {summary['segments']} segment(s), "
            f"{summary['index_bytes']:,} bytes"
        )
    return EXIT_OK if count or not notes else EXIT_FAILED


# -- search -------------------------------------------------------------------


def _check_fields(reader: IndexReader, names: list[str]) -> None:
    for name in names:
        if name not in reader.fields:
            raise UsageError(
                f"unknown field '{name}'; this index has: {', '.join(reader.fields) or '(none)'}"
            )


def cmd_search(args: argparse.Namespace) -> int:
    text = " ".join(args.query)
    boosts = dict(args.boost)
    with IndexReader(args.index) as reader:
        _check_fields(reader, [*(args.fields or []), *boosts])
        searcher = Searcher(
            reader, k1=args.k1, b=args.b, default_fields=args.fields, field_boosts=boosts
        )
        query = searcher.parse(text, plain=args.plain, default_and=args.default_and)
        started = time.perf_counter()
        result = searcher.search(query, args.k, mode=args.mode)
        elapsed = (time.perf_counter() - started) * 1000
        terms, prefixes = query_terms(query)
        bold = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        pre, post = ("\x1b[1m", "\x1b[0m") if bold and not args.json else ("**", "**")
        rows = []
        for hit in result.hits:
            row: dict[str, object] = {"id": hit.id, "score": round(hit.score, 6)}
            if not args.no_snippets:
                _, fields = reader.document(hit.doc)
                snippets = {}
                for name in sorted(fields, key=lambda n: (n not in terms and n not in prefixes, n)):
                    wanted, wanted_prefixes = terms.get(name, set()), prefixes.get(name, set())
                    if wanted or wanted_prefixes:
                        snippets[name] = snippet(
                            fields[name],
                            reader.analyzer,
                            wanted,
                            wanted_prefixes,
                            width=max(20, args.width),
                            pre=pre,
                            post=post,
                        )
                row["snippets"] = snippets
            rows.append(row)
        hint = did_you_mean(reader, text)
    if args.json:
        payload = {
            "query": text,
            "mode": result.mode,
            "total": result.total,
            "ms": round(elapsed, 3),
            "hits": rows,
        }
        if hint:
            payload["did_you_mean"] = hint
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if query is None:
            print("nothing to search for: the query has only stop words or punctuation")
        elif not rows:
            print("no results")
        for rank, row in enumerate(rows, 1):
            print(f"{rank:>2}. {row['score']:<9.4f} {row['id']}")
            for name, value in row.get("snippets", {}).items():  # type: ignore[union-attr]
                print(f"      {name}: {value}")
        if hint:
            print(f"did you mean: {hint}")
        if rows:
            count = (
                f"{result.total:,} matching documents"
                if result.total is not None
                else f"top {len(rows)}"
            )
            print(f"({count}, {elapsed:.1f} ms, mode {result.mode})")
    return EXIT_OK if rows else EXIT_FAILED


def cmd_suggest(args: argparse.Namespace) -> int:
    if args.max_distance > MAX_DISTANCE:
        raise UsageError(f"--max-distance must be between 0 and {MAX_DISTANCE}")
    with IndexReader(args.index) as reader:
        found = suggest(reader, args.word, args.max_distance, args.n)
    if args.json:
        print(json.dumps([vars(item) for item in found], indent=2, ensure_ascii=False))
    else:
        for item in found:
            print(f"{item.word}\t{item.distance} edit(s)\tin {item.docs:,} documents")
        if not found:
            print("no suggestions")
    return EXIT_OK if found else EXIT_FAILED


def cmd_delete(args: argparse.Namespace) -> int:
    _require_index(args.index)
    with IndexWriter(args.index) as writer:
        deleted = sum(writer.delete(doc_id) for doc_id in args.ids)
    print(f"deleted {deleted} document(s)")
    return EXIT_OK if deleted else EXIT_FAILED


def cmd_merge(args: argparse.Namespace) -> int:
    _require_index(args.index)
    with IndexWriter(args.index) as writer:
        before = len(writer.segment_names())
        writer.force_merge()
        after = len(writer.segment_names())
    print(f"merged {before} segment(s) into {after}")
    return EXIT_OK


def _require_index(path: str) -> None:
    IndexReader(path).close()


def cmd_stats(args: argparse.Namespace) -> int:
    with IndexReader(args.index) as reader:
        stats = {
            "path": args.index,
            "docs": reader.num_docs,
            "deleted": reader.num_deleted,
            "index_bytes": reader.size_bytes(),
            "analyzer": reader.analyzer.config(),
            "fields": {
                name: {
                    "docs": reader.field_docs[name],
                    "tokens": reader.field_tokens[name],
                    "average_length": round(reader.field_tokens[name] / reader.field_docs[name], 2)
                    if reader.field_docs[name]
                    else 0,
                }
                for name in reader.fields
            },
            "segments": [
                {
                    "name": segment.name,
                    "docs": segment.num_docs,
                    "deleted": segment.num_deleted,
                    "terms": segment.num_terms,
                    "bytes": segment.size_bytes(),
                    "sections": {
                        name: entry[1] for name, entry in sorted(segment.sections.items())
                    },
                }
                for segment in reader.segments
            ],
        }
    if args.json:
        print(json.dumps(stats, indent=2))
        return EXIT_OK
    print(f"index: {stats['path']}")
    print(
        f"documents: {stats['docs']:,} live, {stats['deleted']:,} deleted and waiting for a merge"
    )
    print(f"size: {stats['index_bytes']:,} bytes in {len(stats['segments'])} segment(s)")
    print(
        f"analyzer: stemming {'on' if stats['analyzer']['stem'] else 'off'}, "
        f"stop words {'removed' if stats['analyzer']['stopwords'] else 'kept'}"
    )
    print()
    print(f"{'field':<16}{'documents':>12}{'tokens':>14}{'avg length':>12}")
    for name, entry in stats["fields"].items():
        print(f"{name:<16}{entry['docs']:>12,}{entry['tokens']:>14,}{entry['average_length']:>12}")
    print()
    print(f"{'segment':<12}{'docs':>10}{'deleted':>9}{'terms':>11}{'bytes':>14}")
    for seg in stats["segments"]:
        print(
            f"{seg['name']:<12}{seg['docs']:>10,}{seg['deleted']:>9,}{seg['terms']:>11,}{seg['bytes']:>14,}"
        )
    totals: dict[str, int] = {}
    for seg in stats["segments"]:
        for name, size in seg["sections"].items():
            totals[name] = totals.get(name, 0) + size
    if totals:
        print()
        print(
            "bytes by part: "
            + ", ".join(
                f"{name} {size:,}"
                for name, size in sorted(totals.items(), key=lambda item: -item[1])
            )
        )
    return EXIT_OK


def cmd_verify(args: argparse.Namespace) -> int:
    with IndexReader(args.index) as reader:
        problems = reader.verify()
        checked = sum(len(segment.sections) for segment in reader.segments)
        size = reader.size_bytes()
    for problem in problems:
        print(problem)
    if problems:
        print(f"CORRUPT: {len(problems)} problem(s) found")
        return EXIT_FAILED
    print(f"checked {checked} sections in {len(reader.segments)} segment(s), {size:,} bytes")
    print("OK: every checksum matches")
    return EXIT_OK


# -- eval, bench, difftest ----------------------------------------------------


def cmd_eval(args: argparse.Namespace) -> int:
    corpus, queries, qrels = default_paths(args.dataset)
    qrels = args.qrels or qrels
    index_path = args.index or os.path.join(args.dataset, f"findex-{args.layout}")
    for needed in (corpus, queries, qrels):
        if not os.path.isfile(needed):
            raise DatasetError(
                f"{needed} does not exist (is {args.dataset} a BEIR dataset folder?)"
            )
    built = None
    if not os.path.exists(os.path.join(index_path, "manifest.json")):
        existed = os.path.exists(index_path)
        try:
            built = build_index(corpus, index_path, args.layout)
        except BaseException:
            if not existed:  # do not leave half an index for the next run to reuse
                shutil.rmtree(index_path, ignore_errors=True)
            raise
    result = evaluate(
        index_path,
        queries,
        qrels,
        k1=args.k1,
        b=args.b,
        field_boosts=dict(args.boost),
        check=args.check,
    )
    result["layout"] = args.layout
    if built:
        result["index_seconds"] = built["index_seconds"]
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"dataset: {args.dataset} ({result['docs']:,} documents, "
            f"{result['queries']:,} judged queries, layout {args.layout})"
        )
        if built:
            print(
                f"indexed in {built['index_seconds']:.2f} s, "
                f"index size {result['index_bytes']:,} bytes"
            )
        print(f"BM25 k1={args.k1} b={args.b}")
        print(f"nDCG@10      {result['ndcg@10']:.4f}")
        print(f"Recall@100   {result['recall@100']:.4f}")
        print(f"Recall@1000  {result['recall@1000']:.4f}")
        print(f"MRR@10       {result['mrr@10']:.4f}")
        print(
            f"search time  {result['search_seconds']:.2f} s "
            f"for {result['queries']} queries at k=1000"
        )
        if args.check:
            check = result["check"]
            print(
                f"MaxScore vs exhaustive: {check['comparisons']:,} comparisons, "
                f"{check['mismatches']} mismatches; postings scored "
                f"{check['postings_scored_maxscore']:,} vs "
                f"{check['postings_scored_exhaustive']:,}"
            )
    if args.check and result["check"]["mismatches"]:  # type: ignore[index]
        return EXIT_FAILED
    return EXIT_OK


def _load_queries(path: str, limit: int | None) -> list[str]:
    queries: list[str] = []
    if path.endswith(".jsonl"):
        for record in read_jsonl(path):
            queries.append(str(record.get("text") or record.get("query") or ""))
    else:
        try:
            with open(path, encoding="utf-8") as handle:
                queries = [line.strip() for line in handle]
        except OSError as exc:
            raise UsageError(f"cannot read {path}: {exc.strerror}") from None
    queries = [q for q in queries if q]
    if not queries:
        raise UsageError(f"{path} contains no queries")
    return queries[:limit] if limit else queries


def cmd_bench(args: argparse.Namespace) -> int:
    from findex.bench import run_bench

    queries = _load_queries(args.queries, args.limit)
    with IndexReader(args.index) as reader:
        report = run_bench(
            reader,
            queries,
            k=args.k,
            repeats=args.repeats,
            plain=not args.syntax,
            k1=args.k1,
            b=args.b,
            field_boosts=dict(args.boost),
        )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"{report['queries']:,} queries, top {report['k']}, {report['docs']:,} documents "
            f"in {report['segments']} segment(s), index {report['index_bytes']:,} bytes"
        )
        print(
            f"{'mode':<12}{'p50 ms':>10}{'p90 ms':>10}{'p99 ms':>10}{'max ms':>10}"
            f"{'mean ms':>10}{'postings scored':>18}"
        )
        for mode, row in report["modes"].items():  # type: ignore[union-attr]
            print(
                f"{mode:<12}{row['p50_ms']:>10.2f}{row['p90_ms']:>10.2f}{row['p99_ms']:>10.2f}{row['max_ms']:>10.2f}{row['mean_ms']:>10.2f}{row['postings_scored']:>18,}"
            )
        if "mismatches" in report:
            print(f"queries where the two modes disagree: {report['mismatches']}")
    return EXIT_FAILED if report.get("mismatches") else EXIT_OK


def cmd_difftest(args: argparse.Namespace) -> int:
    from findex.difftest import run

    started = time.perf_counter()
    reports = run(args.seeds, args.start, args.bug, args.queries, args.workers)
    seconds = time.perf_counter() - started
    failed = [report for report in reports if report.failures]
    summary = {
        "seeds": len(reports),
        "first_seed": args.start,
        "bug": args.bug,
        "documents": sum(report.docs for report in reports),
        "operations": sum(report.operations for report in reports),
        "queries": sum(report.queries for report in reports),
        "comparisons": sum(report.comparisons for report in reports),
        "failed_seeds": len(failed),
        "seconds": round(seconds, 2),
        "failures": [
            {"seed": report.seed, "problem": report.failures[0]} for report in failed[:10]
        ],
    }
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        if args.bug:
            print(f"planted bug: {args.bug} ({faults.KNOWN[args.bug]})")
        print(
            f"{summary['seeds']:,} seeds, {summary['documents']:,} documents indexed, "
            f"{summary['operations']:,} index operations, {summary['queries']:,} queries, "
            f"{summary['comparisons']:,} comparisons in {seconds:.1f} s"
        )
        for failure in summary["failures"][:3]:
            print(f"seed {failure['seed']}: {failure['problem']}")
        if failed:
            print(f"FAIL: {len(failed)} seed(s) disagree with the reference")
        else:
            print("OK: 0 mismatches")
    return EXIT_FAILED if failed else EXIT_OK


COMMANDS = {
    "index": cmd_index,
    "search": cmd_search,
    "suggest": cmd_suggest,
    "delete": cmd_delete,
    "merge": cmd_merge,
    "stats": cmd_stats,
    "verify": cmd_verify,
    "eval": cmd_eval,
    "bench": cmd_bench,
    "difftest": cmd_difftest,
}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_usage(sys.stderr)
        print("findex: choose a command (see findex --help)", file=sys.stderr)
        return EXIT_USAGE
    try:
        return COMMANDS[args.command](args)
    except KeyboardInterrupt:
        print("findex: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except OSError:
            pass
        return EXIT_OK
    except (UsageError, QueryError, DatasetError, IndexError_) as exc:
        print(f"findex: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (IndexCorruptError, CodecError) as exc:
        print(f"findex: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except ValueError as exc:
        print(f"findex: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except OSError as exc:
        print(f"findex: {exc.strerror or exc}: {exc.filename or ''}".rstrip(": "), file=sys.stderr)
        return EXIT_USAGE
