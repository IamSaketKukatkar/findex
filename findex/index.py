"""The index directory: a writer that makes segments and a reader over them.

An index is a folder holding ``manifest.json`` and the files it names::

    manifest.json            the list of live segments (replaced atomically)
    seg_000001.seg           an immutable segment (see segment.py)
    seg_000001.3.del         the deleted documents of that segment, generation 3
    write.lock               present while a writer is open

**Writing.** ``IndexWriter.add`` analyzes a document into an in-memory
buffer. ``commit`` sorts the buffer's terms and writes them as a new segment,
then swaps in a new manifest. Nothing is visible to readers until that swap,
and the swap is a single ``os.replace``, so a reader sees either the old
index or the new one.

**Deleting.** A segment is never edited. Deleting a document looks its id up
in the hidden ``_id`` field and records the document number in a side file.
Adding a document whose id already exists deletes the old one first.

**Merging.** Many small segments make every search slower, so ``merge``
reads several adjacent segments, drops their deleted documents, renumbers
the rest and writes one segment. The policy merges ``merge_factor`` adjacent
segments of similar size, which keeps the count logarithmic in index size.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import re
from array import array
from collections.abc import Iterator

from findex import faults
from findex.analysis import Analyzer
from findex.codec import encode_varints, skip_varints
from findex.segment import (
    ID_FIELD,
    MAX_DOCS,
    WORD_FIELD,
    IndexCorruptError,
    SegmentFile,
    SegmentReader,
    StoredWriter,
    TermsWriter,
    read_deletes,
    write_deletes,
    write_ids,
    write_lens,
    write_stored,
)

MANIFEST = "manifest.json"
LOCK = "write.lock"
FORMAT = 1
FIELD_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_SEGMENT_FILE = re.compile(r"seg_\d{6}(\.seg|\.\d+\.del)(\.tmp)?\Z")


class IndexError_(Exception):
    """A problem with the index that the user can act on (one plain line)."""


class IndexLockedError(IndexError_):
    pass


def _read_manifest(path: str) -> dict:
    manifest_path = os.path.join(path, MANIFEST)
    if not os.path.isdir(path):
        raise IndexError_(f"index folder {path} does not exist")
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except FileNotFoundError:
        raise IndexError_(f"{path} is not a findex index (no {MANIFEST})") from None
    except OSError as exc:
        raise IndexError_(f"cannot read {manifest_path}: {exc.strerror}") from None
    except ValueError:
        raise IndexCorruptError(f"{manifest_path} is not valid JSON") from None
    try:
        if manifest["format"] != FORMAT:
            raise IndexError_(
                f"{path} uses index format {manifest['format']}, this version reads format {FORMAT}"
            )
        for entry in manifest["segments"]:
            if not re.fullmatch(r"seg_\d{6}", entry["name"]) or int(entry["del_gen"]) < 0:
                raise ValueError("bad segment entry")
        int(manifest["next_segment"])
        dict(manifest["analyzer"])
    except (KeyError, TypeError, ValueError):
        raise IndexCorruptError(f"{manifest_path} is missing required entries") from None
    return manifest


def _open_segment(path: str, entry: dict) -> SegmentReader:
    reader = SegmentReader(os.path.join(path, entry["name"] + ".seg"))
    try:
        if entry["del_gen"]:
            reader.set_deletes(
                read_deletes(os.path.join(path, f"{entry['name']}.{entry['del_gen']}.del"))
            )
    except BaseException:
        reader.close()
        raise
    return reader


def _split_merge_factor(value: int) -> int:
    if value < 2:
        raise ValueError("merge_factor must be at least 2")
    return value


class IndexWriter:
    """Adds, deletes and merges. One writer per index at a time."""

    def __init__(
        self,
        path: str,
        analyzer: Analyzer | None = None,
        *,
        buffer_tokens: int = 3_000_000,
        merge_factor: int = 8,
        auto_merge: bool = True,
    ) -> None:
        if buffer_tokens < 1:
            raise ValueError("buffer_tokens must be at least 1")
        self.path = path
        self.buffer_tokens = buffer_tokens
        self.merge_factor = _split_merge_factor(merge_factor)
        self.auto_merge = auto_merge
        self._closed = True
        os.makedirs(path, exist_ok=True)
        self._lock_path = os.path.join(path, LOCK)
        try:
            fd = os.open(self._lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise IndexLockedError(
                f"index {path} is locked by another writer "
                f"(if no writer is running, delete {self._lock_path})"
            ) from None
        except OSError as exc:
            raise IndexError_(f"cannot write to index folder {path}: {exc.strerror}") from None
        os.close(fd)
        self._closed = False
        self._readers: dict[str, SegmentReader] = {}
        try:
            if os.path.exists(os.path.join(path, MANIFEST)):
                manifest = _read_manifest(path)
                saved = Analyzer.from_config(manifest["analyzer"])
                if analyzer is not None and analyzer.config() != saved.config():
                    raise IndexError_(
                        f"index {path} was built with analyzer settings {saved.config()}; "
                        "it cannot be extended with different ones"
                    )
                self.analyzer = saved
                self._segments: list[dict] = manifest["segments"]
                self._next_segment: int = manifest["next_segment"]
                for entry in self._segments:
                    self._readers[entry["name"]] = _open_segment(path, entry)
            else:
                self.analyzer = analyzer or Analyzer()
                self._segments = []
                self._next_segment = 1
                self._write_manifest()
            self._remove_unreferenced()
        except BaseException:
            self.close(commit=False)
            raise
        self._dirty_deletes: set[str] = set()
        self._reset_buffer()

    # -- context manager ----------------------------------------------------
    def __enter__(self) -> IndexWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(commit=exc_type is None)

    def close(self, commit: bool = True) -> None:
        if self._closed:
            return
        try:
            if commit:
                self.commit()
        finally:
            for reader in self._readers.values():
                reader.close()
            self._readers.clear()
            self._closed = True
            try:
                os.remove(self._lock_path)
            except OSError:
                pass

    # -- buffer ---------------------------------------------------------------
    def _reset_buffer(self) -> None:
        # key ("field\0term") -> [documents, term counts, encoded positions]
        self._postings: dict[str, list] = {}
        self._words: dict[str, int] = {}
        self._lens: dict[str, array] = {}
        self._field_docs: dict[str, int] = {}
        self._stored = StoredWriter()
        self._ids: list[str] = []
        self._id_to_doc: dict[str, int] = {}
        self._buffer_deleted: set[int] = set()
        self._tokens = 0

    @property
    def buffered_docs(self) -> int:
        return len(self._ids)

    def add(self, doc_id: str, fields: dict[str, str]) -> None:
        """Index one document. An existing document with the same id is replaced."""
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("document id must be a non-empty string")
        for name, text in fields.items():
            if not FIELD_NAME.match(name):
                raise ValueError(
                    f"bad field name {name!r}: use letters, digits and underscores, "
                    "starting with a letter"
                )
            if not isinstance(text, str):
                raise ValueError(f"field {name!r} of document {doc_id!r} is not text")
        self.delete(doc_id)
        doc = len(self._ids)
        if doc >= MAX_DOCS:
            raise IndexError_("a single segment cannot hold more documents; commit first")
        self._ids.append(doc_id)
        self._id_to_doc[doc_id] = doc
        self._stored.add(doc_id, fields)
        postings = self._postings
        analyzer = self.analyzer
        surface_words: set[str] = set()
        for name, text in fields.items():
            by_term, kept, raws = analyzer.positions_by_term(text)
            surface_words.update(raws)
            if not kept:
                continue
            lens = self._lens.get(name)
            if lens is None:
                lens = self._lens[name] = array("I")
                self._field_docs[name] = 0
            if len(lens) < doc:
                lens.extend(array("I", bytes(4 * (doc - len(lens)))))
            lens.append(kept)
            self._field_docs[name] += 1
            self._tokens += kept
            prefix = name + "\0"
            for term, positions in by_term.items():
                key = prefix + term
                entry = postings.get(key)
                if entry is None:
                    entry = postings[key] = [array("I"), array("I"), bytearray()]
                entry[0].append(doc)
                count = len(positions)
                entry[1].append(count)
                if count == 1:
                    first = positions[0]
                    if first < 0x80:
                        entry[2].append(first)
                    else:
                        entry[2] += encode_varints(positions)
                else:
                    gaps = [b - a for a, b in zip(positions, positions[1:], strict=False)]
                    gaps.insert(0, positions[0])
                    entry[2] += encode_varints(gaps)
        words = self._words
        surface = analyzer.surface
        for raw in surface_words:
            word = surface(raw)
            if word:
                words[word] = words.get(word, 0) + 1
        if self._tokens >= self.buffer_tokens:
            self.commit()

    def delete(self, doc_id: str) -> int:
        """Mark every document with this id as deleted. Returns how many there were."""
        deleted = 0
        buffered = self._id_to_doc.pop(doc_id, None)
        if buffered is not None:
            self._buffer_deleted.add(buffered)
            deleted += 1
        if self._readers:
            key = (ID_FIELD + "\0" + doc_id).encode("utf-8")
            for name, reader in self._readers.items():
                info = reader.lookup(key)
                if info is None:
                    continue
                cursor = reader.postings(info)
                doc = cursor.next()
                dead = reader.deleted
                if dead is None:
                    dead = reader.deleted = bytearray(reader.num_docs)
                while doc < reader.num_docs:
                    if not dead[doc]:
                        dead[doc] = 1
                        reader.num_deleted += 1
                        deleted += 1
                        self._dirty_deletes.add(name)
                    doc = cursor.next()
        return deleted

    # -- commit -----------------------------------------------------------
    def commit(self) -> str | None:
        """Make everything added or deleted so far durable and visible.

        Returns the name of the new segment, or None if no documents were
        buffered.
        """
        name = self._flush_buffer()
        stale: list[str] = []
        for entry in self._segments:
            if entry["name"] in self._dirty_deletes:
                reader = self._readers[entry["name"]]
                if entry["del_gen"]:
                    stale.append(f"{entry['name']}.{entry['del_gen']}.del")
                entry["del_gen"] += 1
                entry["deleted"] = reader.num_deleted
                docs = [i for i, dead in enumerate(reader.deleted or b"") if dead]
                write_deletes(
                    os.path.join(self.path, f"{entry['name']}.{entry['del_gen']}.del"), docs
                )
        changed = name is not None or bool(self._dirty_deletes)
        self._dirty_deletes.clear()
        if changed:
            self._write_manifest()
            for filename in stale:
                self._remove_file(filename)
        if name is not None and self.auto_merge:
            self.maybe_merge()
        return name

    def _flush_buffer(self) -> str | None:
        count = len(self._ids)
        if not count:
            return None
        name = f"seg_{self._next_segment:06d}"
        self._next_segment += 1
        final = os.path.join(self.path, name + ".seg")
        out = SegmentFile(final + ".tmp")
        try:
            self._stored.seal()
            write_stored(out, iter(self._stored.chunks))
            write_ids(out, self._ids)
            lens = self._lens
            for values in lens.values():
                if len(values) < count:
                    values.extend(array("I", bytes(4 * (count - len(values)))))
            postings = self._postings
            id_prefix = ID_FIELD + "\0"
            for doc, doc_id in enumerate(self._ids):
                postings[id_prefix + doc_id] = doc
            word_prefix = WORD_FIELD + "\0"
            keys = sorted(postings)
            keys += [word_prefix + word for word in self._words]
            keys.sort()
            terms = TermsWriter(out, lens)
            words = self._words
            cut = len(word_prefix)
            for key in keys:
                entry = postings.get(key)
                if entry is None:
                    terms.add_count(key, words[key[cut:]])
                elif isinstance(entry, int):
                    terms.add_term(key, [entry], [1], b"\0")
                else:
                    terms.add_term(key, entry[0].tolist(), entry[1].tolist(), entry[2])
            terms.finish()
            lens_fields = write_lens(out, lens)
            out.finish(
                {
                    "version": FORMAT,
                    "docs": count,
                    "terms": terms.terms,
                    "lens": lens_fields,
                    "fields": {
                        field: {"tokens": sum(lens[field]), "docs": self._field_docs[field]}
                        for field in lens_fields
                    },
                }
            )
        except BaseException:
            out.abort()
            raise
        os.replace(final + ".tmp", final)
        entry = {"name": name, "docs": count, "del_gen": 0, "deleted": 0}
        reader = SegmentReader(final)
        if self._buffer_deleted:
            dead = sorted(self._buffer_deleted)
            entry["del_gen"] = 1
            entry["deleted"] = len(dead)
            write_deletes(os.path.join(self.path, f"{name}.1.del"), dead)
            reader.set_deletes(dead)
        self._readers[name] = reader
        self._segments.append(entry)
        self._reset_buffer()
        return name

    def _write_manifest(self) -> None:
        manifest = {
            "format": FORMAT,
            "analyzer": self.analyzer.config(),
            "next_segment": self._next_segment,
            "segments": self._segments,
        }
        final = os.path.join(self.path, MANIFEST)
        tmp = final + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=1, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, final)

    def _remove_file(self, filename: str) -> None:
        try:
            os.remove(os.path.join(self.path, filename))
        except OSError:
            # On Windows a file that a reader still has open cannot be removed.
            # It is no longer in the manifest and is cleaned up by a later writer.
            pass

    def _remove_unreferenced(self) -> None:
        """Delete leftovers of a crashed commit or merge (files the manifest does not name)."""
        keep = set()
        for entry in self._segments:
            keep.add(entry["name"] + ".seg")
            if entry["del_gen"]:
                keep.add(f"{entry['name']}.{entry['del_gen']}.del")
        try:
            names = os.listdir(self.path)
        except OSError:
            return
        for filename in names:
            if _SEGMENT_FILE.match(filename) and filename not in keep:
                self._remove_file(filename)

    # -- merging ------------------------------------------------------------
    def segment_names(self) -> list[str]:
        return [entry["name"] for entry in self._segments]

    def force_merge(self) -> str | None:
        """Merge everything into one segment (also drops all deleted documents)."""
        self.commit()
        names = self.segment_names()
        if len(names) == 1 and not self._segments[0]["deleted"]:
            return names[0]
        if not names:
            return None
        return self.merge(names)

    def maybe_merge(self) -> list[tuple[list[str], str | None]]:
        """Apply the merge policy until it has nothing to do. Returns the merges done."""
        done = []
        factor = self.merge_factor
        while True:
            levels = [
                int(math.log(max(entry["docs"] - entry["deleted"], 1), factor) + 1e-9)
                for entry in self._segments
            ]
            run_start = None
            for i in range(len(levels) - factor + 1):
                if len(set(levels[i : i + factor])) == 1:
                    run_start = i
                    break
            if run_start is None:
                return done
            names = [entry["name"] for entry in self._segments[run_start : run_start + factor]]
            done.append((names, self.merge(names)))

    def merge(self, names: list[str]) -> str | None:
        """Merge adjacent segments into one. Returns its name (None if nothing was left)."""
        if self._ids or self._dirty_deletes:
            auto, self.auto_merge = self.auto_merge, False
            try:
                self.commit()
            finally:
                self.auto_merge = auto
        current = self.segment_names()
        if not names:
            raise ValueError("no segments named")
        if any(name not in current for name in names):
            raise ValueError(f"unknown segment in {names}")
        first = current.index(names[0])
        if current[first : first + len(names)] != list(names):
            raise ValueError("segments to merge must be next to each other, in index order")
        readers = [self._readers[name] for name in names]
        live = sum(r.num_docs - r.num_deleted for r in readers)
        new_name: str | None = None
        new_entry = None
        if live:
            new_name = f"seg_{self._next_segment:06d}"
            self._next_segment += 1
            final = os.path.join(self.path, new_name + ".seg")
            _merge_segments(readers, final)
            new_entry = {"name": new_name, "docs": live, "del_gen": 0, "deleted": 0}
        old_entries = self._segments[first : first + len(names)]
        self._segments[first : first + len(names)] = [new_entry] if new_entry else []
        if new_name:
            self._readers[new_name] = SegmentReader(os.path.join(self.path, new_name + ".seg"))
        self._write_manifest()
        for entry in old_entries:
            self._readers.pop(entry["name"]).close()
            self._remove_file(entry["name"] + ".seg")
            if entry["del_gen"]:
                self._remove_file(f"{entry['name']}.{entry['del_gen']}.del")
        return new_name


def _term_stream(reader: SegmentReader, order: int) -> Iterator[tuple[bytes, int, tuple]]:
    for key, info in reader.iter_terms():
        yield key, order, info


def _merge_segments(readers: list[SegmentReader], final: str) -> None:
    """Write one segment holding the live documents of ``readers``, in order."""
    # 1. New document numbers. remap[i] is None when segment i has no deletes
    #    (then new = old + base), else a list with -1 for dropped documents.
    bases: list[int] = []
    remaps: list[list[int] | None] = []
    total = 0
    broken = bool(faults.ACTIVE) and "merge_remap" in faults.ACTIVE
    for reader in readers:
        bases.append(total)
        if reader.deleted is None:
            remaps.append(None)
            total += reader.num_docs
        else:
            remap = []
            new = total
            for old, dead in enumerate(reader.deleted):
                if dead:
                    remap.append(-1)
                else:
                    # planted bug: keeps the gap of the dropped documents
                    remap.append(total + old if broken else new)
                    new += 1
            remaps.append(remap)
            total = new
    out = SegmentFile(final + ".tmp")
    try:
        # 2. Stored documents and ids. Chunks of segments without deletes are
        #    copied as they are; others are re-packed without the dead documents.
        ids: list[str] = []
        stored = StoredWriter()

        def chunks() -> Iterator[tuple[int, bytes]]:
            for reader, remap in zip(readers, remaps, strict=True):
                if remap is None:
                    stored.seal()
                    yield from stored.chunks
                    stored.chunks.clear()
                    yield from reader.stored_chunks()
                    ids.extend(reader.doc_id(doc) for doc in range(reader.num_docs))
                else:
                    for doc, new in enumerate(remap):
                        if new >= 0:
                            doc_id, fields = reader.document(doc)
                            ids.append(doc_id)
                            stored.add(doc_id, fields)
                            if stored.chunks:
                                yield from stored.chunks
                                stored.chunks.clear()
            stored.seal()
            yield from stored.chunks

        write_stored(out, chunks())
        write_ids(out, ids)

        # 3. Field lengths.
        field_names = sorted({name for reader in readers for name in reader.lens})
        lens: dict[str, array] = {}
        field_docs: dict[str, int] = {}
        for name in field_names:
            merged = array("I")
            for reader, remap in zip(readers, remaps, strict=True):
                source = reader.lens.get(name)
                if source is None:
                    source = array("I", bytes(4 * reader.num_docs))
                if remap is None:
                    merged.extend(source)
                else:
                    merged.extend(
                        array(
                            "I",
                            [length for length, new in zip(source, remap, strict=True) if new >= 0],
                        )
                    )
            lens[name] = merged
            field_docs[name] = sum(1 for length in merged if length)

        # 4. Terms: a k-way merge of the sorted dictionaries. Postings of one
        #    term are concatenated in segment order, so documents stay sorted.
        terms = TermsWriter(out, lens)
        streams = [_term_stream(reader, order) for order, reader in enumerate(readers)]
        word_prefix = (WORD_FIELD + "\0").encode("utf-8")
        current_key: bytes | None = None
        docs: list[int] = []
        tfs: list[int] = []
        pos = bytearray()
        count = 0

        def emit() -> None:
            key = current_key.decode("utf-8")  # type: ignore[union-attr]
            if current_key.startswith(word_prefix):  # type: ignore[union-attr]
                terms.add_count(key, count)
            elif docs:
                terms.add_term(key, docs, tfs, pos)

        for key, order, info in heapq.merge(*streams):
            if key != current_key:
                if current_key is not None:
                    emit()
                current_key = key
                docs = []
                tfs = []
                pos = bytearray()
                count = 0
            if not info[2]:
                count += info[0]
                continue
            reader = readers[order]
            remap = remaps[order]
            base = bases[order]
            for block_docs, block_tfs, raw in reader.postings(info).blocks_with_positions():
                if remap is None:
                    docs.extend([doc + base for doc in block_docs])
                    tfs.extend(block_tfs)
                    pos += raw
                else:
                    p = 0
                    for doc, tf in zip(block_docs, block_tfs, strict=True):
                        end = skip_varints(raw, p, tf)
                        new = remap[doc]
                        if new >= 0:
                            docs.append(new)
                            tfs.append(tf)
                            pos += raw[p:end]
                        p = end
        if current_key is not None:
            emit()
        terms.finish()
        lens_fields = write_lens(out, lens)
        out.finish(
            {
                "version": FORMAT,
                "docs": total if not broken else len(ids),
                "terms": terms.terms,
                "lens": lens_fields,
                "fields": {
                    name: {"tokens": sum(lens[name]), "docs": field_docs[name]}
                    for name in lens_fields
                },
            }
        )
    except BaseException:
        out.abort()
        raise
    os.replace(final + ".tmp", final)


class IndexReader:
    """A point-in-time, read-only view of an index."""

    def __init__(self, path: str) -> None:
        self.path = path
        manifest = _read_manifest(path)
        self.analyzer = Analyzer.from_config(manifest["analyzer"])
        self.segments: list[SegmentReader] = []
        try:
            for entry in manifest["segments"]:
                try:
                    self.segments.append(_open_segment(path, entry))
                except IndexCorruptError as exc:
                    if os.path.exists(os.path.join(path, entry["name"] + ".seg")):
                        raise
                    # A writer merged this segment away between our reading the
                    # manifest and opening the file. Not corruption: ask to retry.
                    raise IndexError_(
                        f"index {path} changed while it was being opened; try again"
                    ) from exc
        except BaseException:
            self.close()
            raise
        self.bases: list[int] = []
        total = 0
        for segment in self.segments:
            self.bases.append(total)
            total += segment.num_docs
        self.max_doc = total
        self.num_deleted = sum(segment.num_deleted for segment in self.segments)
        self.num_docs = total - self.num_deleted
        # Collection statistics per field, summed over segments. Like Lucene,
        # deleted documents still count until a merge removes them.
        self.field_tokens: dict[str, int] = {}
        self.field_docs: dict[str, int] = {}
        for segment in self.segments:
            for name, stats in segment.fields.items():
                self.field_tokens[name] = self.field_tokens.get(name, 0) + stats["tokens"]
                self.field_docs[name] = self.field_docs.get(name, 0) + stats["docs"]
        self.fields = sorted(self.field_tokens)

    def __enter__(self) -> IndexReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        for segment in self.segments:
            segment.close()

    def doc_freq(self, field: str, term: str) -> int:
        """In how many documents (of all segments) the term occurs in the field."""
        key = (field + "\0" + term).encode("utf-8")
        total = 0
        for segment in self.segments:
            info = segment.lookup(key)
            if info is not None:
                total += info[0]
        return total

    def locate(self, doc: int) -> tuple[SegmentReader, int]:
        """Map an index-wide document number to (segment, number inside it)."""
        if not 0 <= doc < self.max_doc:
            raise IndexError(f"document {doc} does not exist")
        lo, hi = 0, len(self.bases) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.bases[mid] <= doc:
                lo = mid
            else:
                hi = mid - 1
        return self.segments[lo], doc - self.bases[lo]

    def doc_id(self, doc: int) -> str:
        segment, local = self.locate(doc)
        return segment.doc_id(local)

    def document(self, doc: int) -> tuple[str, dict[str, str]]:
        segment, local = self.locate(doc)
        return segment.document(local)

    def size_bytes(self) -> int:
        return sum(segment.size_bytes() for segment in self.segments)

    def verify(self) -> list[str]:
        problems: list[str] = []
        for segment in self.segments:
            problems.extend(segment.verify())
        return problems
