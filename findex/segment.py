"""The on-disk segment: one immutable file that is a complete small index.

A segment is written once and never changed. Adding documents makes new
segments; merging reads several and writes one bigger one; deleting only
writes a small side file listing dead document numbers. Because nothing is
edited in place, a reader never sees a half-written index.

Layout of ``seg_NNNNNN.seg``::

    magic
    stored    the original documents, JSON, zlib-compressed in chunks
    storedidx (documents in chunk, chunk bytes) for every chunk
    ids       external document ids, for cheap id lookup of results
    pos       term positions, one run per postings block
    doc       per term: skip table, then blocks of (doc gaps, term counts)
    dict      the sorted term dictionary, front-coded in blocks of 32
    dictidx   first term and offset of every dictionary block (kept in RAM)
    lens      field length of every document, 4 bytes each (kept in RAM)
    footer    JSON: section offsets, sizes, CRC32s and collection statistics

Postings of a term are cut into blocks of 128 documents. The skip table
stores each block's last document number and byte sizes, so a reader looking
for document 90,000 can binary-search the table and decode one block instead
of all of them. Inside a block the document gaps and the term counts are two
separate runs, so membership tests never decode counts, and positions live in
their own section so ranking never touches them.
"""

from __future__ import annotations

import json
import mmap
import os
import sys
import zlib
from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from itertools import accumulate

from findex import faults
from findex.codec import (
    CodecError,
    decode_run,
    decode_varint,
    decode_varints,
    encode_varint,
    encode_varints,
    skip_varints,
)

MAGIC = b"FINDEX\x00\x01"
END_MAGIC = b"FDXE"
DELETE_MAGIC = b"FDXD"
BLOCK = 128  # postings per block
DICT_BLOCK = 32  # terms per dictionary block
STORED_CHUNK = 16 * 1024  # raw bytes of stored documents per compressed chunk
MAX_CHUNK_BYTES = 1 << 30  # refuse to unpack more than this from one chunk
END = 0x7FFFFFFF  # "no more documents"
MAX_DOCS = END - 1

ID_FIELD = "_id"  # hidden field: one term per document, its external id
WORD_FIELD = "_w"  # hidden field: unstemmed words with counts, for suggestions

_INF = float("inf")

# (df, doc_off, doc_len, pos_off, pos_len, frontier)
TermInfo = tuple[int, int, int, int, int, tuple[int, ...]]


class IndexCorruptError(Exception):
    """A file of the index is damaged or is not an index file."""


def _varint(value: int) -> bytes:
    out = bytearray()
    encode_varint(value, out)
    return bytes(out)


def _le_bytes(values: array) -> bytes:
    if sys.byteorder == "big":
        values = array(values.typecode, values)
        values.byteswap()
    return values.tobytes()


def _le_array(data: bytes) -> array:
    values = array("I")
    values.frombytes(data)
    if sys.byteorder == "big":
        values.byteswap()
    return values


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


class SegmentFile:
    """Writes sections one after another and remembers where each one is."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._file = open(path, "wb")  # noqa: SIM115 - closed in finish()/abort()
        self._file.write(MAGIC)
        self._offset = len(MAGIC)
        self.sections: dict[str, list[int]] = {}
        self._current: str | None = None

    def begin(self, name: str) -> None:
        if self._current is not None:
            raise RuntimeError("previous section was not ended")
        self._current = name
        self.sections[name] = [self._offset, 0, 0]

    def write(self, data: bytes | bytearray) -> None:
        entry = self.sections[self._current]  # type: ignore[index]
        self._file.write(data)
        entry[1] += len(data)
        entry[2] = zlib.crc32(data, entry[2])
        self._offset += len(data)

    def end(self) -> None:
        self._current = None

    def section(self, name: str, data: bytes | bytearray) -> None:
        self.begin(name)
        self.write(data)
        self.end()

    def finish(self, meta: dict[str, object]) -> None:
        footer = dict(meta)
        footer["sections"] = self.sections
        blob = json.dumps(footer, sort_keys=True).encode("utf-8")
        self._file.write(blob)
        self._file.write(len(blob).to_bytes(8, "little"))
        self._file.write(zlib.crc32(blob).to_bytes(4, "little"))
        self._file.write(END_MAGIC)
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()

    def abort(self) -> None:
        self._file.close()
        try:
            os.remove(self.path)
        except OSError:
            pass


def _encode_block(docs: list[int], tfs: list[int], base: int) -> bytes:
    gaps = [b - a for a, b in zip(docs, docs[1:], strict=False)]
    gaps.insert(0, docs[0] - base)
    doc_bytes = encode_varints(gaps)
    return _varint(len(doc_bytes)) + doc_bytes + encode_varints(tfs)


def impact_frontier(docs: list[int], tfs: list[int], lens: array) -> list[int]:
    """The (term count, field length) pairs that could give a term's best score.

    BM25 grows with the term count and shrinks with the field length, so a
    posting can only hold the maximum score if no other posting has both a
    count at least as high and a length at least as short. Those "undominated"
    pairs are stored with the term. At query time the best possible score of
    the term in this segment is the maximum over this short list, for any
    BM25 settings and any average length. MaxScore needs exactly that bound.
    """
    if len(docs) == 1:
        return [tfs[0], lens[docs[0]]]
    best: dict[int, int] = {}
    get = best.get
    for doc, tf in zip(docs, tfs, strict=True):
        length = lens[doc]
        if get(tf, _INF) > length:
            best[tf] = length
    frontier: list[int] = []
    shortest = _INF
    for tf in sorted(best, reverse=True):
        if best[tf] < shortest:
            shortest = best[tf]
            frontier += (tf, best[tf])
    return frontier


class TermsWriter:
    """Writes the dictionary and postings. Terms must arrive in sorted order.

    Positions are streamed straight into the open ``pos`` section; the
    smaller ``doc`` and ``dict`` sections are built in memory and written by
    ``finish``.
    """

    def __init__(self, out: SegmentFile, lens: dict[str, array]) -> None:
        self._out = out
        self._lens = lens
        self._doc = bytearray()
        self._dict = bytearray()
        self._index = bytearray()
        self._block: list[bytes] = []
        self._block_doc_off = 0
        self._block_pos_off = 0
        self._prev_key = b""
        self._pos_off = 0
        self.terms = 0
        out.begin("pos")

    def add_term(self, key: str, docs: list[int], tfs: list[int], pos: bytes | bytearray) -> None:
        """Add one term with all its postings (documents ascending)."""
        df = len(docs)
        doc_start = len(self._doc)
        pos_start = self._pos_off
        if df <= BLOCK:
            self._doc += _encode_block(docs, tfs, -1)
        else:
            one_byte_each = len(pos) == sum(tfs)
            skip: list[int] = []
            blocks: list[bytes] = []
            prev_last = -1
            p = 0
            for start in range(0, df, BLOCK):
                block_docs = docs[start : start + BLOCK]
                block_tfs = tfs[start : start + BLOCK]
                encoded = _encode_block(block_docs, block_tfs, prev_last)
                count = sum(block_tfs)
                end = p + count if one_byte_each else skip_varints(pos, p, count)
                skip += (block_docs[-1] - prev_last, len(encoded), end - p)
                prev_last = block_docs[-1]
                p = end
                blocks.append(encoded)
            skip_bytes = encode_varints(skip)
            self._doc += _varint(len(skip_bytes))
            self._doc += skip_bytes
            self._doc += b"".join(blocks)
        self._out.write(pos)
        self._pos_off += len(pos)

        lens = self._lens.get(key.partition("\0")[0])
        frontier = impact_frontier(docs, tfs, lens) if lens is not None else []
        body = [df, len(self._doc) - doc_start, len(pos), len(frontier) // 2]
        body += frontier
        self._entry(key.encode("utf-8"), encode_varints(body), doc_start, pos_start)

    def add_count(self, key: str, count: int) -> None:
        """Add a dictionary-only entry (used for the suggestion words)."""
        self._entry(key.encode("utf-8"), encode_varints([count, 0]), len(self._doc), self._pos_off)

    def _entry(self, key: bytes, body: bytes, doc_start: int, pos_start: int) -> None:
        if self.terms and key <= self._prev_key:
            raise ValueError("terms must be added in strictly increasing order")
        if not self._block:
            self._block_doc_off = doc_start
            self._block_pos_off = pos_start
            encode_varint(len(key), self._index)
            self._index += key
            encode_varint(len(self._dict), self._index)
            shared = 0
        else:
            prev = self._prev_key
            limit = min(len(prev), len(key))
            shared = 0
            while shared < limit and prev[shared] == key[shared]:
                shared += 1
        self._block.append(encode_varints([shared, len(key) - shared]) + key[shared:] + body)
        self._prev_key = key
        self.terms += 1
        if len(self._block) == DICT_BLOCK:
            self._flush_block()

    def _flush_block(self) -> None:
        if self._block:
            header = encode_varints([len(self._block), self._block_doc_off, self._block_pos_off])
            self._dict += header
            self._dict += b"".join(self._block)
            self._block = []

    def finish(self) -> None:
        self._flush_block()
        self._out.end()  # pos
        self._out.section("doc", self._doc)
        self._out.section("dict", self._dict)
        self._out.section("dictidx", self._index)


class StoredWriter:
    """Collects original documents into compressed chunks."""

    def __init__(self) -> None:
        self.chunks: list[tuple[int, bytes]] = []
        self._pending: list[list[object]] = []
        self._pending_bytes = 0

    def add(self, doc_id: str, fields: dict[str, str]) -> None:
        self._pending.append([doc_id, fields])
        self._pending_bytes += len(doc_id) + sum(len(k) + len(v) for k, v in fields.items())
        if self._pending_bytes >= STORED_CHUNK:
            self.seal()

    def seal(self) -> None:
        if self._pending:
            raw = json.dumps(self._pending, ensure_ascii=False, separators=(",", ":"))
            self.chunks.append((len(self._pending), zlib.compress(raw.encode("utf-8"), 6)))
            self._pending = []
            self._pending_bytes = 0


def write_stored(out: SegmentFile, chunks: Iterator[tuple[int, bytes]]) -> None:
    """Write the ``stored`` and ``storedidx`` sections from (count, bytes) chunks."""
    index: list[int] = []
    out.begin("stored")
    for count, blob in chunks:
        out.write(blob)
        index += (count, len(blob))
    out.end()
    out.section("storedidx", encode_varints(index))


def write_ids(out: SegmentFile, ids: list[str]) -> None:
    offsets = array("I", [0])
    blob = bytearray()
    for doc_id in ids:
        blob += doc_id.encode("utf-8")
        offsets.append(len(blob))
    out.begin("ids")
    out.write(_le_bytes(offsets))
    out.write(blob)
    out.end()


def write_lens(out: SegmentFile, lens: dict[str, array]) -> list[str]:
    names = sorted(lens)
    out.begin("lens")
    for name in names:
        out.write(_le_bytes(lens[name]))
    out.end()
    return names


def write_deletes(path: str, docs: list[int]) -> None:
    """Atomically write the list of deleted document numbers of one segment."""
    body = (
        DELETE_MAGIC
        + _varint(len(docs))
        + encode_varints([b - a for a, b in zip([-1, *docs], docs, strict=False)])
    )
    data = body + zlib.crc32(body).to_bytes(4, "little")
    tmp = path + ".tmp"
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read_deletes(path: str) -> list[int]:
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise IndexCorruptError(f"cannot read delete file {path}: {exc.strerror}") from None
    body, crc = data[:-4], data[-4:]
    if len(data) < 9 or body[:4] != DELETE_MAGIC or zlib.crc32(body).to_bytes(4, "little") != crc:
        raise IndexCorruptError(f"delete file {path} is damaged (checksum mismatch)")
    try:
        count, pos = decode_varint(body, 4)
        gaps, _ = decode_varints(body, pos, count)
    except CodecError as exc:
        raise IndexCorruptError(f"delete file {path} is damaged ({exc})") from None
    return list(accumulate(gaps, initial=-1))[1:]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class Postings:
    """A cursor over one term's postings in one segment.

    ``doc`` is the current document number, -1 before the first ``next()``
    and ``END`` after the last. ``advance(target)`` jumps to the first
    document >= target using the skip table.
    """

    __slots__ = (
        "doc",
        "df",
        "_mm",
        "_nblk",
        "_last",
        "_boff",
        "_poff",
        "_blk",
        "_docs",
        "_n",
        "_i",
        "_tfraw",
        "_tfs",
        "_pos",
        "_pstart",
        "_counters",
        "_find_block",
    )

    def __init__(self, mm: mmap.mmap, info: TermInfo, counters: list[int] | None = None) -> None:
        df, doc_off, doc_len, pos_off, pos_len, _ = info
        self.df = df
        self._mm = mm
        self._counters = counters
        if df <= BLOCK:
            self._nblk = 1
            self._last = None
            self._boff = (doc_off, doc_off + doc_len)
            self._poff = (pos_off, pos_off + pos_len)
        else:
            nblk = (df + BLOCK - 1) // BLOCK
            skip_len, p = decode_varint(mm, doc_off)
            skip = decode_run(mm[p : p + skip_len], 3 * nblk)
            self._nblk = nblk
            self._last = list(accumulate(skip[0::3], initial=-1))[1:]
            self._boff = list(accumulate(skip[1::3], initial=p + skip_len))
            self._poff = list(accumulate(skip[2::3], initial=pos_off))
        self._find_block = (
            bisect_right if faults.ACTIVE and "skip_off_by_one" in faults.ACTIVE else bisect_left
        )
        self.doc = -1
        self._blk = -1
        self._docs: list[int] = []
        self._n = 0
        self._i = 0
        self._tfraw = b""
        self._tfs: list[int] | None = None
        self._pos: list[int] | None = None
        self._pstart: list[int] = []

    def _load(self, b: int) -> None:
        raw = self._mm[self._boff[b] : self._boff[b + 1]]
        n = BLOCK if b < self._nblk - 1 else self.df - b * BLOCK
        doc_len = raw[0]
        p = 1
        if doc_len >= 0x80:
            doc_len, p = decode_varint(raw, 0)
        if doc_len == n:
            gaps = list(raw[p : p + n])
        else:
            gaps, _ = decode_varints(raw, p, n)
        gaps[0] += self._last[b - 1] if b else -1  # type: ignore[index]
        self._docs = list(accumulate(gaps))
        self._n = n
        self._blk = b
        self._tfraw = raw[p + doc_len :]
        self._tfs = None
        self._pos = None
        if self._counters is not None:
            self._counters[0] += 1

    def next(self) -> int:
        i = self._i + 1
        if i < self._n:
            self._i = i
            doc = self.doc = self._docs[i]
            return doc
        b = self._blk + 1
        if b >= self._nblk:
            self._n = 0
            self.doc = END
            return END
        self._load(b)
        self._i = 0
        doc = self.doc = self._docs[0]
        return doc

    def advance(self, target: int) -> int:
        """Move to the first document >= ``target`` (``target`` must be > ``doc``)."""
        if self.doc == END:
            return END
        docs = self._docs
        if self._n and target <= docs[-1]:
            i = bisect_left(docs, target, self._i + 1)
        else:
            if self._last is None:
                b = self._blk + 1
            else:
                # The skip table: first block whose last document is >= target.
                b = self._find_block(self._last, target, self._blk + 1)
            if b >= self._nblk:
                self._n = 0
                self.doc = END
                return END
            self._load(b)
            docs = self._docs
            i = bisect_left(docs, target)
            if i >= self._n:
                # Only possible in the single block of a short list.
                self._n = 0
                self.doc = END
                return END
        self._i = i
        doc = self.doc = docs[i]
        return doc

    def tf(self) -> int:
        tfs = self._tfs
        if tfs is None:
            tfs = self._tfs = decode_run(self._tfraw, self._n)
        return tfs[self._i]

    def positions(self) -> list[int]:
        """Token positions of the term in the current document."""
        if self._pos is None:
            if self._tfs is None:
                self._tfs = decode_run(self._tfraw, self._n)
            b = self._blk
            raw = self._mm[self._poff[b] : self._poff[b + 1]]
            self._pstart = list(accumulate(self._tfs, initial=0))
            self._pos = decode_run(raw, self._pstart[-1])
        i = self._i
        return list(accumulate(self._pos[self._pstart[i] : self._pstart[i + 1]]))

    def blocks(self) -> Iterator[tuple[list[int], list[int]]]:
        """Yield (documents, term counts) block by block, from the start."""
        for b in range(self._nblk):
            self._load(b)
            yield self._docs, decode_run(self._tfraw, self._n)

    def blocks_with_positions(self) -> Iterator[tuple[list[int], list[int], bytes]]:
        """Like ``blocks`` plus the still-encoded positions of each block."""
        for b in range(self._nblk):
            self._load(b)
            raw = self._mm[self._poff[b] : self._poff[b + 1]]
            yield self._docs, decode_run(self._tfraw, self._n), raw


class BlockReader:
    """Hands out a term's postings in document-number windows, whole slices at a time.

    ``next_doc`` is the first document not handed out yet (``END`` when done).
    """

    __slots__ = ("next_doc", "_p", "_i")

    def __init__(self, postings: Postings) -> None:
        self._p = postings
        postings._load(0)
        self._i = 0
        self.next_doc = postings._docs[0]

    def take(self, limit: int) -> list[tuple[list[int], list[int]]]:
        """All unread postings with document < ``limit`` as (documents, term counts) slices."""
        p = self._p
        out = []
        while True:
            docs = p._docs
            i = self._i
            tfs = p._tfs
            if tfs is None:
                tfs = p._tfs = decode_run(p._tfraw, p._n)
            if docs[-1] < limit:
                out.append((docs[i:], tfs[i:]) if i else (docs, tfs))
                b = p._blk + 1
                if b >= p._nblk:
                    self.next_doc = END
                    return out
                p._load(b)
                self._i = 0
                if p._docs[0] >= limit:
                    self.next_doc = p._docs[0]
                    return out
            else:
                j = bisect_left(docs, limit, i)
                if j > i:
                    out.append((docs[i:j], tfs[i:j]))
                self._i = j
                self.next_doc = docs[j]
                return out


class SegmentReader:
    """Read-only view of one segment file (memory-mapped)."""

    def __init__(self, path: str, deletes: list[int] | None = None) -> None:
        self.path = path
        self.name = os.path.basename(path)[: -len(".seg")]
        try:
            self._file = open(path, "rb")  # noqa: SIM115 - closed in close()
        except OSError as exc:
            raise IndexCorruptError(f"cannot open segment {path}: {exc.strerror}") from None
        try:
            size = os.fstat(self._file.fileno()).st_size
            if size < len(MAGIC) + 16:
                raise IndexCorruptError(f"segment {path} is too short to be a segment file")
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError, IndexCorruptError) as exc:
            self._file.close()
            if isinstance(exc, IndexCorruptError):
                raise
            raise IndexCorruptError(f"cannot map segment {path}: {exc}") from None
        try:
            self._open(size)
        except BaseException:
            self.close()
            raise

    def _open(self, size: int) -> None:
        mm = self._mm
        path = self.path
        if mm[: len(MAGIC)] != MAGIC or mm[size - 4 : size] != END_MAGIC:
            raise IndexCorruptError(f"{path} is not a findex segment (bad magic bytes)")
        footer_len = int.from_bytes(mm[size - 16 : size - 8], "little")
        footer_crc = int.from_bytes(mm[size - 8 : size - 4], "little")
        start = size - 16 - footer_len
        if start < len(MAGIC):
            raise IndexCorruptError(f"segment {path} has a damaged footer")
        blob = mm[start : size - 16]
        if zlib.crc32(blob) != footer_crc:
            raise IndexCorruptError(f"segment {path} has a damaged footer (checksum mismatch)")
        try:
            footer = json.loads(blob)
            self.sections: dict[str, list[int]] = footer["sections"]
            self.num_docs: int = footer["docs"]
            self.fields: dict[str, dict[str, int]] = footer["fields"]
            self.num_terms: int = footer["terms"]
            lens_fields: list[str] = footer["lens"]
            for name in ("stored", "storedidx", "ids", "pos", "doc", "dict", "dictidx", "lens"):
                off, length, _ = self.sections[name]
                if off < len(MAGIC) or off + length > start:
                    raise ValueError("section outside the file")
        except (ValueError, KeyError, TypeError) as exc:
            raise IndexCorruptError(f"segment {path} has a damaged footer ({exc})") from None
        self._footer_start = start
        n = self.num_docs
        try:
            # Field lengths.
            off, length, _ = self.sections["lens"]
            if length != 4 * n * len(lens_fields):
                raise ValueError("length table has the wrong size")
            self.lens: dict[str, array] = {}
            for i, name in enumerate(lens_fields):
                self.lens[name] = _le_array(mm[off + 4 * n * i : off + 4 * n * (i + 1)])
            # Dictionary block index.
            off, length, _ = self.sections["dictidx"]
            raw = mm[off : off + length]
            self._index_keys: list[bytes] = []
            self._index_offs: list[int] = []
            p = 0
            dict_off = self.sections["dict"][0]
            while p < len(raw):
                key_len, p = decode_varint(raw, p)
                self._index_keys.append(raw[p : p + key_len])
                p += key_len
                block_off, p = decode_varint(raw, p)
                self._index_offs.append(dict_off + block_off)
            self._index_offs.append(dict_off + self.sections["dict"][1])
            # Stored-field chunk index.
            off, length, _ = self.sections["storedidx"]
            raw = mm[off : off + length]
            values: list[int] = []
            p = 0
            while p < len(raw):
                value, p = decode_varint(raw, p)
                values.append(value)
            self._chunk_first = list(accumulate(values[0::2], initial=0))
            self._chunk_off = list(accumulate(values[1::2], initial=self.sections["stored"][0]))
            if self._chunk_first[-1] != n:
                raise ValueError("stored documents do not match the document count")
            # External ids.
            off, length, _ = self.sections["ids"]
            self._id_offsets = _le_array(mm[off : off + 4 * (n + 1)])
            self._id_base = off + 4 * (n + 1)
        except (ValueError, CodecError, IndexError) as exc:
            raise IndexCorruptError(f"segment {path} is damaged ({exc})") from None
        self._doc_base = self.sections["doc"][0]
        self._pos_base = self.sections["pos"][0]
        self._block_cache: dict[
            int, tuple[list[tuple[bytes, TermInfo]], dict[bytes, TermInfo]]
        ] = {}
        self._chunk_cache: tuple[int, list[list[object]]] | None = None
        self.deleted: bytearray | None = None
        self.num_deleted = 0

    # -- deletes ----------------------------------------------------------
    def set_deletes(self, docs: list[int]) -> None:
        if not docs:
            self.deleted = None
            self.num_deleted = 0
            return
        if docs[-1] >= self.num_docs:
            raise IndexCorruptError(
                f"delete list of {self.name} names a document that does not exist"
            )
        bitmap = bytearray(self.num_docs)
        for doc in docs:
            bitmap[doc] = 1
        self.deleted = bitmap
        self.num_deleted = len(docs)

    # -- dictionary ---------------------------------------------------------
    def _block(self, i: int, cache: bool = True):
        cached = self._block_cache.get(i)
        if cached is not None:
            return cached
        raw = self._mm[self._index_offs[i] : self._index_offs[i + 1]]
        try:
            (count, doc_off, pos_off), p = decode_varints(raw, 0, 3)
            doc_off += self._doc_base
            pos_off += self._pos_base
            entries: list[tuple[bytes, TermInfo]] = []
            key = b""
            for _ in range(count):
                (shared, suffix_len), p = decode_varints(raw, p, 2)
                key = key[:shared] + raw[p : p + suffix_len]
                p += suffix_len
                (df, doc_len), p = decode_varints(raw, p, 2)
                if doc_len:
                    (pos_len, pairs), p = decode_varints(raw, p, 2)
                    frontier, p = decode_varints(raw, p, 2 * pairs)
                    entries.append((key, (df, doc_off, doc_len, pos_off, pos_len, tuple(frontier))))
                    doc_off += doc_len
                    pos_off += pos_len
                else:
                    entries.append((key, (df, doc_off, 0, pos_off, 0, ())))
        except CodecError as exc:
            raise IndexCorruptError(
                f"segment {self.path} has a damaged dictionary ({exc})"
            ) from None
        result = (entries, dict(entries))
        if cache:
            if len(self._block_cache) >= 2048:
                self._block_cache.clear()
            self._block_cache[i] = result
        return result

    def lookup(self, key: bytes) -> TermInfo | None:
        """Find one term: binary search the in-memory index, decode one block."""
        i = bisect_right(self._index_keys, key) - 1
        if i < 0:
            return None
        return self._block(i)[1].get(key)

    def iter_terms(self, prefix: bytes = b"") -> Iterator[tuple[bytes, TermInfo]]:
        """All dictionary entries whose key starts with ``prefix``, in order."""
        first = max(bisect_right(self._index_keys, prefix) - 1, 0)
        one_block = bool(faults.ACTIVE) and "prefix_first_block" in faults.ACTIVE
        for i in range(first, len(self._index_keys)):
            for key, info in self._block(i, cache=False)[0]:
                if key < prefix:
                    continue
                if not key.startswith(prefix):
                    return
                yield key, info
            if one_block:
                return

    def postings(self, info: TermInfo, counters: list[int] | None = None) -> Postings:
        return Postings(self._mm, info, counters)

    # -- stored documents ---------------------------------------------------
    def doc_id(self, doc: int) -> str:
        offsets = self._id_offsets
        base = self._id_base
        return self._mm[base + offsets[doc] : base + offsets[doc + 1]].decode("utf-8")

    def _chunk(self, c: int) -> list[list[object]]:
        cached = self._chunk_cache
        if cached is not None and cached[0] == c:
            return cached[1]
        blob = self._mm[self._chunk_off[c] : self._chunk_off[c + 1]]
        try:
            unpacker = zlib.decompressobj()
            raw = unpacker.decompress(blob, MAX_CHUNK_BYTES)
            if unpacker.unconsumed_tail:
                raise ValueError(f"chunk unpacks to more than {MAX_CHUNK_BYTES} bytes")
            docs = json.loads(raw)
        except (zlib.error, ValueError) as exc:
            raise IndexCorruptError(
                f"segment {self.path} has a damaged stored-document chunk ({exc})"
            ) from None
        self._chunk_cache = (c, docs)
        return docs

    def document(self, doc: int) -> tuple[str, dict[str, str]]:
        """The external id and original field texts of one document."""
        if not 0 <= doc < self.num_docs:
            raise IndexError(f"document {doc} is not in segment {self.name}")
        c = bisect_right(self._chunk_first, doc) - 1
        doc_id, fields = self._chunk(c)[doc - self._chunk_first[c]]
        return doc_id, fields  # type: ignore[return-value]

    def stored_chunks(self) -> Iterator[tuple[int, bytes]]:
        """Raw (document count, compressed bytes) chunks, for merging."""
        for c in range(len(self._chunk_first) - 1):
            count = self._chunk_first[c + 1] - self._chunk_first[c]
            yield count, self._mm[self._chunk_off[c] : self._chunk_off[c + 1]]

    # -- integrity ----------------------------------------------------------
    def verify(self) -> list[str]:
        """Recompute every section checksum. Returns a list of problems (empty = fine)."""
        problems = []
        for name, (off, length, crc) in sorted(self.sections.items()):
            actual = 0
            step = 1 << 20
            for start in range(off, off + length, step):
                actual = zlib.crc32(self._mm[start : min(start + step, off + length)], actual)
            if actual != crc:
                problems.append(
                    f"{self.name}: section '{name}' at offset {off} fails its checksum "
                    f"(stored {crc:08x}, computed {actual:08x})"
                )
        return problems

    def size_bytes(self) -> int:
        return len(self._mm)

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None and not mm.closed:
            mm.close()
        if not self._file.closed:
            self._file.close()
