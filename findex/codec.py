"""Variable-byte integer codec used for every list in a segment file.

A non-negative integer is cut into 7-bit groups, lowest group first. Every
byte except the last has its top bit set, which means "more bytes follow".
Small numbers therefore take one byte, and a sorted list of document numbers
is stored as the gaps between neighbours, which are small.

Two shortcuts keep pure Python fast enough to be usable:

* If every value in a list is below 128, the encoded form is simply
  ``bytes(values)``.
* If an encoded run has exactly as many bytes as it has values, every value
  must be one byte, so ``list(buffer)`` decodes it at C speed.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from findex import faults


class CodecError(ValueError):
    """Raised when bytes on disk cannot be decoded."""


def encode_varint(value: int, out: bytearray) -> None:
    """Append one integer to ``out``."""
    if value < 0:
        raise ValueError(f"cannot encode a negative number ({value})")
    if faults.ACTIVE and "varint_boundary" in faults.ACTIVE:
        while value > 0x80:  # planted bug: should be >=
            out.append((value & 0x7F) | 0x80)
            value >>= 7
        out.append(value & 0x7F)
        return
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


def encode_varints(values: Sequence[int]) -> bytes:
    """Encode a whole list. Uses the one-byte shortcut when it applies."""
    if not values:
        return b""
    if not (faults.ACTIVE and "varint_boundary" in faults.ACTIVE):
        low, high = min(values), max(values)
        if low < 0:
            raise ValueError(f"cannot encode a negative number ({low})")
        if high < 0x80:
            return bytes(values)
    out = bytearray()
    for value in values:
        encode_varint(value, out)
    return bytes(out)


def decode_varint(buf: bytes, pos: int = 0) -> tuple[int, int]:
    """Decode one integer at ``pos``. Returns ``(value, next_position)``."""
    try:
        byte = buf[pos]
        pos += 1
        if byte < 0x80:
            return byte, pos
        value = byte & 0x7F
        shift = 7
        while True:
            byte = buf[pos]
            pos += 1
            if byte < 0x80:
                return value | (byte << shift), pos
            value |= (byte & 0x7F) << shift
            shift += 7
            if shift > 63:
                raise CodecError("variable-byte integer is longer than 9 bytes")
    except IndexError:
        raise CodecError("variable-byte integer runs past the end of the data") from None


def decode_varints(buf: bytes, pos: int, count: int) -> tuple[list[int], int]:
    """Decode ``count`` integers starting at ``pos``."""
    out: list[int] = []
    append = out.append
    try:
        for _ in range(count):
            byte = buf[pos]
            pos += 1
            if byte < 0x80:
                append(byte)
                continue
            value = byte & 0x7F
            shift = 7
            while True:
                byte = buf[pos]
                pos += 1
                if byte < 0x80:
                    append(value | (byte << shift))
                    break
                value |= (byte & 0x7F) << shift
                shift += 7
                if shift > 63:
                    raise CodecError("variable-byte integer is longer than 9 bytes")
    except IndexError:
        raise CodecError("variable-byte list runs past the end of the data") from None
    return out, pos


def decode_run(buf: bytes, count: int) -> list[int]:
    """Decode a buffer that holds exactly ``count`` integers and nothing else."""
    if len(buf) == count:
        return list(buf)
    values, pos = decode_varints(buf, 0, count)
    if pos != len(buf):
        raise CodecError(f"expected {count} integers but {len(buf) - pos} bytes are left over")
    return values


def skip_varints(buf: bytes, pos: int, count: int) -> int:
    """Return the position just after ``count`` integers, without decoding them."""
    try:
        while count:
            if buf[pos] < 0x80:
                count -= 1
            pos += 1
    except IndexError:
        raise CodecError("variable-byte list runs past the end of the data") from None
    return pos


def encode_sorted(values: Iterable[int], base: int = -1) -> bytes:
    """Encode a strictly increasing list as gaps. ``base`` is the value before the first."""
    gaps = []
    prev = base
    for value in values:
        if value <= prev:
            raise ValueError("values must be strictly increasing")
        gaps.append(value - prev)
        prev = value
    return encode_varints(gaps)
