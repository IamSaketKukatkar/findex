import random

import pytest

from findex import faults
from findex.codec import (
    CodecError,
    decode_run,
    decode_varint,
    decode_varints,
    encode_sorted,
    encode_varint,
    encode_varints,
    skip_varints,
)

EDGES = [0, 1, 127, 128, 129, 255, 16383, 16384, 2**21 - 1, 2**21, 2**31 - 1, 2**32, 2**63 - 1]


def random_values(rng: random.Random) -> list[int]:
    size = rng.choice([0, 1, 2, 5, 127, 128, 129, 300])
    kind = rng.random()
    if kind < 0.4:
        return [rng.randrange(128) for _ in range(size)]  # the one-byte shortcut
    if kind < 0.6:
        return [rng.choice(EDGES) for _ in range(size)]
    return [rng.randrange(2 ** rng.randint(1, 62)) for _ in range(size)]


@pytest.mark.parametrize("value", EDGES)
def test_single_value_round_trip(value):
    out = bytearray()
    encode_varint(value, out)
    assert decode_varint(bytes(out)) == (value, len(out))
    assert len(out) == max(1, (value.bit_length() + 6) // 7)


def test_known_encodings():
    assert encode_varints([0]) == b"\x00"
    assert encode_varints([127]) == b"\x7f"
    assert encode_varints([128]) == b"\x80\x01"
    assert encode_varints([300]) == b"\xac\x02"
    assert encode_varints([]) == b""


def test_property_lists_round_trip():
    rng = random.Random(1234)
    for _ in range(2000):
        values = random_values(rng)
        data = encode_varints(values)
        assert decode_varints(data, 0, len(values)) == (values, len(data))
        assert decode_run(data, len(values)) == values
        assert skip_varints(data, 0, len(values)) == len(data)


def test_property_fast_path_equals_slow_path():
    rng = random.Random(99)
    for _ in range(500):
        values = [rng.randrange(128) for _ in range(rng.randint(1, 200))]
        slow = bytearray()
        for value in values:
            encode_varint(value, slow)
        assert encode_varints(values) == bytes(slow) == bytes(values)


def test_property_decoding_from_an_offset():
    rng = random.Random(7)
    for _ in range(300):
        first, second = random_values(rng), random_values(rng)
        data = encode_varints(first) + encode_varints(second)
        middle = skip_varints(data, 0, len(first))
        assert decode_varints(data, middle, len(second)) == (second, len(data))


def test_property_sorted_lists_round_trip_as_gaps():
    rng = random.Random(5)
    for _ in range(500):
        values = sorted(rng.sample(range(100_000), rng.randint(0, 200)))
        gaps, _ = decode_varints(encode_sorted(values), 0, len(values))
        rebuilt, previous = [], -1
        for gap in gaps:
            previous += gap
            rebuilt.append(previous)
        assert rebuilt == values


def test_sorted_rejects_unsorted_and_duplicates():
    with pytest.raises(ValueError):
        encode_sorted([3, 3])
    with pytest.raises(ValueError):
        encode_sorted([5, 2])


def test_negative_numbers_are_rejected():
    with pytest.raises(ValueError):
        encode_varints([1, -1])
    with pytest.raises(ValueError):
        encode_varint(-5, bytearray())


def test_truncated_data_raises_codec_error():
    data = encode_varints([300, 70000])
    with pytest.raises(CodecError):
        decode_varints(data[:-1], 0, 2)
    with pytest.raises(CodecError):
        decode_varint(b"\x80")
    with pytest.raises(CodecError):
        decode_varint(b"")
    with pytest.raises(CodecError):
        skip_varints(b"\x80\x80", 0, 1)


def test_overlong_integer_raises_codec_error():
    with pytest.raises(CodecError):
        decode_varint(b"\xff" * 12 + b"\x01")
    with pytest.raises(CodecError):
        decode_varints(b"\xff" * 12 + b"\x01", 0, 1)


def test_decode_run_rejects_leftover_bytes():
    with pytest.raises(CodecError):
        decode_run(encode_varints([300, 5]), 1)


def test_planted_boundary_bug_is_caught_by_the_round_trip_property():
    rng = random.Random(1234)
    with faults.planted("varint_boundary"):
        broken = 0
        for _ in range(300):
            values = random_values(rng)
            try:
                if decode_run(encode_varints(values), len(values)) != values:
                    broken += 1
            except CodecError:
                broken += 1
    assert broken > 0
