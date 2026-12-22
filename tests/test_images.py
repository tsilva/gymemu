"""Frame interchange must preserve channel order and reject conversions."""

import struct
import zlib

import numpy as np
import pytest

from gymemu.images import decode_rgb, encode_rgb


def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def pixel(color_type, data):
    header = struct.pack(">IIBBBBB", 1, 1, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\0" + data))
        + chunk(b"IEND", b"")
    )


def test_frame_channels_and_lossless_encoding():
    np.testing.assert_array_equal(decode_rgb(pixel(2, bytes([255, 7, 42]))), [[[255, 7, 42]]])
    rgb = np.arange(60, dtype=np.uint8).reshape((4, 5, 3))
    for extension in (".png", ".webp"):
        np.testing.assert_array_equal(decode_rgb(encode_rgb(rgb, extension)), rgb)


@pytest.mark.parametrize("data", [b"", b"bad", pixel(0, b"\0"), pixel(6, bytes(4))])
def test_decode_rejects_non_rgb(data):
    with pytest.raises(ValueError, match="Expected RGB"):
        decode_rgb(data)
