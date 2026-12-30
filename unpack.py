"""Undoes what hides structure in data: compression inside it, and relative
addresses in machine code. Each step is reversible, so data stays exact.

    Streams    deflate streams (zip, gzip, png, pdf, ...) are replaced by what
               they contain, moved to the end, and rebuilt by compressing again
    Branches   calls in machine code say how far away their target is; storing
               the target itself makes calls to one function look the same
"""

import re
import zlib
from dataclasses import dataclass

import native

MIN_STREAM = 64  # content shorter than this is left as it is
MAX_TOTAL = 1 << 31  # bytes after unpacking
MAX_LAYERS = 4
BLOCK = 1 << 14  # machine code is looked for in blocks of this size
# A zlib header gives the window and level, and is a multiple of 31.
ZLIB_HEADS = [bytes([first, second]) for first in range(0x18, 0x79, 0x10)
              for second in range(256) if (first << 8 | second) % 31 == 0 and not second & 32]
STARTS = re.compile(b"|".join([rb"PK\x03\x04|\x1f\x8b\x08|\x89PNG\r\n\x1a\n",
                               *map(re.escape, ZLIB_HEADS)]))
# (level, memory level, strategy): the likely ones first.
SETTINGS = [(level, memory, strategy) for strategy in (0, 1) for memory in (8, 9)
            for level in (6, 9, 1, 8, 7, 5, 4, 3, 2)]


def deflate(content, setting, window):
    return native.deflate(content, *SETTINGS[setting], window)


def png_pieces(packed, size):
    """Wrap a stream in the chunks PNG stores it in."""
    out = []
    for i in range(0, len(packed), size):
        body = b"IDAT" + packed[i:i + size]
        out.append(len(body[4:]).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big"))
    return b"".join(out)


@dataclass
class Stream:
    gap: int  # bytes between the previous stream and this one
    length: int  # bytes of content
    setting: int
    window: int  # -15 for bare deflate, else that of the zlib header
    piece: int = 0  # bytes per PNG chunk, or 0

    def pack(self, content):
        packed = deflate(content, self.setting, self.window)
        return png_pieces(packed, self.piece) if self.piece else packed


def zip_guess(data, pos):
    """(gap, length) that a zip entry starting at pos announces, or None."""
    head = data[pos:pos + 30]
    if len(head) < 30 or head[:4] != b"PK\x03\x04" or head[8:10] != b"\x08\0":
        return None
    name, extra = int.from_bytes(head[26:28], "little"), int.from_bytes(head[28:30], "little")
    return 30 + name + extra, int.from_bytes(head[22:26], "little")


def start_of(data, m):
    """(where the deflate stream begins, window, whether PNG), or None."""
    p, kind = m.start(), m.group()
    if kind[:2] == b"PK":
        guess = zip_guess(data, p)
        return guess and (p + guess[0], -15, False)
    if kind[0] == 0x1f:
        flags, q = data[p + 3] if p + 3 < len(data) else 255, p + 10
        if flags > 31:
            return None
        if flags & 4:
            q += 2 + int.from_bytes(data[q:q + 2], "little")
        for flag in (8, 16):
            if flags & flag:
                q = data.find(b"\0", q) + 1
                if not q:
                    return None
        return q + (2 if flags & 2 else 0), -15, False
    if kind[0] == 0x89:
        q = data.find(b"IDAT", p, p + (1 << 16))
        return None if q < 0 else (q - 4, 15, True)
    return p, 15, False


def png_stream(data, p):
    """(stream, bytes it takes up in data, bytes per chunk) from IDAT chunks."""
    parts, q = [], p
    while data[q + 4:q + 8] == b"IDAT":
        size = int.from_bytes(data[q:q + 4], "big")
        parts.append(data[q + 8:q + 8 + size])
        q += 12 + size
    packed, piece = b"".join(parts), len(parts[0]) if parts else 0
    if not piece or png_pieces(packed, piece) != data[p:q]:
        return None
    return packed, q - p, piece


def read_stream(data, p, window, limit):
    """(content, bytes taken up), or None."""
    reader, out, size, q, step = zlib.decompressobj(window), [], 0, p, 256
    try:
        while not reader.eof:
            block, step = data[q:q + step], 1 << 16
            if not block or size > limit:
                return None
            out.append(reader.decompress(block))
            size += len(out[-1])
            q += len(block)
    except zlib.error:
        return None
    return b"".join(out), q - len(reader.unused_data) - p


def find_setting(content, packed, window, recent):
    """The setting that gives exactly this stream, or None."""
    for setting in [*recent, *(s for s in range(len(SETTINGS)) if s not in recent)]:
        if native.deflates_to(content, packed, *SETTINGS[setting], window):
            return setting
    return None


class Streams:
    def __init__(self, streams):
        self.streams = streams

    @classmethod
    def find(cls, data):
        """(layer, data without streams followed by their contents), or None."""
        streams, rest, contents, end, recent, total = [], [], [], 0, [], len(data)
        for m in STARTS.finditer(data):
            if m.start() < end:
                continue
            start = start_of(data, m)
            if not start or start[0] < end:
                continue
            p, window, png = start
            piece, size, source, at = 0, 0, data, p
            if png:
                found = png_stream(data, p)
                if not found:
                    continue
                source, size, piece = found
                at = 0
            if window > 0:
                window = (source[at] >> 4) + 8
                if source[at:at + 2] not in ZLIB_HEADS:
                    continue
            found = read_stream(source, at, window, MAX_TOTAL - total)
            if not found or len(found[0]) < MIN_STREAM or png and found[1] != len(source):
                continue
            content, taken = found
            setting = find_setting(content, source[at:at + taken], window, recent)
            if setting is None:
                continue
            recent = [setting, *(s for s in recent if s != setting)]
            streams.append(Stream(p - end, len(content), setting, window, piece))
            rest.append(data[end:p])
            contents.append(content)
            total += len(content)
            end = p + (size or taken)
        if not streams:
            return None
        return cls(streams), b"".join([*rest, data[end:], *contents])

    def undo(self, data):
        at = 0
        inner = len(data) - sum(s.length for s in self.streams)
        rest, out = inner, []
        for s in self.streams:
            if at + s.gap > rest:
                raise ValueError("compressed data is corrupt")
            out += [data[at:at + s.gap], s.pack(data[inner:inner + s.length])]
            at += s.gap
            inner += s.length
        return b"".join([*out, data[at:rest]])

    def write(self, data, put_uint):
        """The layer as bits. The decoder has data already, so whatever a zip
        header announces need not be repeated."""
        out, at, before = [put_uint(len(self.streams))], 0, None
        for s in self.streams:
            same = before == (s.setting, s.window, s.piece)
            known = zip_guess(data, at) == (s.gap, s.length)
            out.append("01"[same] + "01"[known])
            if not known:
                out += [put_uint(s.gap), put_uint(s.length)]
            if not same:
                out += [put_uint(s.setting), put_uint(s.window + 15), put_uint(s.piece)]
            before = s.setting, s.window, s.piece
            at += s.gap
        return "".join(out)

    @classmethod
    def read(cls, r, data):
        streams, at, before = [], 0, None
        for _ in range(r.uint()):
            same, known = r.take(1) == "1", r.take(1) == "1"
            place = zip_guess(data, at) if known else (r.uint(), r.uint())
            if not same:
                before = r.uint(), r.uint() - 15, r.uint()
                if before[0] >= len(SETTINGS) or before[1] != -15 and not 9 <= before[1] <= 15:
                    before = None
            if place is None or before is None:
                raise ValueError("compressed data is corrupt")
            streams.append(Stream(*place, *before))
            at += place[0]
        if at + sum(s.length for s in streams) > len(data):
            raise ValueError("compressed data is corrupt")
        return cls(streams)

    def __str__(self):
        return f"{len(self.streams)} compressed streams undone"


class Branches:
    """Runs of blocks holding x86 (1) or ARM (2) machine code."""

    def __init__(self, runs):
        self.runs = runs  # (blocks since the last run, blocks, kind)

    @classmethod
    def find(cls, data):
        kinds = native.code_kinds(data, BLOCK)
        runs, last, i = [], 0, 0
        while i < len(kinds):
            j = i
            while j < len(kinds) and kinds[j] == kinds[i]:
                j += 1
            if kinds[i]:
                runs.append((i - last, j - i, kinds[i]))
                last = j
            i = j
        if not runs:
            return None
        layer = cls(runs)
        return layer, layer.change(data, False)

    def change(self, data, back):
        data, block = bytearray(data), 0
        for skip, count, kind in self.runs:
            block += skip
            native.move_branches(data, block * BLOCK, min(len(data), (block + count) * BLOCK), kind, back)
            block += count
        return bytes(data)

    def undo(self, data):
        return self.change(data, True)

    def write(self, data, put_uint):
        return put_uint(len(self.runs)) + "".join(
            put_uint(skip) + put_uint(count) + "01"[kind - 1] for skip, count, kind in self.runs)

    @classmethod
    def read(cls, r, data):
        runs = [(r.uint(), r.uint(), int(r.take(1)) + 1) for _ in range(r.uint())]
        if sum(skip + count for skip, count, _ in runs) > (len(data) + BLOCK - 1) // BLOCK:
            raise ValueError("compressed data is corrupt")
        return cls(runs)

    def __str__(self):
        return f"{sum(count for _, count, _ in self.runs) * BLOCK >> 10} KB of machine code adjusted"


LAYERS = [Streams, Branches]


def unpack(data):
    """(layers, data after them); undo the layers in reverse order."""
    layers = []
    while len(layers) < MAX_LAYERS:
        found = Streams.find(data)
        if not found:
            break
        layers.append((found[0], found[1]))
        data = found[1]
    found = Branches.find(data)
    if found:
        layers.append(found)
        data = found[1]
    return layers, data
