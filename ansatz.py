#!/usr/bin/env python3
"""Ansatz: lossless compression by finding small functions that generate the data.

Data is a string of bits b(0), b(1), ... The compressor cuts it into segments
and stores, for each one, whichever function reproduces it in the fewest bits:

    Literal     the bits themselves (the fallback when no function is found)
    Copy        b(n) = b(n - d)
    Recurrence  b(n) = b(n - i) xor b(n - j) xor ...
    Gaps        ones at p(k), where p is a quadratic: the sum of 2^-p(k)
    Counter     w-bit integers v(k), where v is a quadratic mod 2^w
    Noisy       w-bit integers v(k) = f(k) + e(k), with small errors e(k) stored,
                in one or more interleaved channels
    Predicted   each bit guessed from the bytes before it, surprises stored

Every function reproduces its segment exactly (Noisy does so by storing the
errors) and is used only if it costs fewer bits than the segment. Bits are
handled as '0'/'1' strings for readability; the slow parts are in native.c.
"""

import argparse
import sys
import zlib
from bisect import bisect_right
from dataclasses import dataclass

import native
import unpack

__version__ = "0.1.0"

TAG_BITS = 3
CHUNK = 1 << 22  # bytes handled at a time; no segment crosses a chunk
TEXT_WINDOW = 1 << 12  # bytes tested at a time for being worth a search
WINDOW = 128  # bits examined when solving for a recurrence
MAX_ORDER = 48  # leaves at least 32 window bits to confirm the solution
COPY_KEY = 32  # bits that must match before a copy is considered
PROBE_EVERY = 256  # bytes between looks for an exact function
PROBE_REACH = 512  # bits it must hold for
PROBE = 64  # bits generated when first testing a candidate
SWITCH_COST = 14  # approximate cost of interrupting a literal
NOISY_PROBE = 64  # words examined when first testing a noisy function
NOISY_MAX = 4096  # words per noisy segment, so the fit can adapt
NOISY_RETRY = 35  # strides between noisy tests; odd, to try every alignment
MAX_CHANNELS = 8
NOISY_FITS = 4  # layouts (integer kind and channel count) fitted per test
MAX_BLANK = 1 / 8  # share of a chunk that may be repetitive if predicted whole
MAX_PATTERNS = 1 / 16  # the same for windows that an exact function fits,
MANY_WINDOWS = 256  # in chunks of at least this many
QUICK_EXCESS = 0.75  # the predictor's size, at best, next to a quick compressor's
NOISY_HOPE = 1.05  # how close to the predictor a probe must come,
SMALL_HOPE = 1.5  # and in data small enough to be generous
NOISY_MIN_RATE = 0.05  # smallest fraction saved worth considering
PREDICT_SKIP = 64 * 8  # segments this long that shrink a lot are kept as they are
PREDICT_SHRINK = 32  # how many times smaller that is
PREDICT_SWITCH = 50  # approximate cost of starting a predicted segment
UNPACK_SURE = 1 << 18  # below this many bytes, check that unpacking pays
RICE_ESCAPE = 24  # unary length that marks an error stored in full


# ---------------------------------------------------------------- integers

def put_uint(n):
    """Elias gamma code of n + 1: small numbers take few bits."""
    digits = format(n + 1, "b")
    return "0" * (len(digits) - 1) + digits


def put_int(n):
    return put_uint(2 * n if n >= 0 else -2 * n - 1)


class Reader:
    def __init__(self, bits):
        self.bits, self.pos = bits, 0
        self.predictor = None  # set by decode_chunks, shared by all segments

    def take(self, n):
        if self.pos + n > len(self.bits):
            raise ValueError("compressed data is truncated")
        chunk = self.bits[self.pos:self.pos + n]
        self.pos += n
        return chunk

    def uint(self):
        one = self.bits.find("1", self.pos)
        if one < 0:
            raise ValueError("compressed data is corrupt")
        zeros = one - self.pos
        self.pos = one
        return int(self.take(zeros + 1), 2) - 1

    def int(self):
        n = self.uint()
        return -(n + 1) // 2 if n & 1 else n // 2


# --------------------------------------------------------------- functions
# run(history, n) returns the first n bits the function generates, where
# history holds every bit before the segment.

@dataclass
class Literal:
    bits: str

    def params(self):
        return self.bits

    @classmethod
    def read(cls, r, n):
        return cls(r.take(n))

    def run(self, history, n):
        return self.bits[:n]

    def __str__(self):
        shown = self.bits if len(self.bits) <= 48 else self.bits[:45] + "..."
        return f"literal {shown}"


@dataclass
class Copy:
    distance: int

    def params(self):
        return put_uint(self.distance - 1)

    @classmethod
    def read(cls, r, n):
        return cls(r.uint() + 1)

    def run(self, history, n):
        start = len(history) - self.distance
        if start < 0:
            raise ValueError("copy reaches before the start of the data")
        source = history[start:start + n]
        return (source * (n // len(source) + 1))[:n]

    def __str__(self):
        return f"b(n) = b(n-{self.distance})"


@dataclass
class Recurrence:
    taps: str  # taps[i] == '1' means b(n-i-1) is a term
    seed: str

    def params(self):
        return put_uint(len(self.taps)) + self.taps + self.seed

    @classmethod
    def read(cls, r, n):
        order = r.uint()
        return cls(r.take(order), r.take(order))

    def run(self, history, n):
        order = len(self.taps)
        if not order:
            return "0" * n
        # Bit i of state is b(n-i-1), so it lines up with the taps mask.
        mask = int(self.taps[::-1], 2)
        state = int(self.seed, 2)
        keep = (1 << order) - 1
        out = [self.seed]
        for _ in range(n - order):
            bit = bin(state & mask).count("1") & 1
            state = (state << 1 | bit) & keep
            out.append("1" if bit else "0")
        return "".join(out)[:n]

    def __str__(self):
        terms = [f"b(n-{i + 1})" for i, t in enumerate(self.taps) if t == "1"]
        return f"b(n) = {' xor '.join(terms) or '0'}, seed '{self.seed}'"


@dataclass
class Gaps:
    background: str
    first: int
    gap: int
    change: int

    def params(self):
        return (self.background + put_uint(self.first)
                + put_uint(self.gap - 1) + put_int(self.change))

    @classmethod
    def read(cls, r, n):
        return cls(r.take(1), r.uint(), r.uint() + 1, r.int())

    def run(self, history, n):
        mark = "1" if self.background == "0" else "0"
        out = []
        size, pos, gap = 0, self.first, self.gap
        while pos < n:
            out.append(self.background * (pos - size) + mark)
            size = pos + 1
            if gap <= 0:
                break
            pos += gap
            gap += self.change
        out.append(self.background * (n - size))
        return "".join(out)

    def reach(self, bits, pos):
        """How many bits from pos agree, found from the marks alone."""
        mark = "1" if self.background == "0" else "0"
        due, gap = pos + self.first, self.gap
        found = bits.find(mark, pos)
        while found == due:
            found = bits.find(mark, due + 1)
            if gap <= 0:
                break  # that was the last mark
            due += gap
            gap += self.change
        else:
            return (due if found < 0 else min(found, due)) - pos
        return (len(bits) if found < 0 else found) - pos

    def __str__(self):
        mark = "1" if self.background == "0" else "0"
        return (f"'{mark}' at p(0) = {self.first}, "
                f"p(k+1) = p(k) + {self.gap} + ({self.change})k")


INT_KINDS = [(8, "big"), (16, "big"), (16, "little"), (32, "big"),
             (32, "little"), (64, "big"), (64, "little"),
             (24, "big"), (24, "little")]
KIND_BITS = 4


def word(bits, order):
    value = int(bits, 2)
    if order == "little":
        value = int.from_bytes(value.to_bytes(len(bits) // 8, "big"), "little")
    return value


@dataclass
class Counter:
    kind: int
    start: int
    step: int
    change: int

    def params(self):
        width = INT_KINDS[self.kind][0]
        return (format(self.kind, f"0{KIND_BITS}b") + format(self.start, f"0{width}b")
                + put_int(self.step) + put_int(self.change))

    @classmethod
    def read(cls, r, n):
        kind = int(r.take(KIND_BITS), 2)
        if kind >= len(INT_KINDS):
            raise ValueError("compressed data is corrupt")
        return cls(kind, int(r.take(INT_KINDS[kind][0]), 2), r.int(), r.int())

    def run(self, history, n):
        width, order = INT_KINDS[self.kind]
        size, wrap = width // 8, (1 << width) - 1
        value, step, out = self.start, self.step, bytearray()
        for _ in range(-(-n // width)):
            out += value.to_bytes(size, order)
            value = (value + step) & wrap
            step += self.change
        return to_bits(out)[:n]

    def __str__(self):
        width, order = INT_KINDS[self.kind]
        return (f"{width}-bit {order}-endian v(0) = {self.start}, "
                f"v(k+1) = v(k) + {self.step} + ({self.change})k")


def signed(value, width):
    half = 1 << (width - 1)
    return ((value + half) & ((1 << width) - 1)) - half


def fold(e):
    """Map 0, -1, 1, -2, ... to 0, 1, 2, 3, ..."""
    return 2 * e if e >= 0 else -2 * e - 1


@dataclass
class Track:
    """One channel of integers near a function, with the errors Rice coded.

    Order 0 predicts a straight line: v(k) = start + slope * k / 2^16.
    Orders 1 to 3 extrapolate a polynomial through the previous 1 to 3 values.
    All arithmetic is on integers, so every machine decodes the same values.
    """
    order: int
    rice: int
    head: list  # [start, slope] for order 0, else the first `order` values
    errors: list

    def params(self, width):
        out = [format(self.order, "02b"), format(self.rice, "06b")]
        if self.order:
            out += [format(v, f"0{width}b") for v in self.head]
        else:
            out += [format(self.head[0], f"0{width}b"), put_int(self.head[1])]
        for e in self.errors:
            u = fold(e)
            q = u >> self.rice
            if q >= RICE_ESCAPE:
                out.append("1" * RICE_ESCAPE + format(u, f"0{width}b"))
            else:
                low = u & ((1 << self.rice) - 1)
                out.append("1" * q + "0"
                           + (format(low, f"0{self.rice}b") if self.rice else ""))
        return "".join(out)

    @classmethod
    def read(cls, r, width, count):
        order, rice = int(r.take(2), 2), int(r.take(6), 2)
        if count < order:
            raise ValueError("compressed data is corrupt")
        if order:
            head = [int(r.take(width), 2) for _ in range(order)]
        else:
            head = [int(r.take(width), 2), r.int()]
        errors = []
        for _ in range(count - order):
            q = 0
            while q < RICE_ESCAPE and r.take(1) == "1":
                q += 1
            if q == RICE_ESCAPE:
                u = int(r.take(width), 2)
            else:
                u = q << rice | (int(r.take(rice), 2) if rice else 0)
            errors.append(-(u + 1) // 2 if u & 1 else u // 2)
        return cls(order, rice, head, errors)

    @classmethod
    def build(cls, values, width, fit):
        """The track with the parameters chosen by native.fit_channels."""
        if fit.order == 0:
            return cls(0, fit.rice, [fit.start, fit.slope],
                       [signed(v - fit.start - (fit.slope * k >> 16), width)
                        for k, v in enumerate(values)])
        diffs = values
        for _ in range(fit.order):
            diffs = [signed(b - a, width) for a, b in zip(diffs, diffs[1:])]
        return cls(fit.order, fit.rice, values[:fit.order], diffs)

    def values(self, width):
        wrap = (1 << width) - 1
        if self.order == 0:
            start, slope = self.head
            return [(start + (slope * k >> 16) + e) & wrap
                    for k, e in enumerate(self.errors)]
        values = list(self.head)
        for e in self.errors:
            if self.order == 1:
                guess = values[-1]
            elif self.order == 2:
                guess = 2 * values[-1] - values[-2]
            else:
                guess = 3 * (values[-1] - values[-2]) + values[-3]
            values.append((guess + e) & wrap)
        return values

    def __str__(self):
        if self.order == 0:
            form = f"{self.head[0]} + {self.head[1] / 65536:.4g}k"
        else:
            form = ("v(k-1)", "2v(k-1) - v(k-2)",
                    "3v(k-1) - 3v(k-2) + v(k-3)")[self.order - 1]
        worst = max(map(abs, self.errors), default=0)
        return f"v(k) = {form} + e(k), |e| <= {worst}"


@dataclass
class Noisy:
    """Interleaved channels, each a Track.

    A linked channel stores its difference from the channel before it, which
    is small when channels are alike, as in stereo audio.
    """
    kind: int
    linked: list  # one bool per channel; the first is always False
    tracks: list

    def params(self):
        width = INT_KINDS[self.kind][0]
        out = [format(self.kind, f"0{KIND_BITS}b"), put_uint(len(self.tracks) - 1)]
        for i, track in enumerate(self.tracks):
            if i:
                out.append("1" if self.linked[i] else "0")
            out.append(track.params(width))
        return "".join(out)

    @classmethod
    def read(cls, r, n):
        kind, channels = int(r.take(KIND_BITS), 2), r.uint() + 1
        if kind >= len(INT_KINDS) or n % (INT_KINDS[kind][0] * channels):
            raise ValueError("compressed data is corrupt")
        width = INT_KINDS[kind][0]
        linked, tracks = [], []
        for i in range(channels):
            linked.append(i > 0 and r.take(1) == "1")
            tracks.append(Track.read(r, width, n // width // channels))
        return cls(kind, linked, tracks)

    @classmethod
    def build(cls, data, kind, fits):
        width, endian = INT_KINDS[kind]
        size, wrap, channels = width // 8, (1 << width) - 1, len(fits)
        values = [int.from_bytes(data[i:i + size], endian)
                  for i in range(0, len(data), size)]
        tracks, before = [], None
        for i, fit in enumerate(fits):
            channel = values[i::channels]
            stored = channel
            if fit.linked:
                stored = [(a - b) & wrap for a, b in zip(channel, before)]
            tracks.append(Track.build(stored, width, fit))
            before = channel
        return cls(kind, [bool(fit.linked) for fit in fits], tracks)

    def run(self, history, n):
        width, endian = INT_KINDS[self.kind]
        size, wrap = width // 8, (1 << width) - 1
        channels = []
        for link, track in zip(self.linked, self.tracks):
            values = track.values(width)
            if link:
                values = [(a + b) & wrap for a, b in zip(values, channels[-1])]
            channels.append(values)
        return to_bits(b"".join(v.to_bytes(size, endian)
                                for frame in zip(*channels) for v in frame))[:n]

    def __str__(self):
        width, endian = INT_KINDS[self.kind]
        tracks = "; ".join(f"{'(minus previous) ' if link else ''}{track}"
                           for link, track in zip(self.linked, self.tracks))
        return f"{width}-bit {endian}-endian x{len(self.tracks)}: {tracks}"


@dataclass
class Predicted:
    """Bytes coded by how well a Predictor guesses them.

    The predictor learns from everything before this segment, except segments
    that another function already compressed well (see worth_showing).
    """
    data: bytes
    code: str

    def params(self):
        return put_uint(len(self.code)) + self.code

    @classmethod
    def read(cls, r, n):
        if n % 8 or r.predictor is None:
            raise ValueError("compressed data is corrupt")
        code = r.take(r.uint())
        return cls(r.predictor.decode(to_bytes(code), n // 8), code)

    def run(self, history, n):
        return to_bits(self.data)[:n]

    def __str__(self):
        shown = self.data if len(self.data) <= 40 else self.data[:37] + b"..."
        return f"predicted {shown!r}"


FUNCTIONS = [Literal, Copy, Recurrence, Gaps, Counter, Noisy, Predicted]


def put_segment(fn, n):
    tag = format(FUNCTIONS.index(type(fn)), f"0{TAG_BITS}b")
    return tag + put_uint(n - 1) + fn.params()


# ------------------------------------------------------------------ search

def find_recurrence(bits):
    found = native.solve_recurrence(bits, MAX_ORDER)
    if not found:
        return None
    order, taps = found
    return Recurrence(format(taps >> 1, "b").zfill(order)[::-1][:order], bits[:order])


def find_gaps(bits, pos):
    for background, mark in ("01", "10"):
        a = bits.find(mark, pos)
        b = bits.find(mark, a + 1) if a >= 0 else -1
        c = bits.find(mark, b + 1) if b >= 0 else -1
        if c >= 0:
            yield Gaps(background, a - pos, b - a, (c - b) - (b - a))


counter_kinds = native.counter_finder(
    [(width // 8, order == "little") for width, order in INT_KINDS])


def find_counters(bits, pos):
    ahead = bits[pos:pos + 4 * 64]
    for kind in counter_kinds(to_bytes(ahead[:len(ahead) // 8 * 8])):
        width, order = INT_KINDS[kind]
        a, b, c = (word(ahead[k * width:(k + 1) * width], order) for k in range(3))
        wrap, half = (1 << width) - 1, 1 << (width - 1)
        step = ((b - a + half) & wrap) - half
        change = ((c - 2 * b + a + half) & wrap) - half
        yield Counter(kind, a, step, change)


def likely_layouts(bits, pos):
    """Integer kinds and channel counts whose values change the least."""
    data = to_bytes(bits[pos:pos + NOISY_PROBE * 64])
    scores = []
    for kind, (width, endian) in enumerate(INT_KINDS):
        size = width // 8
        count = min(NOISY_PROBE, len(data) // size)
        for channels in range(1, min(MAX_CHANNELS, count // 8) + 1):
            score = native.layout_score(data, count, size, endian == "little", channels)
            scores.append((score, kind, channels))
    best = [(kind, channels) for _, kind, channels in sorted(scores)[:NOISY_FITS]]
    # Two linked channels can mimic one smooth one, so always try one as well.
    singles = [(kind, 1) for kind in {kind for kind, _ in best[:2]}]
    return sorted(set(best + singles), key=lambda layout: layout[1])


def fit_noisy(bits, pos, kind, channels, count):
    """Fit about count integers, as (fraction saved, (kind, fits), length)."""
    width, endian = INT_KINDS[kind]
    count = min(count, (len(bits) - pos) // width)
    count -= count % channels
    n = count * width
    cost, fits = native.fit_channels(to_bytes(bits[pos:pos + n]), count, width // 8,
                                     endian == "little", channels, RICE_ESCAPE)
    return (n - cost) / n, (kind, fits), n


def probe_noisy(bits, pos):
    best = (NOISY_MIN_RATE, None, 0)
    for kind, channels in likely_layouts(bits, pos):
        count = max(NOISY_PROBE, 32 * channels)
        found = fit_noisy(bits, pos, kind, channels, count)
        # Layouts come fewest channels first; more must be clearly better.
        if found[0] > best[0] + (0.01 if best[1] else 0):
            best = found
    return best


def find_noisy(bits, pos, exact_cost, check_alignment):
    """The noisy function saving the largest fraction, as (fn, length, saving).

    Returns None unless it is cheaper than exact functions over its range. With
    check_alignment, returns how far ahead to retry if pos looks like the middle
    of an integer.
    """
    def beats_exact(rate, n):
        return n * (1 - rate) < exact_cost(pos + n) - exact_cost(pos)

    best = probe_noisy(bits, pos)
    probe_rate = best[0]
    if best[1] is None or not beats_exact(best[0], best[2]):
        return None  # before growing, which is the slow part
    kind, channels = best[1][0], len(best[1][1])
    width = INT_KINDS[kind][0]
    # Grow while the fraction saved holds up.
    while True:
        grown = fit_noisy(bits, pos, kind, channels,
                          min(2 * best[2] // width, NOISY_MAX))
        if (grown[2] <= best[2] or grown[0] < best[0] - 0.01
                or not beats_exact(grown[0], grown[2])):
            break
        best = grown
    if check_alignment:
        rate, shift = max((probe_noisy(bits, pos + shift)[0], -shift)
                          for shift in range(8, 64, 8))
        if rate > probe_rate + 0.03:
            return -shift
        # A quiet start can hide a misalignment that the full length reveals.
        same_width = [k for k, (w, _) in enumerate(INT_KINDS) if w == width]
        count = best[2] // width - channels  # leaves room for the shift
        rate, shift = max(((fit_noisy(bits, pos + shift, k, channels, count)[0],
                            -shift)
                           for shift in range(8, width, 8) for k in same_width),
                          default=(0, 0))
        if rate > best[0] + 0.03:
            return -shift
    _, (_, fits), n = best
    fn = Noisy.build(to_bytes(bits[pos:pos + n]), kind, fits)
    return fn, n, n - len(put_segment(fn, n))


def common_prefix(a, b):
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n  # a[:lo] matches, a[:hi] does not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def reach(fn, bits, pos):
    """How many bits from pos the function reproduces exactly."""
    limit, n = len(bits) - pos, PROBE
    if isinstance(fn, Gaps):
        return min(limit, fn.reach(bits, pos))
    while True:
        n = min(n, limit)
        if isinstance(fn, Recurrence):
            matched = native.recurrence_reach(
                bits[pos:pos + n], len(fn.taps), int(fn.taps[::-1] or "0", 2) << 1)
            if matched < n or n == limit:
                return matched
            n *= 4
            continue
        if isinstance(fn, Copy):
            # As fn.run, but without copying all the history first. Reading past
            # pos is fine: up to a mismatch, those bits equal the copied ones.
            made = bits[pos - fn.distance:pos - fn.distance + n]
        else:
            made = fn.run("", n)
        matched = common_prefix(made, bits[pos:pos + n])
        if matched < n or n == limit:
            return matched
        n *= 4


class CostSoFar:
    """Cost of the first n bits under a segmentation, spread within segments."""

    def __init__(self, parts):
        self.ends, self.costs = [0], [0]
        for fn, n in parts:
            self.ends.append(self.ends[-1] + n)
            self.costs.append(self.costs[-1] + len(put_segment(fn, n)))

    def __call__(self, n):
        i = bisect_right(self.ends, n) - 1
        if i == len(self.ends) - 1:
            return self.costs[-1]
        part = (n - self.ends[i]) / (self.ends[i + 1] - self.ends[i])
        return self.costs[i] + part * (self.costs[i + 1] - self.costs[i])


class Known:
    """The best exact function other than a copy at each place, worked out once."""

    def __init__(self, bits, stride):
        self.bits, self.stride = bits, stride
        self.nothing = bytearray(len(bits) // stride + 1)  # 1 where none pays
        self.found = {}

    def __call__(self, pos):
        if self.nothing[pos // self.stride]:
            return None, 0, 0
        if pos not in self.found:
            candidates = [find_recurrence(self.bits[pos:pos + WINDOW]),
                          *find_gaps(self.bits, pos), *find_counters(self.bits, pos)]
            best = best_exact(filter(None, candidates), self.bits, pos, self.stride)
            if not best[0]:
                self.nothing[pos // self.stride] = 1
                return best
            self.found[pos] = best
        return self.found[pos]


def best_exact(candidates, bits, pos, stride):
    """The function saving the most bits from pos on, as (fn, length, saving)."""
    best = None, 0, 0
    for fn in candidates:
        n = reach(fn, bits, pos)
        if n < len(bits) - pos:
            n -= n % stride  # stay byte aligned in byte data
        if n > TAG_BITS:
            saving = n - len(put_segment(fn, n))
            if saving > best[2]:
                best = fn, n, saving
    return best


def total_cost(parts):
    return sum(len(put_segment(fn, n)) for fn, n in parts)


def search(bits, stride, settled=(), noisy_only=()):
    """Cut bits into (function, length) segments, without predicting.

    Settled windows are not searched, and noisy_only ones not for exact functions.

    A noisy function can cover a long range that exact functions handle better
    in pieces, so the exact result is found first and noisy ones must beat it.
    """
    known = Known(bits, stride)
    exact = greedy(bits, stride, settled, noisy_only, known)
    mixed = greedy(bits, stride, settled, noisy_only, known, CostSoFar(exact))
    return min(exact, mixed, key=total_cost)


def segments(bits):
    """Cut bits into (function, length) segments, using every method."""
    if len(bits) % 8:
        return search(bits, 1)
    return list(byte_segments(to_bytes(bits)))


def byte_segments(data):
    predictor = native.Predictor(len(data))
    for start in range(0, len(data), CHUNK):
        chunk = data[start:start + CHUNK]
        bits = to_bits(chunk)
        whole = len(chunk) // TEXT_WINDOW
        settled, blank = settled_windows(chunk)
        probs = None
        patterns = whole - len(settled) - len(blank)
        if (whole and len(blank) <= whole * MAX_BLANK
                and patterns <= (whole * MAX_PATTERNS if whole >= MANY_WINDOWS else 0)):
            # Hardly any exact functions, so the predictor may see everything
            # first, and only what a function might do better needs a search.
            settled.update(blank)
            probs = predictor.learn(chunk)

            def cost(start, n):
                return native.coding_cost(chunk[start:start + n], probs, start)
        else:
            def cost(start, n, sizes=settled):
                return QUICK_EXCESS * 8 * n * sizes[start // TEXT_WINDOW] / TEXT_WINDOW
        unsure = [i for i in settled
                  if not is_text(chunk[i * TEXT_WINDOW:(i + 1) * TEXT_WINDOW])]
        noisy = noisy_windows(unsure, bits, cost)
        noisy_only = settled.keys() & noisy if whole >= MANY_WINDOWS else ()
        settled = settled.keys() - noisy
        if len(settled) == whole and (probs or not chunk):
            aligned = [(Literal(bits), len(bits))]
        else:
            aligned = search(bits, 8, settled, noisy_only)
        options = [aligned, predict_where_cheaper(aligned, chunk, predictor, probs)]
        if probs:
            del options[0]  # it relies on nothing being skipped by the predictor
        if len(data) < 1 << 11:
            options.append(search(bits, 1))  # not worth the time on more
        yield from min(options, key=total_cost)


def noisy_windows(windows, bits, cost):
    """Those of the windows, and their neighbours, where noisy functions may
    beat cost(start, length in bytes), given in bits."""
    found = set()
    hope = SMALL_HOPE if len(bits) < 8 * MANY_WINDOWS * TEXT_WINDOW else NOISY_HOPE
    for i in windows:
        for start in range(i * TEXT_WINDOW, i * TEXT_WINDOW + 6):
            rate, _, n = probe_noisy(bits, 8 * start)
            if n and n * (1 - rate) < hope * cost(start, n // 8):
                found |= {i - 1, i, i + 1}
                break
    return found


CONTROL = bytes(set(range(32)) - set(b"\t\n\r")) + b"\x7f"


def follows_function(window, bits):
    """Whether a function other than a plain repeat holds for a while somewhere."""
    for start in range(0, TEXT_WINDOW, PROBE_EVERY):
        for at in range(start, start + 4):
            ahead = bits[8 * at:8 * at + PROBE_REACH]
            tail = ahead[-PROBE_REACH // 2:]
            if tail[64:] == tail[:-64]:
                continue  # repeats, such as blanks, are easy to predict as well
            found = [find_recurrence(ahead[:WINDOW])] if at == start else []
            found += [*find_gaps(ahead, 0), *find_counters(ahead, 0)]
            if any(fn and reach(fn, ahead, 0) == len(ahead) for fn in found):
                return True
    return False


def is_text(window):
    """Whether bytes are plain text, which no function but a repeat suits."""
    if window.translate(None, CONTROL) != window:
        return False
    # A character may be cut in two at either end.
    return len(window.decode("utf-8", "ignore").encode()) >= len(window) - 6


def settled_windows(data):
    """Whole windows that no exact function fits, so that predicting will win,
    as two dictionaries: ordinary and very repetitive ones, each with the size a
    quick compressor gives it."""
    settled, blank = {}, {}
    for i in range(len(data) // TEXT_WINDOW):
        window = data[i * TEXT_WINDOW:(i + 1) * TEXT_WINDOW]
        if is_text(window) or not follows_function(window, to_bits(window)):
            size = len(native.deflate(window, 1, 5, 0, -12))
            (settled if size > TEXT_WINDOW // 20 else blank)[i] = size
    return settled, blank


def worth_showing(n, cost):
    """Whether the predictor sees a segment. The decoder decides this too, so
    it may depend only on the segment's length and stored size, in bits."""
    return n < PREDICT_SKIP or cost > n / PREDICT_SHRINK


def predict_where_cheaper(parts, data, predictor, seen=None):
    """Replace runs of byte-aligned segments by predicted ones where it pays.

    Given seen, its probabilities, the predictor has learnt all of data already,
    so segments that the decoder would keep from it cannot be used.
    """
    # Predict each run of segments worth showing: spans of (start, end, probs).
    owns = [len(put_segment(fn, n)) for fn, n in parts]
    stretches, pos = [], 0  # [start, end, whether shown]
    for (_, n), own in zip(parts, owns):
        end, show = pos + n // 8, seen is not None or worth_showing(n, own)
        if stretches and stretches[-1][2] == show:
            stretches[-1][1] = end
        else:
            stretches.append([pos, end, show])
        pos = end
    runs = []
    for start, end, show in stretches:
        if seen is not None:
            runs.append((start, end, seen))
        elif show:
            runs.append((start, end, predictor.learn(data[start:end])))
        else:
            predictor.skip(data[start:end])

    # Cheapest way to end each segment as itself or as predicted.
    keep, predict, back, pos, run = 0, float("inf"), [], 0, 0
    for (_, n), own in zip(parts, owns):
        end = pos + n // 8
        predicted = float("inf")
        if seen is not None and not worth_showing(n, own):
            own = float("inf")
        if seen is not None or worth_showing(n, own):
            while runs[run][1] < end:
                run += 1
            start, _, probs = runs[run]
            predicted = native.coding_cost(data[pos:end], probs, pos - start)
        start_here = keep + PREDICT_SWITCH < predict
        back.append((predict < keep, start_here))
        keep, predict = (min(keep, predict) + own,
                         min(keep + PREDICT_SWITCH, predict) + predicted)
        pos = end
    predicting, chosen = predict < keep, []
    for stop_here, start_here in reversed(back):
        chosen.append(predicting)
        predicting = not start_here if predicting else stop_here
    chosen.reverse()

    # Merge neighbouring predicted segments and code them.
    out, pos, start = [], 0, None
    for (fn, n), yes, following in zip(parts, chosen, chosen[1:] + [False]):
        end = pos + n // 8
        if not yes:
            out.append((fn, n))
        else:
            if start is None:
                start = pos
            if not following:
                first, _, probs = next(r for r in runs if r[0] <= start and end <= r[1])
                code, size = native.encode(data[start:end], probs, start - first)
                out.append((Predicted(data[start:end], to_bits(code)[:size]),
                            8 * (end - start)))
                start = None
        pos = end
    return out


def greedy(bits, stride, settled, noisy_only, known, exact_cost=None):
    """One left-to-right pass; tries noisy functions if given exact_cost."""
    window = 8 * TEXT_WINDOW
    last_seen = {}
    out, pos, literal_start, next_noisy = [], 0, 0, 0
    realigned = False  # True once a retry was requested, so it happens once
    while pos < len(bits):
        here = pos // window
        if here in settled or here in noisy_only and not exact_cost:
            pos = next_noisy = (here + 1) * window
            continue
        if here in noisy_only and pos < next_noisy:
            pos = min(next_noisy, (here + 1) * window)
            continue
        best, best_n, best_saving = known(pos) if here not in noisy_only else (None, 0, 0)
        key = bits[pos:pos + COPY_KEY]
        if key in last_seen:
            copy = best_exact([Copy(pos - last_seen[key])], bits, pos, stride)
            if copy[2] and copy[2] >= best_saving:
                best, best_n, best_saving = copy

        if exact_cost and pos >= next_noisy:
            next_noisy = pos + NOISY_RETRY * stride
            noisy = find_noisy(bits, pos, exact_cost, stride == 8 and not realigned)
            realigned = isinstance(noisy, int)
            if realigned:
                next_noisy = pos + noisy
            elif noisy:
                _, n, saving = noisy
                # Lengths differ, so compare the fraction of bits saved.
                if saving * best_n >= best_saving * n:
                    best, best_n, best_saving = noisy

        interrupts = literal_start < pos
        if best and (not interrupts or best_saving > SWITCH_COST):
            if interrupts:
                out.append((Literal(bits[literal_start:pos]), pos - literal_start))
            out.append((best, best_n))
            end = literal_start = pos + best_n
            # Look again after a long segment; text has many short copies.
            if isinstance(best, Noisy) or best_n >= NOISY_RETRY * stride:
                next_noisy = end
        else:
            end = pos + stride
        for p in range(pos, min(end, len(bits) - COPY_KEY + 1), stride):
            last_seen[bits[p:p + COPY_KEY]] = p
        pos = end
    if literal_start < len(bits):
        out.append((Literal(bits[literal_start:]), len(bits) - literal_start))
    return out


# --------------------------------------------------------------- interface

def to_bits(data):
    return format(int.from_bytes(data, "big"), f"0{8 * len(data)}b") if data else ""


def to_bytes(bits):
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""


def encode_bits(bits):
    """Compress a '0'/'1' string into another one."""
    return put_uint(len(bits)) + "".join(put_segment(f, n) for f, n in segments(bits))


def decode_chunks(r):
    """Decode what a Reader holds, as one or more '0'/'1' strings."""
    total = r.uint()
    limit = total
    if total % 8 == 0:
        r.predictor = native.Predictor(total // 8)
        limit = 8 * CHUNK
    while total:
        out, size = "", min(limit, total)
        while len(out) < size:
            start = r.pos
            tag = int(r.take(TAG_BITS), 2)
            n = r.uint() + 1
            if tag >= len(FUNCTIONS) or len(out) + n > size:
                raise ValueError("compressed data is corrupt")
            fn = FUNCTIONS[tag].read(r, n)
            piece = fn.run(out, n)
            if r.predictor and tag != FUNCTIONS.index(Predicted) and n % 8 == 0:
                if worth_showing(n, r.pos - start):
                    r.predictor.learn(to_bytes(piece))
                else:
                    r.predictor.skip(to_bytes(piece))
            out += piece
        total -= size
        yield out


def decode_bits(code):
    return "".join(decode_chunks(Reader(code)))


def compress_chunks(data):
    """Compress bytes, as a series of byte strings to concatenate.

    The layers taken off the data come after it, since reading them back
    needs the data. A checksum guards the result.
    """
    original, (layers, data) = data, unpack.unpack(data)
    if layers and len(original) < UNPACK_SURE:
        plain, layered = (b"".join(pack_chunks(original, *option))
                          for option in (([], original), (layers, data)))
        yield min(plain, layered, key=len)
        return
    yield from pack_chunks(original, layers, data)


def pack_chunks(original, layers, data):
    pending = put_uint(len(layers)) + put_uint(8 * len(data))
    for fn, n in byte_segments(data):
        pending += put_segment(fn, n)
        whole = len(pending) // 8 * 8
        yield to_bytes(pending[:whole])
        pending = pending[whole:]
    for layer, after in reversed(layers):
        pending += (format(unpack.LAYERS.index(type(layer)), "b")
                    + layer.write(after, put_uint))
    if layers:
        pending += format(zlib.crc32(original), "032b")
    yield to_bytes(pending)


def compress(data):
    return b"".join(compress_chunks(data))


def decompress(blob):
    return b"".join(decompress_chunks(blob))


def decompress_chunks(blob):
    r = Reader(to_bits(blob))
    layers = r.uint()
    if layers > unpack.MAX_LAYERS + 1:
        raise ValueError("compressed data is corrupt")
    chunks = map(to_bytes, decode_chunks(r))
    if not layers:
        yield from chunks
        return
    data = b"".join(chunks)
    for _ in range(layers):
        data = unpack.LAYERS[int(r.take(1))].read(r, data).undo(data)
    if zlib.crc32(data) != int(r.take(32), 2):
        raise ValueError("compressed data is corrupt")
    yield data


def explain(bits):
    parts = segments(bits)
    lines = [f"{n:>9} bits from {len(put_segment(fn, n)):>6}:  {fn}"
             for fn, n in parts]
    size = len(put_uint(len(bits))) + sum(len(put_segment(fn, n)) for fn, n in parts)
    lines.append(f"total: {len(bits)} bits -> {size} bits")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(prog="ansatz", description="Compress data into functions.")
    parser.add_argument("--version", action="version", version=f"ansatz {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("compress", "decompress"):
        p = sub.add_parser(name)
        p.add_argument("input")
        p.add_argument("output")
    p = sub.add_parser("explain", help="show the functions found")
    p.add_argument("input", help="a string of 0s and 1s, or a file path")
    args = parser.parse_args()

    if args.command == "explain":
        if args.input and set(args.input) <= {"0", "1"}:
            print(explain(args.input))
        else:
            with open(args.input, "rb") as f:
                layers, data = unpack.unpack(f.read())
            for layer, _ in layers:
                print(layer)
            print(explain(to_bits(data)))
        return
    with open(args.input, "rb") as f:
        data = f.read()
    pieces = (compress_chunks(data) if args.command == "compress"
              else decompress_chunks(data))
    size = 0
    with open(args.output, "wb") as f:
        for piece in pieces:
            size += f.write(piece)
    print(f"{len(data)} bytes -> {size} bytes", file=sys.stderr)


if __name__ == "__main__":
    main()
