"""Builds and wraps native.c and deflate.c. Needs a C compiler (cc) the first time it runs."""

import ctypes as C
import hashlib
import os
import subprocess
from pathlib import Path

FLAGS = ["-O3", "-std=gnu11", "-ffp-contract=off", "-shared", "-fPIC", "-Wall", "-Wextra"]


class Fit(C.Structure):
    _fields_ = [("slope", C.c_int64), ("start", C.c_uint64), ("cost", C.c_double),
                ("order", C.c_int), ("rice", C.c_int), ("linked", C.c_int)]


def _load():
    sources = [Path(__file__).with_name(name) for name in ("native.c", "deflate.c")]
    extra = os.environ.get("ANSATZ_CFLAGS", "").split()
    key = hashlib.sha256(b"".join(s.read_bytes() for s in sources) + repr(FLAGS + extra).encode()).hexdigest()[:16]
    library = sources[0].parent / "build" / f"native-{key}.so"
    if not library.exists():
        library.parent.mkdir(exist_ok=True)
        partial = library.with_suffix(f".{os.getpid()}.tmp")
        command = [os.environ.get("CC", "cc"), *FLAGS, *extra, *map(str, sources), "-o", str(partial), "-lm"]
        try:
            subprocess.run(command, check=True)
        except FileNotFoundError:
            raise RuntimeError("ansatz needs a C compiler; install one or set CC") from None
        os.replace(partial, library)
    lib = C.CDLL(str(library))
    for name, result, arguments in [
        ("predictor_new", C.c_void_p, [C.c_uint64]),
        ("predictor_free", None, [C.c_void_p]),
        ("predictor_learn", C.c_int, [C.c_void_p, C.c_char_p, C.c_uint64, C.c_void_p]),
        ("predictor_skip", C.c_int, [C.c_void_p, C.c_char_p, C.c_uint64]),
        ("predictor_decode", C.c_int, [C.c_void_p, C.c_char_p, C.c_uint64, C.c_char_p, C.c_uint64]),
        ("coding_cost", C.c_double, [C.c_char_p, C.c_uint64, C.c_void_p]),
        ("encode", C.c_uint64, [C.c_char_p, C.c_uint64, C.c_void_p, C.c_char_p]),
        ("solve_recurrence", C.c_int, [C.c_char_p, C.c_int, C.c_int, C.POINTER(C.c_uint64)]),
        ("counter_layouts", C.c_uint32, [C.c_char_p, C.c_int, C.POINTER(C.c_int),
                                         C.POINTER(C.c_int), C.c_int]),
        ("recurrence_reach", C.c_uint64, [C.c_char_p, C.c_uint64, C.c_int, C.c_uint64]),
        ("layout_score", C.c_double, [C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_int]),
        ("move_branches", None, [C.c_void_p, C.c_uint64, C.c_uint64, C.c_int, C.c_int]),
        ("code_kinds", None, [C.c_char_p, C.c_uint64, C.c_uint64, C.c_char_p]),
        ("deflate_like_zlib", C.c_uint64, [C.c_char_p, C.c_uint64, C.c_int, C.c_int, C.c_int, C.c_int,
                                           C.c_char_p, C.c_uint64, C.c_char_p]),
        ("fit_channels", C.c_double, [C.c_char_p, C.c_uint64, C.c_int, C.c_int, C.c_int,
                                      C.c_int, C.POINTER(Fit)]),
    ]:
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib


lib = _load()


class Predictor:
    """Predicts each bit of a stream from what came before it."""

    def __init__(self, total_bytes):
        self.handle = lib.predictor_new(total_bytes)
        if not self.handle:
            raise ValueError(f"not enough memory for {total_bytes} bytes")

    def __del__(self):
        if getattr(self, "handle", None):
            lib.predictor_free(self.handle)

    def learn(self, data):
        """See data; returns the probability given to each bit beforehand."""
        probs = (C.c_uint16 * (8 * len(data)))()
        if lib.predictor_learn(self.handle, data, len(data), probs):
            raise ValueError("more data than the predictor was made for")
        return probs

    def skip(self, data):
        """Remember data without learning from it, which is much faster."""
        if lib.predictor_skip(self.handle, data, len(data)):
            raise ValueError("more data than the predictor was made for")

    def decode(self, code, count):
        out = C.create_string_buffer(max(count, 1))
        if lib.predictor_decode(self.handle, code, len(code), out, count):
            raise ValueError("compressed data is corrupt")
        return out.raw[:count]


def coding_cost(data, probs, skip=0):
    """Bits needed to code data; probs[8 * skip] belongs to its first bit."""
    return lib.coding_cost(data, len(data), C.byref(probs, 16 * skip))


def encode(data, probs, skip=0):
    """Arithmetic code data; probs[8 * skip] belongs to its first bit.

    Returns the code as bytes and its length in bits.
    """
    out = C.create_string_buffer(16 * len(data) + 8)
    bits = lib.encode(data, len(data), C.byref(probs, 16 * skip), out)
    return C.string_at(out, -(-bits // 8)), bits


def solve_recurrence(bits, max_order):
    """(order, taps) of the shortest xor recurrence, or None."""
    taps = C.c_uint64()
    order = lib.solve_recurrence(bits.encode(), len(bits), max_order, C.byref(taps))
    return None if order < 0 else (order, taps.value)


def recurrence_reach(bits, order, taps):
    """How many of these bits the recurrence reproduces."""
    return lib.recurrence_reach(bits.encode(), len(bits), order, taps)


def counter_finder(layouts):
    """A function telling which (size, little) layouts start a quadratic."""
    count = len(layouts)
    sizes = (C.c_int * count)(*(size for size, _ in layouts))
    little = (C.c_int * count)(*(flag for _, flag in layouts))

    def find(data):
        mask = lib.counter_layouts(data, len(data), sizes, little, count)
        return [k for k in range(count) if mask >> k & 1] if mask else ()
    return find


def deflate(data, level, memory, strategy, window):
    """What zlib would compress data to, whichever zlib this machine has."""
    room = len(data) + len(data) // 8 + 1000
    out = C.create_string_buffer(room)
    size = lib.deflate_like_zlib(data, len(data), level, memory, strategy, window, out, room, None)
    if not size:
        raise ValueError("compressed data is corrupt")
    return C.string_at(out, size)


def deflates_to(data, packed, level, memory, strategy, window):
    """Whether deflate gives exactly these bytes; quick if it does not."""
    out = C.create_string_buffer(len(packed) + 1)
    return lib.deflate_like_zlib(data, len(data), level, memory, strategy, window,
                                 out, len(packed), packed) == len(packed)


def move_branches(data, start, end, kind, back):
    """Turn distances in the machine code in this bytearray into targets, or back."""
    lib.move_branches((C.c_char * len(data)).from_buffer(data), start, end, kind, back)


def code_kinds(data, block):
    """For each block: 0, or 1 for x86 or 2 for ARM machine code."""
    count = -(-len(data) // block)
    kinds = C.create_string_buffer(count + 1)
    lib.code_kinds(data, len(data), block, kinds)
    return kinds.raw[:count]


def layout_score(data, count, size, little, channels):
    return lib.layout_score(data, count, size, little, channels)


def fit_channels(data, count, size, little, channels, escape):
    """(cost in bits, one Fit per channel)."""
    fits = (Fit * channels)()
    return lib.fit_channels(data, count, size, little, channels, escape, fits), fits
