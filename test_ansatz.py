import os
import hashlib
import math
import random
import struct
import subprocess
import sys
import unittest
import zlib
from pathlib import Path

import ansatz as az
import native
import unpack


def ones_at(positions, n):
    marks = set(positions)
    return "".join("1" if i in marks else "0" for i in range(n))


class RoundTrip(unittest.TestCase):
    def check(self, bits):
        code = az.encode_bits(bits)
        self.assertEqual(az.decode_bits(code), bits)
        return len(code)

    def test_every_short_string(self):
        for n in range(11):
            for v in range(1 << n):
                self.check(format(v, f"0{n}b") if n else "")

    def test_random_mixtures(self):
        rng = random.Random(1)
        for _ in range(300):
            bits = ""
            for _ in range(rng.randrange(1, 6)):
                n = rng.randrange(1, 400)
                fn = rng.choice([
                    az.Literal("".join(rng.choice("01") for _ in range(n))),
                    az.Recurrence("0110001", "1011010"),
                    az.Gaps(rng.choice("01"), rng.randrange(9),
                            rng.randrange(1, 30), rng.randrange(-3, 4)),
                    az.Counter(rng.randrange(9), rng.randrange(256),
                               rng.randrange(-99, 99), rng.randrange(-9, 9)),
                ])
                bits += fn.run(bits, n)
            self.check(bits)

    def test_bytes(self):
        rng = random.Random(2)
        for data in (b"", b"\0", b"\0\0\1", b"hello " * 500,
                     rng.randbytes(3000), bytes(range(256)) * 20):
            self.assertEqual(az.decompress(az.compress(data)), data)

    def test_random_data_overhead_is_small(self):
        data = random.Random(3).randbytes(4096)
        self.assertLessEqual(len(az.compress(data)), len(data) + 10)


    def test_noisy_edge_cases(self):
        rng = random.Random(7)
        for kind, (width, endian) in enumerate(az.INT_KINDS):
            top = (1 << width) - 1
            for base in (0, top, top // 2):  # errors wrap around the word size
                values = [(base + rng.randrange(-3, 4)) & top for _ in range(200)]
                values[50] = rng.randrange(top + 1)  # outlier
                data = b"".join(v.to_bytes(width // 8, endian) for v in values)
                bits = az.to_bits(data)
                self.check(bits)
                for channels in (1, 2, 5, 8):
                    _, fits = native.fit_channels(data, 200, width // 8, endian == "little",
                                                  channels, az.RICE_ESCAPE)
                    fn = az.Noisy.build(data, kind, fits)
                    code = fn.params()
                    self.assertEqual(az.Noisy.read(az.Reader(code), len(bits)), fn)
                    self.assertEqual(fn.run("", len(bits)), bits)

    def test_noisy_orders(self):
        rng = random.Random(8)
        for order in range(4):
            head = [500, 3 << 16] if order == 0 else [500] * order
            errors = [rng.randrange(-9, 10) for _ in range(300)]
            fn = az.Noisy(3, [False], [az.Track(order, 3, head, errors)])
            n = 32 * (300 + order)
            bits = fn.run("", n)
            self.assertEqual(az.Noisy.read(az.Reader(fn.params()), n), fn)
            self.check(bits)


    def test_noisy_never_makes_results_worse(self):
        rng = random.Random(10)
        phrases = [rng.randbytes(12) for _ in range(20)]
        text = b"".join(rng.choice(phrases) for _ in range(400))
        ramp = b"".join(struct.pack("<h", 5 * k + rng.randrange(9)) for k in range(900))
        for data in (text, ramp, text + ramp + text):
            bits = az.to_bits(data)
            exact = az.CostSoFar(az.greedy(bits, 8, (), (), az.Known(bits, 8))).costs[-1]
            self.assertLessEqual(az.CostSoFar(az.segments(bits)).costs[-1], exact)
            self.check(bits)


    def test_predictor_alone(self):
        rng = random.Random(13)
        for data in (b"", b"a", b"abc" * 400, rng.randbytes(2000), b"\xff" * 3000):
            code, _ = native.encode(data, native.Predictor(len(data)).learn(data))
            self.assertEqual(native.Predictor(len(data)).decode(code, len(data)), data)
            self.assertLess(len(code), len(data) * 1.02 + 9)

    def test_text_mixed_with_functions(self):
        """Predicted segments share one model across what lies between them."""
        rng = random.Random(14)
        text = Path(az.__file__).read_bytes()
        ramp = b"".join(struct.pack("<I", 9 * k) for k in range(300))
        noisy = b"".join(struct.pack("<h", 5 * k + rng.randrange(9)) for k in range(900))
        data = text[:3000] + ramp + text[3000:6000] + noisy + text[1000:4000]
        kinds = [type(fn) for fn, _ in az.segments(az.to_bits(data))]
        between = kinds[kinds.index(az.Predicted):len(kinds) - kinds[::-1].index(az.Predicted)]
        self.assertIn(az.Counter, between)
        self.assertEqual(az.decompress(az.compress(data)), data)

    def test_beats_zlib_on_text(self):
        data = Path(az.__file__).read_bytes()
        self.assertLess(len(az.compress(data)), len(zlib.compress(data, 9)))


    def test_predictor_stays_stable_on_repetitive_text(self):
        """The mixer once diverged on this kind of input."""
        data = b"".join(b"%06d\n" % (k * 7) for k in range(40_000))
        code, _ = native.encode(data, native.Predictor(len(data)).learn(data))
        self.assertLess(len(code), len(data) // 8)

    def test_several_chunks(self):
        rng = random.Random(15)
        text = Path(az.__file__).read_bytes()
        ramp = b"".join(struct.pack("<I", 9 * k) for k in range(3000))
        data = text + ramp + b"\0" * 50_000 + rng.randbytes(5000) + text[:9999] + ramp
        whole = az.CHUNK
        try:
            for az.CHUNK in (4096, 40_000, 65_537):
                self.assertEqual(az.decompress(az.compress(data)), data)
        finally:
            az.CHUNK = whole


def numbers(size, order, signed, channels, row=0, count=3000, seed=16):
    """Smooth noisy integers, in rows if asked, after a header of odd length."""
    rng = random.Random(seed)
    middle = 0 if signed else 1 << (8 * size - 1)
    swing = 40 if size == 1 else 5000
    out, above = bytearray(b"head\0\1\2"), [0] * (row or 1)
    for k in range(count):
        for c in range(channels):
            v = swing * math.sin(k / 60 + c) + rng.gauss(0, swing / 300)
            if row:
                above[k % row] = v = 0.9 * above[k % row] + 0.1 * v + rng.gauss(0, swing / 300)
            out += (middle + round(v)).to_bytes(size, order, signed=signed)
    return bytes(out)


class Layouts(unittest.TestCase):
    """Binary data whose layout the predictor has to work out."""

    def test_round_trips(self):
        for size in (1, 2, 3, 4, 8):
            for order in ("big", "little"):
                for signed in (False, True):
                    for channels, row in ((1, 0), (2, 0), (1, 100)):
                        with self.subTest(size=size, order=order, signed=signed,
                                          channels=channels, row=row):
                            data = numbers(size, order, signed, channels, row, count=900)
                            self.assertEqual(az.decompress(az.compress(data)), data)

    def test_all_formats_compress_alike(self):
        """The same numbers cost about the same in any width or byte order."""
        def size_of(*form):
            data = numbers(*form)
            return len(native.encode(data, native.Predictor(len(data)).learn(data))[0])
        usual = size_of(2, "big", True, 1)
        for size in (2, 3, 4):
            for order in ("big", "little"):
                for signed in (False, True):
                    with self.subTest(size=size, order=order, signed=signed):
                        self.assertLess(size_of(size, order, signed, 1), 1.25 * usual)

    def test_extreme_numbers(self):
        rng = random.Random(17)
        for size in (1, 2, 4, 8):
            ends = [0, 1, (1 << 8 * size) - 1, 1 << (8 * size - 1), (1 << (8 * size - 1)) - 1]
            data = b"".join(rng.choice(ends).to_bytes(size, "little") for _ in range(4000 // size))
            self.assertEqual(az.decompress(az.compress(data)), data)

    def test_layout_changes_midway(self):
        data = b"".join(numbers(size, order, True, channels, row, seed=size) for size, order, channels, row
                        in ((2, "little", 2, 0), (1, "big", 3, 90), (4, "big", 1, 0), (2, "big", 1, 700)))
        self.assertEqual(az.decompress(az.compress(data)), data)


def sales(rng, count):
    """Rows whose last columns follow from the first ones."""
    rows = []
    for _ in range(count):
        price, many, share = rng.randrange(100, 9999), rng.randrange(1, 60), rng.randrange(1, 9999)
        rows.append((price, many, price * many, share, 10_000 - share))
    return rows


class Detective(unittest.TestCase):
    """Numbers computed from other numbers."""

    def cost(self, data):
        code, _ = native.encode(data, native.Predictor(len(data)).learn(data))
        self.assertEqual(native.Predictor(len(data)).decode(code, len(data)), data)
        return len(code)

    def test_text_columns(self):
        rows = sales(random.Random(21), 1500)
        full = "".join(f"{p / 100:.2f},{q},{t / 100:.2f},{s / 100:.2f},{r / 100:.2f}\n"
                       for p, q, t, s, r in rows).encode()
        given = "".join(f"{p / 100:.2f},{q},{s / 100:.2f}\n" for p, q, _, s, _ in rows).encode()
        self.assertLess(self.cost(full), 1.35 * self.cost(given))

    def test_binary_columns(self):
        rows = sales(random.Random(22), 3000)
        full = b"".join(struct.pack("<5i", *row) for row in rows)
        given = b"".join(struct.pack("<3i", p, q, s) for p, q, _, s, _ in rows)
        self.assertLess(self.cost(full), 1.35 * self.cost(given))

    def test_odd_numbers(self):
        rng = random.Random(23)
        pieces = ["0", "00", "007", "-", "--5", "1,234", "12,34", "1,234,567.89", "1.2.3.4", ".", ",",
                  "9" * 14, "9" * 15, "9" * 16, "9" * 40, "0." + "0" * 14, "0." + "1" * 20, "-0", "-0.0",
                  "3.", "5,", "x9", "9x", "1e9", "-999,999,999,999,999", "\n", " ", "%", "\xe9"]
        for _ in range(30):
            few = rng.sample(pieces, 6)
            self.cost("".join(rng.choice(few) + rng.choice(["", " ", ",", "\n"])
                              for _ in range(400)).encode())


# Changes whenever the format does; must not depend on the machine.
KNOWN = "82969e32f444ee2448e38993134213c7390feda87d9b56eba1f9ad947ddcf58c"


def gzip_of(data):
    """A gzip file made without the zlib of this machine."""
    return (b"\x1f\x8b\x08" + bytes(7) + native.deflate(data, 6, 8, 0, -15)
            + struct.pack("<II", zlib.crc32(data), len(data)))


class Unpacking(unittest.TestCase):
    """Compressed streams and machine code inside data."""

    def check(self, data, kinds):
        layers, inner = unpack.unpack(data)
        self.assertEqual([type(layer).__name__ for layer, _ in layers], kinds)
        self.assertEqual(az.decompress(az.compress(data)), data)
        return inner

    def test_every_setting_and_window(self):
        text = Path(az.__file__).read_bytes()[:20_000]
        for level in range(1, 10):
            for window in (-15, 9, 12, 15):
                with self.subTest(level=level, window=window):
                    packed = native.deflate(text, level, 8, 0, window)
                    head = gzip_of(b"")[:10] if window < 0 else b"before"
                    layers, inner = unpack.unpack(head + packed + b"after")
                    self.assertEqual(len(layers), 1)
                    self.assertTrue(inner.endswith(b"after" + text))
                    self.assertEqual(layers[0][0].undo(inner), head + packed + b"after")

    def test_nested(self):
        data = Path(az.__file__).read_bytes()[:9000]
        for _ in range(3):
            data = b"x" + gzip_of(data + bytes(range(256)))
        inner = self.check(data, ["Streams"] * 3)
        self.assertIn(b"import argparse", inner)

    def test_damaged_and_foreign_streams_stay(self):
        packed = bytearray(gzip_of(Path(az.__file__).read_bytes()))
        self.check(bytes(packed[:-300]), [])
        for at in range(20, len(packed), len(packed) // 12):
            packed[at] ^= 1  # may still be a stream, of other content
            self.assertEqual(az.decompress(az.compress(bytes(packed))), packed)
            packed[at] ^= 1
        for start in (b"PK\3\4", b"\x1f\x8b\x08", b"\x89PNG\r\n\x1a\n", b"\x78\x9c"):
            for tail in (b"", b"\0", b"\xff" * 40, bytes(40)):
                self.check(start + tail, [])

    @unittest.skipIf("ng" in zlib.ZLIB_RUNTIME_VERSION, "zlib-ng makes other choices")
    def test_deflate_matches_zlib(self):
        """Ours must choose as zlib does; compared where zlib is the original."""
        rng = random.Random(24)
        text = Path(az.__file__).read_bytes() * 3
        kinds = [text, rng.randbytes(90_000), bytes(80_000), b"ab" * 40_000,
                 text[:30_000] + rng.randbytes(70_000) + bytes(300) + text]
        for _ in range(150):
            data, start = rng.choice(kinds), rng.randrange(20_000)
            data = data[start:start + int(10 ** rng.uniform(0, 5))]
            level, memory, strategy = rng.randrange(1, 10), rng.randrange(1, 10), rng.randrange(2)
            window = rng.choice((-15, -9, 9, 12, 15))
            packer = zlib.compressobj(level, zlib.DEFLATED, window, memory, strategy)
            expected = packer.compress(data) + packer.flush()
            with self.subTest(size=len(data), level=level, memory=memory, window=window):
                self.assertEqual(native.deflate(data, level, memory, strategy, window), expected)
                self.assertTrue(native.deflates_to(data, expected, level, memory, strategy, window))
                self.assertFalse(native.deflates_to(data, expected[:-1] + b"?!", level, memory, strategy, window))

    def test_known_output(self):
        """Fixed inputs must always give these bytes, on any machine."""
        rows = sales(random.Random(25), 400)
        inputs = [b"".join(struct.pack("<5i", *row) for row in rows),
                  "".join("%d,%d,%d\n" % row[:3] for row in rows).encode(),
                  numbers(2, "little", True, 2), numbers(3, "big", False, 1, 90),
                  gzip_of(b"the same words, again and again, " * 200 + bytes(range(256)))]
        found = hashlib.sha256(b"".join(map(az.compress, inputs))).hexdigest()
        self.assertEqual(found, KNOWN)

    def test_wrong_rebuild_is_reported(self):
        text = Path(az.__file__).read_bytes()
        blob = az.compress(gzip_of(text))
        usual = unpack.deflate
        try:
            unpack.deflate = lambda *args: usual(*args)[:-1] + bytes([usual(*args)[-1] ^ 1])
            with self.assertRaises(ValueError):
                az.decompress(blob)
        finally:
            unpack.deflate = usual

    def test_branches(self):
        rng = random.Random(18)
        targets = [rng.randrange(200_000) for _ in range(30)]
        x86, arm = bytearray(rng.randbytes(50_001)), bytearray(rng.randbytes(50_000))
        for i in range(0, 49_990, 20):
            x86[i:i + 5] = b"\xe8" + struct.pack("<i", rng.choice(targets) - i)
        for i in range(0, 49_990, 20):
            arm[i:i + 4] = struct.pack("<I", 0x94000000 | (rng.choice(targets) - i // 4) & 0x3FFFFFF)
        self.check(bytes(x86), ["Branches"])
        self.check(bytes(arm), ["Branches"])
        for kind in (1, 2):  # any bytes must come back, whatever they are
            for start, end in ((0, 5000), (3, 4999), (7, 7), (4990, 5000)):
                data = bytearray(rng.choices(b"\xe8\xe9\0\xff\x94\x97\x90\xb0", k=5000))
                before = bytes(data)
                native.move_branches(data, start, end, kind, False)
                native.move_branches(data, start, end, kind, True)
                self.assertEqual(data, before)


class FindsFunctions(unittest.TestCase):
    def check(self, bits, kind, limit):
        self.assertIsInstance(az.segments(bits)[0][0], kind)
        code = az.encode_bits(bits)
        self.assertEqual(az.decode_bits(code), bits)
        self.assertLess(len(code), limit)

    def test_alternating(self):
        bits = "".join(str(n % 2) for n in range(100_000))
        # Both "b(n) = b(n-2)" and "a one every 2 bits" describe this exactly.
        self.check(bits, (az.Recurrence, az.Gaps), 100)

    def test_xor_recurrence(self):
        bits = az.Recurrence("0" * 27 + "1001", "1" * 31).run("", 50_000)
        self.check(bits, az.Recurrence, 150)

    def test_shrinking_gaps(self):
        bits, gap = "", 200
        while gap:
            bits += "1" + "0" * (gap - 1)
            gap -= 1
        self.check(bits, az.Gaps, 100)

    def test_square_positions(self):
        self.check(ones_at((k * k for k in range(200)), 40_000), az.Gaps, 100)

    def test_counters(self):
        for fmt in ("<I", ">I", "<Q", ">H"):
            data = b"".join(struct.pack(fmt, 7 + 3 * k) for k in range(5000))
            self.check(az.to_bits(data), az.Counter, 200)


    def test_noisy_line(self):
        rng = random.Random(9)
        data = b"".join(struct.pack("<h", 3 * k - 9000 + rng.randrange(-20, 21))
                        for k in range(5000))
        self.check(az.to_bits(data), az.Noisy, 7 * 5000)

    def test_channels(self):
        """Interleaved channels are separated, for every width and offset."""
        rng = random.Random(11)
        for fmt, channels in (("<h", 2), (">h", 3), ("<i", 4), ("24", 2)):
            out, level = b"", [rng.randrange(-9999, 9999) for _ in range(channels)]
            for _ in range(1500):
                for c in range(channels):
                    level[c] += rng.randrange(-8, 9)
                    v = level[c]
                    out += (v.to_bytes(3, "big", signed=True) if fmt == "24"
                            else struct.pack(fmt, v))
            for header in (b"", b"RIFF?", b"0123456789"):
                bits = az.to_bits(header + out)
                code = az.encode_bits(bits)
                self.assertEqual(az.decode_bits(code), bits)
                found = {len(fn.tracks) for fn, n in az.segments(bits)
                         if isinstance(fn, az.Noisy) and n > 5000}
                self.assertEqual(found, {channels}, (fmt, header))
                self.assertLess(len(code), 7 * 1500 * channels, (fmt, header))

    def test_linked_channels(self):
        rng = random.Random(12)
        out = b""
        for _ in range(2000):
            v = rng.randrange(-9999, 9999)
            out += struct.pack("<hh", v, v + rng.randrange(-3, 4))
        fn = az.segments(az.to_bits(out))[0][0]
        self.assertEqual(fn.linked, [False, True])


class NativeCode(unittest.TestCase):
    def test_same_output_and_no_undefined_behaviour(self):
        """Files must decode on any machine, so nothing may depend on how the
        compiler treats an overflow or a stray index."""
        script = (
            "import hashlib, random, struct, ansatz as az\n"
            "from test_ansatz import numbers, sales\n"
            "sure = b'the same line again and again\\n' * 3000\n"
            "words = b''.join(b'%06d\\n' % (7 * k) for k in range(9000))\n"
            "source = open(az.__file__, 'rb').read()\n"
            "noise = random.Random(1).randbytes(3000)\n"
            "forms = [(1, 'big', False, 3, 90), (2, 'little', True, 2), (3, 'big', True, 1),\n"
            "         (4, 'little', False, 1, 100), (8, 'big', True, 1), (8, 'little', False, 1)]\n"
            "binary = [numbers(*form) for form in forms]\n"
            "ends = [0, 1, 2**63 - 1, 2**63, 2**64 - 1]\n"
            "wild = b''.join(random.Random(k).choice(ends).to_bytes(8, 'little') for k in range(900))\n"
            "rows = sales(random.Random(2), 900)\n"
            "table = ''.join('%.2f,%d,%.2f,%d\\n' % (p / 100, q, p * q / 100, s) for p, q, _, s, _ in rows).encode()\n"
            "fields = b''.join(struct.pack('<5i', *row) for row in rows)\n"
            "for data in (sure + noise + sure, words, source, noise + source, wild, table, fields, *binary):\n"
            "    print(hashlib.sha256(az.compress(data)).hexdigest())\n")
        outputs = set()
        for flags in ("", "-O0", "-O1 -fsanitize=undefined"):
            result = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True,
                cwd=Path(az.__file__).parent, env={**os.environ, "ANSATZ_CFLAGS": flags})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("runtime error", result.stderr)
            outputs.add(result.stdout)
        self.assertEqual(len(outputs), 1)


class RejectsBadInput(unittest.TestCase):
    def test_truncated(self):
        blob = az.compress(random.Random(4).randbytes(100))
        with self.assertRaises(ValueError):
            az.decompress(blob[:50])
        with self.assertRaises(ValueError):
            az.decompress(b"")


if __name__ == "__main__":
    unittest.main()
