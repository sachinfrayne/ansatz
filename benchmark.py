"""Compare ansatz with zlib and lzma. Sizes are in bytes."""

import lzma
import math
import random
import struct
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ansatz as az


def shrinking_gaps():
    return az.to_bytes("".join("1" + "0" * (g - 1) for g in range(1000, 0, -1)))


def lfsr(n):
    return az.to_bytes(az.Recurrence("0" * 27 + "1" + "00" + "1", "1" * 31).run("", 8 * n))


def random_walk(n):
    rng, v, out = random.Random(5), 100_000, []
    for _ in range(n):
        v += rng.randrange(-50, 51)
        out.append(struct.pack("<i", v))
    return b"".join(out)


def noisy_wave(n):
    rng = random.Random(6)
    return b"".join(struct.pack("<h", round(8000 * math.sin(k / 40) + rng.gauss(0, 10)))
                    for k in range(n))


def sensor_log(n):
    """Records of a 32-bit timestamp and two 16-bit readings."""
    rng, t, a, b, out = random.Random(7), 1_700_000_000, 2150, 480, []
    for _ in range(n):
        t += 60
        a += rng.randrange(-3, 4)
        b += rng.randrange(-5, 6)
        out.append(struct.pack("<Ihh", t, a, b))
    return b"".join(out)


CASES = {
    "0,1,0,1,...": b"\x55" * 60_000,
    "shrinking gaps": shrinking_gaps(),
    "xor recurrence (order 31)": lfsr(60_000),
    "squares, 32-bit ints": b"".join(struct.pack("<I", k * k) for k in range(15_000)),
    "noisy sensor, 16-bit": b"".join(
        struct.pack("<h", 500 + random.Random(k).randrange(-20, 20)) for k in range(30_000)),
    "random walk, 32-bit": random_walk(15_000),
    "noisy wave, 16-bit": noisy_wave(30_000),
    "sensor log, 3 columns": sensor_log(7_500),
    "source code (ansatz.py)": Path(az.__file__).read_bytes(),
    "random bytes": random.Random(0).randbytes(60_000),
}

def measure(name):
    data = CASES[name]
    start = time.perf_counter()
    blob = az.compress(data)
    seconds = time.perf_counter() - start
    assert az.decompress(blob) == data, name
    return (f"{name:<27}{len(data):>9}{len(blob):>9}{len(zlib.compress(data, 9)):>8}"
            f"{len(lzma.compress(data)):>8}{seconds:>9.1f}")


if __name__ == "__main__":
    print(f"{'data':<27}{'original':>9}{'ansatz':>9}{'zlib':>8}{'lzma':>8}{'seconds':>9}")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for line in pool.map(measure, CASES):
            print(line)
