"""Check that a change does not make any kind of data compress worse.

    python3 regress.py          compare with baseline.json; fails on any loss
    python3 regress.py --save   accept the current sizes as the baseline

Every case is also decompressed and compared. Cases are the synthetic data in
benchmark.py plus real files; files missing on this machine are skipped.
"""

import gzip
import io
import json
import lzma
import math
import random
import struct
import re
import sys
import sysconfig
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ansatz as az
from benchmark import CASES

BASELINE = Path(__file__).with_name("baseline.json")
LIMIT = 200_000  # bytes used of each file
TOLERANCE = 0.002, 8  # a loss is more than this fraction and this many bytes
SOUNDS = Path("/System/Library/Sounds")
STDLIB = Path(sysconfig.get_paths()["stdlib"])

FILES = {
    "text: word list": "/usr/share/dict/words",
    "text: names": "/usr/share/dict/propernames",
    "text: bash manual": "/usr/share/man/man1/bash.1",
    "text: zsh manual": "/usr/share/man/man1/zshbuiltins.1",
    "text: services": "/etc/services",
    "text: plist": "/System/Library/CoreServices/SystemVersion.plist",
    "text: license": Path(__file__).with_name("LICENSE"),
    "source: argparse": STDLIB / "argparse.py",
    "source: topics": STDLIB / "pydoc_data/topics.py",
    "program: ls": "/bin/ls",
    "program: cat": "/bin/cat",
    "audio 24-bit stereo: Tink": SOUNDS / "Tink.aiff",
    "audio 24-bit stereo: Frog": SOUNDS / "Frog.aiff",
    "audio 24-bit stereo: Morse": SOUNDS / "Morse.aiff",
}


def more_synthetic():
    rng = random.Random(20)
    rows = [(1_700_000_000 + 60 * k, rng.choice(["north", "south", "east"]),
             round(20 + 5 * math.sin(k / 50) + rng.gauss(0, 0.2), 2), rng.randrange(1000))
            for k in range(3000)]
    pixels = bytes(max(0, min(255, round(v + rng.gauss(0, 2))))
                   for y in range(150) for x in range(200)
                   for v in (x, y, 128 + 60 * math.sin((x + y) / 30)))
    orders = [(rng.randrange(100, 9999), rng.randrange(1, 60)) for _ in range(3000)]
    return {
        "table: sales with totals": "".join(
            f"{p / 100:.2f},{q},{p * q / 100:.2f},{p * q / 500:.2f}\n" for p, q in orders).encode(),
        "records: orders with totals": b"".join(struct.pack("<3i", p, q, p * q) for p, q in orders),
        "table: csv": "".join(f"{t},{a},{b},{c}\n" for t, a, b, c in rows).encode(),
        "table: json lines": "".join(
            json.dumps({"time": t, "site": a, "temp": b, "count": c}) + "\n"
            for t, a, b, c in rows).encode(),
        "floats: 32-bit wave": b"".join(
            struct.pack("<f", math.sin(k / 40)) for k in range(15_000)),
        "floats: 64-bit prices": b"".join(
            struct.pack("<d", round(100 + rng.gauss(0, 3), 2)) for _ in range(7_500)),
        "image: rgb with noise": pixels,
    }


def cases():
    # The source code case changes whenever ansatz.py does.
    found = {f"synthetic: {name}": data for name, data in CASES.items()
             if not name.startswith("source code")}
    found.update(more_synthetic())
    for name, path in FILES.items():
        path = Path(path)
        if path.exists():
            found[name] = path.read_bytes()[:LIMIT]
    # 16-bit mono versions of the sounds: the top 2 bytes of the left channel.
    for name in ("Tink", "Frog", "Morse"):
        data = found.get(f"audio 24-bit stereo: {name}")
        if data:
            at = data.find(b"SSND") + 16
            left = (data[i + 1:i - 1:-1] if i else data[1::-1]
                    for i in range(at, len(data) - 5, 6))
            found[f"audio 16-bit mono: {name}"] = b"".join(left)
    found.update(packed())
    return found


def packed():
    """Files that are compressed already, some inside others."""
    texts = [(STDLIB / f"{name}.py").read_bytes() for name in ("argparse", "ast", "bdb")]
    zipped = io.BytesIO()
    with zipfile.ZipFile(zipped, "w", zipfile.ZIP_DEFLATED) as z:
        for k, text in enumerate(texts):
            z.writestr(zipfile.ZipInfo(f"part{k}.py"), text, zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("inner.gz"), gzip.compress(texts[0][:50_000], mtime=0),
                   zipfile.ZIP_DEFLATED)
    rows = b"".join(b"\0" + bytes((x * y >> 6) & 255 for x in range(300)) for y in range(300))
    chunk = lambda kind, body: (len(body).to_bytes(4, "big") + kind + body
                                + zlib.crc32(kind + body).to_bytes(4, "big"))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 300, 300, 8, 0, 0, 0, 0))
           + b"".join(chunk(b"IDAT", zlib.compress(rows, 9)[i:i + 8192])
                      for i in range(0, len(zlib.compress(rows, 9)), 8192)) + chunk(b"IEND", b""))
    return {"packed: gzip": gzip.compress(texts[1], mtime=0), "packed: zip": zipped.getvalue(),
            "packed: png": png}


def measure(case):
    name, data = case
    start = time.perf_counter()
    blob = az.compress(data)
    seconds = time.perf_counter() - start
    return (name, len(data), len(blob), len(zlib.compress(data, 9)),
            len(lzma.compress(data)), seconds, az.decompress(blob) == data)


def main():
    if "--export" in sys.argv:
        folder = Path(sys.argv[sys.argv.index("--export") + 1])
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in cases().items():
            (folder / re.sub(r"[^A-Za-z0-9.]+", "-", name).strip("-")).write_bytes(data)
        return
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    sizes, failures = {}, []
    print(f"{'data':<38}{'original':>9}{'before':>8}{'now':>8}{'change':>9}"
          f"{'zlib':>8}{'lzma':>8}{'sec':>6}")
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name, size, now, z, l, seconds, exact in pool.map(measure, cases().items()):
            sizes[name], before = now, baseline.get(name)
            note = ""
            if not exact:
                note = "  WRONG OUTPUT"
            elif before and now - before > max(TOLERANCE[0] * before, TOLERANCE[1]):
                note = "  WORSE"
            if note:
                failures.append(name + note)
            change = f"{100 * (now - before) / before:+.1f}%" if before else "new"
            print(f"{name:<38}{size:>9}{before or '':>8}{now:>8}{change:>9}"
                  f"{z:>8}{l:>8}{seconds:>6.1f}{note}")
    if "--save" in sys.argv and not any("WRONG" in f for f in failures):
        BASELINE.write_text(json.dumps(sizes, indent=1) + "\n")
        print("saved as the baseline")
    elif failures:
        sys.exit(f"{len(failures)} failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
