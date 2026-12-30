"""Benchmark Ansatz against other compressors on any files.

    python3 bench.py run results.json FILE...     measure (skips what is done)
    python3 bench.py table results.json           print Markdown tables

Every result is decompressed and compared with the original. Times are CPU
seconds, so running several jobs at once affects them only slightly. Compressors
that are not installed are skipped.
"""

import argparse
import filecmp
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANSATZ = f"{sys.executable} {Path(__file__).with_name('ansatz.py')}"

# name: (compress, decompress), run by a shell with $in, $z and $out set.
TOOLS = {
    "lz4 -12": ("lz4 -q -12 -c $in > $z", "lz4 -q -dc $z > $out"),
    "gzip -9": ("gzip -9 -c $in > $z", "gzip -dc $z > $out"),
    "bzip2 -9": ("bzip2 -9 -c $in > $z", "bzip2 -dc $z > $out"),
    "brotli -q 11": ("brotli -q 11 --lgwin=24 -c $in > $z", "brotli -dc $z > $out"),
    "zstd -22": ("zstd -q --ultra -22 --long=30 -c $in > $z",
                 "zstd -q -d --long=30 -c $z > $out"),
    "xz -9e": ("xz -9e -T1 -c $in > $z", "xz -dc $z > $out"),
    "7-Zip PPMd": ("7zz a -t7z -mx=9 -m0=PPMd -bso0 -bsp0 $z.7z $in && mv $z.7z $z",
                   "7zz e -so -bsp0 $z > $out"),
    "zpaq -m5": ("zpaq add $z.zpaq $in -m5 -t1 >/dev/null 2>&1 && mv $z.zpaq $z",
                 "mv $z $z.zpaq && zpaq x $z.zpaq $in -to $out -t1 >/dev/null 2>&1"),
    "ansatz": (f"{ANSATZ} compress $in $z 2>/dev/null",
               f"{ANSATZ} decompress $z $out 2>/dev/null"),
}


def shell(command, env):
    """Run a command; returns its CPU seconds and peak memory in bytes."""
    process = subprocess.Popen(["/bin/sh", "-c", command], env={**os.environ, **env})
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode:
        raise RuntimeError(f"failed ({process.returncode}): {command}")
    scale = 1 if sys.platform == "darwin" else 1024
    return usage.ru_utime + usage.ru_stime, usage.ru_maxrss * scale


def measure(tool, path):
    with tempfile.TemporaryDirectory() as folder:
        env = {"in": str(path), "z": f"{folder}/packed", "out": f"{folder}/restored"}
        start = time.time()
        compress, decompress = TOOLS[tool]
        pack_seconds, pack_memory = shell(compress, env)
        size = os.path.getsize(env["z"])
        unpack_seconds, unpack_memory = shell(decompress, env)
        return {"file": path.name, "original": path.stat().st_size, "tool": tool,
                "bytes": size, "compress_cpu_s": round(pack_seconds, 2),
                "decompress_cpu_s": round(unpack_seconds, 2),
                "peak_memory": max(pack_memory, unpack_memory),
                "elapsed_s": round(time.time() - start, 1),
                "verified": filecmp.cmp(path, env["out"], shallow=False)}


def run(results, files, jobs, only):
    done = json.loads(results.read_text()) if results.exists() else []
    seen = {(r["file"], r["tool"]) for r in done}
    lock = threading.Lock()

    def job(task):
        tool, path = task
        try:
            record = measure(tool, path)
        except RuntimeError as error:
            print(f"{path.name}: {tool}: {error}", flush=True)
            return
        with lock:
            done.append(record)
            results.write_text(json.dumps(done, indent=1) + "\n")
        print(f"{path.name:<16}{tool:<14}{record['bytes']:>12}"
              f"{record['compress_cpu_s']:>9}{record['decompress_cpu_s']:>9}"
              f"{'' if record['verified'] else '  WRONG OUTPUT'}", flush=True)

    tools = [t for t in TOOLS if (not only or t in only)
             and shutil.which(TOOLS[t][0].split()[0])]
    # Slowest first, so that one long job does not run alone at the end.
    tasks = sorted(((t, p) for p in files for t in tools if (p.name, t) not in seen),
                   key=lambda task: (task[0] == "ansatz", task[1].stat().st_size),
                   reverse=True)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(job, tasks))


def table(results):
    records = json.loads(results.read_text())
    bad = [r for r in records if not r["verified"]]
    if bad:
        sys.exit(f"not verified: {bad}")
    tools = [t for t in TOOLS if any(r["tool"] == t for r in records)]
    files = list(dict.fromkeys(sorted((r["file"] for r in records), key=str.lower)))
    found = {(r["file"], r["tool"]): r for r in records}
    print("| File | Original | " + " | ".join(tools) + " |")
    print("|---|" + "---:|" * (len(tools) + 1))
    for name in files:
        row = [found.get((name, t)) for t in tools]
        best = min(r["bytes"] for r in row if r)
        cells = ["" if not r else f"**{r['bytes']}**" if r["bytes"] == best
                 else str(r["bytes"]) for r in row]
        print(f"| {name} | {next(r for r in row if r)['original']} | "
              + " | ".join(cells) + " |")
    whole = [f for f in files if all((f, t) in found for t in tools)]
    original = sum(found[f, tools[0]]["original"] for f in whole)
    print(f"\nTotals over the {len(whole)} files every tool completed "
          f"({original} bytes):\n")
    print("| Tool | Total bytes | Ratio | Smallest on | Compress MB/s | Decompress MB/s |")
    print("|---|---:|---:|---:|---:|---:|")
    for tool in tools:
        rows = [found[f, tool] for f in whole]
        total = sum(r["bytes"] for r in rows)
        wins = sum(r["bytes"] == min(found[r["file"], t]["bytes"] for t in tools)
                   for r in rows)
        speeds = [original / 1e6 / max(0.01, sum(r[k] for r in rows))
                  for k in ("compress_cpu_s", "decompress_cpu_s")]
        print(f"| {tool} | {total} | {original / total:.2f} | {wins} | "
              f"{speeds[0]:.2f} | {speeds[1]:.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("results", type=Path)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--only", action="append", help="run only this tool")
    p = sub.add_parser("table")
    p.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.results, [f.resolve() for f in args.files], args.jobs, args.only)
    else:
        table(args.results)


if __name__ == "__main__":
    main()
