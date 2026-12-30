# Ansatz

Lossless compression that guesses a function for your data, then stores only what
the guess got wrong. In mathematics, an *ansatz* is an educated guess at the form
of a solution, corrected afterwards.

This is an experiment (version 0.1.0), not yet a format to keep files in. It needs
Python 3.9+ and a C compiler, which is run automatically the first time. There
are no other dependencies.

## The idea

Any bit string b(0), b(1), ... can be written as a sum, total = Σ b(n) · 2^-n.
If a short formula produces the terms b(n), the formula plus a length replaces
the data, however long the data is.

Real data is rarely one formula, so the compressor cuts it into segments and
stores a short function for each one:

| Function | Form | Good for |
|---|---|---|
| Recurrence | b(n) = b(n-i) xor b(n-j) xor ... | short periods, shift-register sequences |
| Gaps | ones at p(k), p quadratic | 1000000000100000000100000001 |
| Counter | integers v(k), v quadratic mod 2^w | IDs, timestamps, index arrays |
| Noisy | integers v(k) = f(k) + e(k), errors e(k) stored, in 1 to 8 channels | measurements, audio, records |
| Predicted | each bit guessed from earlier bytes, surprises stored | text, source code, programs |
| Copy | b(n) = b(n-d) | repeated content, long periods |
| Literal | the bits themselves | everything else |

Functions are solved for, not guessed: Berlekamp-Massey finds the shortest
recurrence, and differences between terms give the quadratics.

Noisy functions keep the result lossless by storing the errors. f is a fitted
line, or a polynomial through the previous 1 to 3 values, and the errors are
Rice coded so small ones take few bits (the approach FLAC uses for audio). A
noisy function is used only where it beats the exact functions over the same
range.

Interleaved data, such as stereo audio or fixed-size records, is split into up
to 8 channels, each with its own function. A channel can also be stored as its
difference from the one before it, which is small when the two are alike.
Integers can be 8, 16, 24, 32, or 64 bits wide, in either byte order.

Predicted segments work on the same principle with a function that learns. It
guesses each bit from what followed the same recent bytes or words earlier, and
an arithmetic coder stores only how wrong it was. The decoder makes the same
guesses, so the model itself takes no space. After the search for functions, a
second pass replaces any stretch that is cheaper to predict. Where a quick look
finds no function that could win, data goes straight to the predictor.

Before all this, zip, gzip, PNG, and zlib streams inside the data are undone, to
any depth up to 4, if compressing their contents again gives the same bytes.
Call targets in x86 and ARM code are made absolute.

The predictor also works out how binary data is laid out (record length, integer
format, image rows) and looks for numbers computed from other numbers, such as a
total that is a price times a quantity, in text and in binary records.

Everything is deterministic: a file always compresses to the same bytes. No
result of the system's zlib or math library affects them. Builds for
macOS and Linux, on ARM and Intel (emulated), give identical output. Windows has
not been tried.

## Files

- `ansatz.py`: the functions, the search, the format, and the command line
- `native.c`: the predictor and the inner loops of the search
- `deflate.c`: compresses exactly as zlib does, to rebuild zip and gzip data
- `native.py`: compiles and wraps the C files
- `unpack.py`: undoes compression inside the data, and relative code addresses
- `bench.py`: compares Ansatz with other compressors on any files
- `benchmark.py`: a quick look at the synthetic cases
- `regress.py`: checks that a change makes no kind of data compress worse

## Usage

```bash
python3 ansatz.py explain 1000000000100000000100000001
python3 ansatz.py compress INPUT OUTPUT
python3 ansatz.py decompress INPUT OUTPUT
python3 -m unittest
python3 benchmark.py
python3 regress.py
```

## Results

Unless marked as published, every number here was measured with `bench.py`,
which also decompresses each file and compares it with the original. Sizes are
in bytes, bold marks the smallest of all nine tools, and times are CPU time on an
Apple M5 Pro with 24 GB of memory. The raw data is in `results/`.

### 1 GB of Wikipedia

[enwik9](https://www.mattmahoney.net/dc/textdata.html) is the first 10^9 bytes of
an English Wikipedia dump from 2006, a standard large text benchmark. Ansatz's
settings were chosen partly on samples of this file, which favors it here.

| Tool | Bytes | Compared with Ansatz | Compress | Decompress | Peak memory |
|---|---:|---:|---:|---:|---:|
| **ansatz** | 150855342 |  | 17 min | 19 min | 5.1 GB |
| zpaq -m5 | 168590792 | +12% | 26 min | 28 min | 1.0 GB |
| 7-Zip PPMd | 200350088 | +33% | 2 min | 2 min | 274 MB |
| zstd -22 | 211517396 | +40% | 13 min | 1 s | 2.4 GB |
| xz -9e | 211776220 | +40% | 10 min | 6 s | 707 MB |
| brotli -q 11 | 223345663 | +48% | 21 min | 2 s | 263 MB |
| bzip2 -9 | 253977891 | +68% | 42 s | 17 s | 8 MB |
| gzip -9 | 322789249 | +114% | 24 s | 1 s | 2 MB |
| lz4 -12 | 372443347 | +147% | 42 s | 1 s | 120 MB |

Stronger compressors exist. Published results from the
[Large Text Compression Benchmark](https://www.mattmahoney.net/dc/text.html), on
other hardware and not checked here: zpaq with heavier settings 142252605, cmix
v21 107963380 (about 7 days each way), NNCP v3.2 106632363 (about 2.8 days). The
best entries reach about 88 MB.

### Silesia

The [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia) is a
standard mix of text, databases, programs, and medical images. Parts of it were
used while developing the current version, so expect somewhat less on other data
of these kinds.

| Tool | Total bytes | Ratio | Smallest on | Compress MB/s | Decompress MB/s |
|---|---:|---:|---:|---:|---:|
| **ansatz** | **35172818** | 6.03 | 12 | 0.64 | 0.66 |
| zpaq -m5 | 39113393 | 5.42 | 0 | 0.59 | 0.57 |
| 7-Zip PPMd | 47684664 | 4.44 | 0 | 9.30 | 8.61 |
| xz -9e | 48456004 | 4.37 | 0 | 2.92 | 121 |
| brotli -q 11 | 49564563 | 4.28 | 0 | 0.84 | 424 |
| zstd -22 | 52364240 | 4.05 | 0 | 2.89 | 757 |
| bzip2 -9 | 54506769 | 3.89 | 0 | 22.69 | 63.65 |
| gzip -9 | 67643489 | 3.13 | 0 | 21.22 | 785 |
| lz4 -12 | 77372720 | 2.74 | 0 | 17.11 | 1247 |

Ansatz is smallest on all 12 files. It takes 5.5 minutes to compress them and 5.4
to decompress, close to zpaq (6.0 and 6.2) and far slower than the others.
Stronger compressors that were not run here exist: Gleipnir 1.2 is published at
34426438 bytes in total, and paq8px and cmix variants at about 25.6 to 27.5
million, taking many hours.

| File | Original | gzip -9 | xz -9e | zpaq -m5 | ansatz |
|---|---:|---:|---:|---:|---:|
| `dickens` | 10192446 | 3854755 | 2831212 | 2094814 | **2074752** |
| `mozilla` | 51220480 | 19044416 | 13376240 | 12041126 | **9915645** |
| `mr` | 9970564 | 3660809 | 2751892 | 2181376 | **1702630** |
| `nci` | 33553445 | 2988017 | 1449272 | 1251176 | **1001125** |
| `ooffice` | 6152192 | 3092946 | 2427224 | 1766621 | **1713536** |
| `osdb` | 10085684 | 3673194 | 2844556 | 2204809 | **2197307** |
| `reymont` | 6627202 | 1823216 | 1315592 | 956570 | **888809** |
| `samba` | 21606400 | 5402728 | 3739524 | 3053889 | **2665779** |
| `sao` | 7251944 | 5325936 | 4425664 | 3899325 | **3762155** |
| `webster` | 41458703 | 12073495 | 8368672 | 5666903 | **5460011** |
| `x-ray` | 8474240 | 6045056 | 4491264 | 3669770 | **3490371** |
| `xml` | 5345280 | 658921 | 434892 | 327014 | **300698** |

### 36 small files of different kinds

These are the files `regress.py` checks, at most 200,000 bytes each. They were
used while developing Ansatz, so they show what it can do more than what to
expect.

| Kind | Files | Original | gzip -9 | xz -9e | zpaq -m5 | ansatz | Next to the best other tool |
|---|---:|---:|---:|---:|---:|---:|---:|
| Audio | 6 | 749966 | 353538 | 247252 | 216728 | **130207** | -40% |
| Text | 7 | 751468 | 218794 | 188492 | 146838 | **128174** | -13% |
| Source code | 2 | 306825 | 82945 | 72168 | 57201 | **53766** | -6% |
| Programs | 2 | 273008 | 47394 | 32920 | 33749 | **29676** | -10% |
| Tables and records | 4 | 383423 | 98656 | 79920 | 63409 | **31633** | -50% |
| Floating point | 2 | 120000 | 71629 | 53544 | 51884 | **30182** | -42% |
| Image | 1 | 90000 | 80423 | 64896 | 40440 | **38124** | -6% |
| Packed (gzip, zip, png) | 3 | 78774 | 78799 | 78956 | 81811 | **38021** | -52% |
| Other synthetic | 9 | 542563 | 315693 | 241580 | 192017 | **122663** | -36% |

17 are real files (text, source code, programs, and system sounds):

| Tool | Total bytes | Ratio | Smallest on | Compress MB/s | Decompress MB/s |
|---|---:|---:|---:|---:|---:|
| **ansatz** | **341823** | 6.09 | 15 | 0.33 | 0.68 |
| zpaq -m5 | 454516 | 4.58 | 0 | 0.52 | 0.52 |
| xz -9e | 540832 | 3.85 | 0 | 4.96 | 26.02 |
| brotli -q 11 | 555785 | 3.74 | 2 | 0.91 | 41.63 |
| 7-Zip PPMd | 604380 | 3.44 | 0 | 8.00 | 7.71 |
| bzip2 -9 | 641272 | 3.25 | 0 | 14.87 | 20.81 |
| zstd -22 | 648024 | 3.21 | 0 | 5.34 | 41.63 |
| gzip -9 | 702671 | 2.96 | 0 | 10.41 | 69.38 |
| lz4 -12 | 852469 | 2.44 | 0 | 9.46 | 104 |

| File | Original | gzip -9 | xz -9e | zpaq -m5 | ansatz |
|---|---:|---:|---:|---:|---:|
| audio 16 bit mono Frog | 66648 | 16620 | 12744 | 10878 | **7053** |
| audio 16 bit mono Morse | 66648 | 17206 | 12644 | 11726 | **4353** |
| audio 16 bit mono Tink | 54154 | 5487 | 4600 | 4714 | **2083** |
| audio 24 bit stereo Frog | 200000 | 138051 | 96760 | 85274 | **58752** |
| audio 24 bit stereo Morse | 200000 | 148124 | 100544 | 85763 | **45077** |
| audio 24 bit stereo Tink | 162516 | 28050 | 19960 | 18373 | **12889** |
| program cat | 118800 | 13727 | 8676 | 9484 | **8119** |
| program ls | 154208 | 33667 | 24244 | 24265 | **21557** |
| source argparse | 106825 | 22709 | 20664 | 16742 | **15015** |
| source topics | 200000 | 60236 | 51504 | 40459 | **38751** |
| text bash manual | 200000 | 56733 | 49136 | 38885 | **36706** |
| text license | 1070 | 662 | 736 | 1678 | 546 |
| text names | 8546 | 3899 | 3388 | 3942 | **2473** |
| text plist | 603 | 328 | 376 | 1360 | 277 |
| text services | 200000 | 53470 | 44604 | 35701 | **30181** |
| text word list | 200000 | 62651 | 54244 | 36686 | **31072** |
| text zsh manual | 141249 | 41051 | 36008 | 28586 | **26919** |

19 are generated by `benchmark.py` and `regress.py`. Several were chosen to suit
the functions above, and the tables, floats, and image are also made up:

| File | Original | gzip -9 | xz -9e | zpaq -m5 | ansatz |
|---|---:|---:|---:|---:|---:|
| floats 32 bit wave | 60000 | 54808 | 41180 | 40063 | **19715** |
| floats 64 bit prices | 60000 | 16821 | 12364 | 11821 | **10467** |
| image rgb with noise | 90000 | 80423 | 64896 | 40440 | **38124** |
| packed gzip | 7410 | 7445 | 7472 | 8500 | **5761** |
| packed png | 18940 | 18965 | 19000 | 19913 | **5621** |
| packed zip | 52424 | 52389 | 52484 | 53398 | **26639** |
| records orders with totals | 36000 | 21023 | 17532 | 16065 | **8632** |
| 0 1 0 1 ... | 60000 | 116 | 140 | 1132 | **11** |
| noisy sensor 16 bit | 60000 | 27449 | 23324 | 21189 | **20125** |
| noisy wave 16 bit | 60000 | 54819 | 30848 | 33192 | **21901** |
| random bytes | 60000 | 60061 | 60060 | 61142 | 60010 |
| random walk 32 bit | 60000 | 24564 | 16888 | 15455 | **13356** |
| sensor log 3 columns | 60000 | 35674 | 18732 | 10107 | **7210** |
| shrinking gaps | 62563 | 1629 | 1464 | 2358 | **15** |
| squares 32 bit ints | 60000 | 51362 | 30904 | 16017 | **16** |
| xor recurrence order 31 | 60000 | 60019 | 59220 | 31425 | **19** |
| table csv | 79287 | 21961 | 16652 | 12141 | **7544** |
| table json lines | 199287 | 24453 | 18364 | 11952 | **7621** |
| table sales with totals | 68849 | 31219 | 27372 | 23251 | **7836** |

`brotli` is smallest on the license, the plist, and the random bytes. The first
two are tiny, and brotli has a built-in dictionary.

### Reproducing this

```bash
python3 regress.py --export small
python3 bench.py run results.json small/* --jobs 2
python3 bench.py table results.json
```

`bench.py` takes any files and skips compressors that are not installed. Some of
the 36 files come from macOS, so other systems have fewer. Large files need
about 5 GB of memory per Ansatz job. Too many jobs at once cause swapping, which
ruins the timings.

## License

MIT, see `LICENSE`. `deflate.c` follows [zlib](https://zlib.net) and carries its
notice.

## Changing the compressor

Run `python3 regress.py` before keeping any change. It compresses 36 kinds of
data (text, source, programs, audio, tables, floats, images, sensor data, exact
sequences, random bytes), checks each round trip, and fails if any result is
worse than `baseline.json` by more than 0.2% and 8 bytes. After an improvement,
`--save` makes the new sizes the baseline.

## Versions and compatibility

This is version 0.1.0. The format may change at any time and files carry no
version, so decompress with the code that compressed. The plan for the first
stable release:

1. Every file starts with a few magic bytes and a format version. A reader that
   does not know the version refuses the file instead of producing garbage.
2. Released formats are frozen. Even a small change to the predictor changes the
   format, because the decoder has to make the same predictions.
3. New versions keep a decoder for every released format, but only the newest
   compressor. Old decoders are kept as separate, unmodified files.
4. A small set of files compressed by each release is kept in the tests, and
   every later version must still decompress them exactly.
5. A checksum of the original data is stored, so corruption is detected.

## Limits

- No lossless compressor can shrink all data. There are 2^n strings of n bits
  but fewer than 2^n shorter descriptions, so most strings have no function
  smaller than themselves.
- Finding the smallest program for arbitrary data is uncomputable (Kolmogorov
  complexity), so this searches a fixed set of function families.
- Floats are not modeled, and channels must share one integer width. Records
  that mix widths work only if they divide evenly into a common one.
- It is slow in both directions: about 1 to 2 microseconds per byte each way.
- Memory grows with file size, up to 2 GB for the predictor's tables plus several
  times the file size.
- Only data that had something undone in it is stored with a checksum. Other
  corrupted input may decode to wrong data.
