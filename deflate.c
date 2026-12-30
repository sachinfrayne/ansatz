/* A deflate compressor that makes the same choices as zlib, byte for byte.
 *
 * Streams found inside data are rebuilt by compressing again, which must give
 * the same bytes on every machine. The zlib installed cannot be relied on for
 * that, as some systems replace it by a faster one that compresses otherwise.
 * The method (hash chains, lazy matching, block splitting, code building)
 * follows zlib, rewritten and reduced to what is needed here. This is not the
 * original software. The notice of zlib applies to what comes from it:
 *
 * Copyright (C) 1995-2024 Jean-loup Gailly and Mark Adler
 *
 * This software is provided 'as-is', without any express or implied warranty.
 * In no event will the authors be held liable for any damages arising from the
 * use of this software.
 *
 * Permission is granted to anyone to use this software for any purpose,
 * including commercial applications, and to alter it and redistribute it
 * freely, subject to the following restrictions:
 *
 * 1. The origin of this software must not be misrepresented; you must not claim
 *    that you wrote the original software. If you use this software in a
 *    product, an acknowledgment in the product documentation would be
 *    appreciated but is not required.
 * 2. Altered source versions must be plainly marked as such, and must not be
 *    misrepresented as being the original software.
 * 3. This notice may not be removed or altered from any source distribution.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

enum {
    SHORTEST = 3, LONGEST = 258, AHEAD = LONGEST + SHORTEST + 1,
    LITERALS = 256, L_CODES = 286, D_CODES = 30, B_CODES = 19, HEAP = 2 * L_CODES + 1,
    TOO_FAR = 4096, FILTERED = 1
};

typedef struct { u32 count; u16 code; int up, length; } Code; /* a symbol, or a node above it */

typedef struct {
    Code code[HEAP + 2];
    const u8 *fixed, *extra;     /* lengths of the fixed code; extra bits */
    int extra_from, symbols, longest, last;
} Tree;

typedef struct {
    const u8 *in;
    u64 size;
    u8 *out;
    u64 made, room, checked;
    const u8 *expected;          /* if given, stop at the first difference */
    int failed;
    u64 bits;
    int bit_count;
    Tree literal, distance, lengths;
    u64 own_bits, fixed_bits;
    int heap[HEAP], heap_size, heap_top;
    u8 depth[HEAP];
    u16 *far;                    /* symbols: a distance (0 for a literal) ... */
    u8 *what;                    /* and a literal, or a length less 3 */
    u32 count, full;
    u64 *head, *before;          /* hash chains; positions plus 1, 0 for none */
    u32 hash_mask, hash_shift;
    u64 window, base, filled, at, block;
} Packer;

static const u8 length_extra[29] = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
static const u8 distance_extra[30] = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
static const u8 repeat_extra[19] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,3,7};
static const u8 length_order[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
static const struct { u16 good, lazy, nice, chain; } levels[10] = {
    {0, 0, 0, 0}, {4, 4, 8, 4}, {4, 5, 16, 8}, {4, 6, 32, 32}, {4, 4, 16, 16}, {8, 16, 32, 32},
    {8, 16, 128, 128}, {8, 32, 128, 256}, {32, 128, 258, 1024}, {32, 258, 258, 4096}};

static void put_byte(Packer *P, unsigned v) {
    if (P->made < P->room) P->out[P->made++] = (u8)v; else P->failed = 1;
}

static void put_bits(Packer *P, u32 v, int n) {
    P->bits |= (u64)v << P->bit_count;
    P->bit_count += n;
    while (P->bit_count >= 8) {
        put_byte(P, P->bits & 255);
        P->bits >>= 8;
        P->bit_count -= 8;
    }
}

static void align(Packer *P) {
    if (P->bit_count) put_bits(P, 0, 8 - P->bit_count);
}

/* The code of a length less 3, or of a distance less 1. */
static int length_code(int v) {
    if (v == 255) return 28;
    if (v < 8) return v;
    int top = 31 - __builtin_clz((unsigned)v);
    return (top - 1) * 4 + (v >> (top - 2) & 3);
}

static int distance_code(int v) {
    if (v < 4) return v;
    int top = 31 - __builtin_clz((unsigned)v);
    return top * 2 + (v >> (top - 1) & 1);
}

static int length_base(int code) {
    return code < 8 ? code : code == 28 ? 255 : (4 + (code & 3)) << (code / 4 - 1);
}

static int distance_base(int code) {
    return code < 4 ? code : (2 + (code & 1)) << (code / 2 - 1);
}

static int before(const Packer *P, const Code *t, int a, int b) {
    return t[a].count < t[b].count || (t[a].count == t[b].count && P->depth[a] <= P->depth[b]);
}

static void sift(Packer *P, const Code *t, int k) {
    int v = P->heap[k];
    for (int j = 2 * k; j <= P->heap_size; j *= 2) {
        if (j < P->heap_size && before(P, t, P->heap[j + 1], P->heap[j])) j++;
        if (before(P, t, v, P->heap[j])) break;
        P->heap[k] = P->heap[j];
        k = j;
    }
    P->heap[k] = v;
}

static void assign_codes(Code *t, int last, const u16 *per_length) {
    u16 next[16] = {0};
    unsigned code = 0;
    for (int bits = 1; bits <= 15; bits++) {
        code = (code + per_length[bits - 1]) << 1;
        next[bits] = (u16)code;
    }
    for (int n = 0; n <= last; n++) {
        int length = t[n].length;
        if (!length) continue;
        unsigned v = next[length]++, turned = 0;
        for (int i = 0; i < length; i++) turned |= (v >> i & 1) << (length - 1 - i);
        t[n].code = (u16)turned;
    }
}

static void build(Packer *P, Tree *T) {
    Code *t = T->code;
    P->heap_size = 0;
    P->heap_top = HEAP;
    T->last = -1;
    for (int n = 0; n < T->symbols; n++) {
        t[n].length = 0;
        if (!t[n].count) continue;
        P->heap[++P->heap_size] = T->last = n;
        P->depth[n] = 0;
    }
    while (P->heap_size < 2) { /* a code needs at least two symbols */
        int n = P->heap[++P->heap_size] = T->last < 2 ? ++T->last : 0;
        t[n].count = 1;
        P->depth[n] = 0;
        P->own_bits--;
        if (T->fixed) P->fixed_bits -= T->fixed[n];
    }
    for (int n = P->heap_size / 2; n >= 1; n--) sift(P, t, n);
    int node = T->symbols;
    do {
        int n = P->heap[1];
        P->heap[1] = P->heap[P->heap_size--];
        sift(P, t, 1);
        int m = P->heap[1];
        P->heap[--P->heap_top] = n;
        P->heap[--P->heap_top] = m;
        t[node].count = t[n].count + t[m].count;
        P->depth[node] = (u8)((P->depth[n] > P->depth[m] ? P->depth[n] : P->depth[m]) + 1);
        t[n].up = t[m].up = node;
        P->heap[1] = node++;
        sift(P, t, 1);
    } while (P->heap_size >= 2);
    P->heap[--P->heap_top] = P->heap[1];

    /* Code lengths, shortened where they exceed the longest allowed. */
    u16 per_length[16] = {0};
    int over = 0, h;
    t[P->heap[P->heap_top]].length = 0;
    for (h = P->heap_top + 1; h < HEAP; h++) {
        int n = P->heap[h], bits = t[t[n].up].length + 1;
        if (bits > T->longest) { bits = T->longest; over++; }
        t[n].length = bits;
        if (n > T->last) continue;
        per_length[bits]++;
        int extra = n >= T->extra_from ? T->extra[n - T->extra_from] : 0;
        P->own_bits += (u64)t[n].count * (u64)(bits + extra);
        if (T->fixed) P->fixed_bits += (u64)t[n].count * (u64)(T->fixed[n] + extra);
    }
    if (over) {
        do {
            int bits = T->longest - 1;
            while (!per_length[bits]) bits--;
            per_length[bits]--;
            per_length[bits + 1] += 2;
            per_length[T->longest]--;
            over -= 2;
        } while (over > 0);
        for (int bits = T->longest; bits; bits--)
            for (int n = per_length[bits]; n;) {
                int m = P->heap[--h];
                if (m > T->last) continue;
                if (t[m].length != bits) {
                    P->own_bits += (u64)((int64_t)(bits - t[m].length) * (int64_t)t[m].count);
                    t[m].length = bits;
                }
                n--;
            }
    }
    assign_codes(t, T->last, per_length);
}

/* Describe code lengths by runs: count the symbols needed, or write them. */
static void describe(Packer *P, const Tree *T, int write) {
    Code *b = P->lengths.code;
    int previous = -1, count = 0, next = T->code[0].length;
    int most = next ? 7 : 138, least = next ? 4 : 3;
    for (int n = 0; n <= T->last; n++) {
        int now = next;
        next = n < T->last ? T->code[n + 1].length : -1;
        if (++count < most && now == next) continue;
        int symbol = -1, times = count;
        if (count >= least) {
            symbol = now ? 16 : count <= 10 ? 17 : 18;
            times = now && now != previous;
        }
        while (times--) {
            if (write) put_bits(P, b[now].code, b[now].length); else b[now].count++;
            if (symbol >= 0) count--;
        }
        if (symbol >= 0) {
            if (write) {
                put_bits(P, b[symbol].code, b[symbol].length);
                put_bits(P, (u32)(count - (symbol == 18 ? 11 : 3)), repeat_extra[symbol]);
            } else {
                b[symbol].count++;
            }
        }
        count = 0;
        previous = now;
        most = !next ? 138 : now == next ? 6 : 7;
        least = !next || now == next ? 3 : 4;
    }
}

static void start_block(Packer *P) {
    for (int n = 0; n < L_CODES; n++) P->literal.code[n].count = 0;
    for (int n = 0; n < D_CODES; n++) P->distance.code[n].count = 0;
    for (int n = 0; n < B_CODES; n++) P->lengths.code[n].count = 0;
    P->literal.code[LITERALS].count = 1;
    P->own_bits = P->fixed_bits = 0;
    P->count = 0;
}

static void write_symbols(Packer *P, const Code *l, const Code *d) {
    for (u32 i = 0; i < P->count; i++) {
        int far = P->far[i], what = P->what[i];
        if (!far) {
            put_bits(P, l[what].code, l[what].length);
            continue;
        }
        int code = length_code(what);
        put_bits(P, l[code + LITERALS + 1].code, l[code + LITERALS + 1].length);
        put_bits(P, (u32)(what - length_base(code)), length_extra[code]);
        code = distance_code(--far);
        put_bits(P, d[code].code, d[code].length);
        put_bits(P, (u32)(far - distance_base(code)), distance_extra[code]);
    }
    put_bits(P, l[LITERALS].code, l[LITERALS].length);
}

static void check(Packer *P) {
    if (!P->expected || P->failed) return;
    if (memcmp(P->out + P->checked, P->expected + P->checked, P->made - P->checked)) P->failed = 1;
    P->checked = P->made;
}

static void end_block(Packer *P, const Code *fixed_l, const Code *fixed_d, int last) {
    u64 stored = P->at - P->block;
    build(P, &P->literal);
    build(P, &P->distance);
    describe(P, &P->literal, 0);
    describe(P, &P->distance, 0);
    build(P, &P->lengths);
    int most = 18;
    while (most >= 3 && !P->lengths.code[length_order[most]].length) most--;
    P->own_bits += 3 * ((u64)most + 1) + 14;
    u64 own = (P->own_bits + 10) >> 3, fixed = (P->fixed_bits + 10) >> 3;
    if (fixed <= own) own = fixed;
    /* A block can be stored only while all of it is in the window. */
    if (stored + 4 <= own && P->block >= P->base) {
        if (stored > 65535) P->failed = 1;
        put_bits(P, (u32)last, 3);
        align(P);
        put_byte(P, stored & 255);
        put_byte(P, stored >> 8);
        put_byte(P, ~stored & 255);
        put_byte(P, ~stored >> 8 & 255);
        for (u64 i = 0; i < stored; i++) put_byte(P, P->in[P->block + i]);
    } else if (fixed == own) {
        put_bits(P, 2 + (u32)last, 3);
        write_symbols(P, fixed_l, fixed_d);
    } else {
        put_bits(P, 4 + (u32)last, 3);
        put_bits(P, (u32)P->literal.last - 256, 5);
        put_bits(P, (u32)P->distance.last, 5);
        put_bits(P, (u32)most - 3, 4);
        for (int i = 0; i <= most; i++) put_bits(P, (u32)P->lengths.code[length_order[i]].length, 3);
        describe(P, &P->literal, 1);
        describe(P, &P->distance, 1);
        write_symbols(P, P->literal.code, P->distance.code);
    }
    if (last) align(P);
    check(P);
    start_block(P);
    P->block = P->at;
}

/* Note a symbol; returns whether the block is full. */
static int note(Packer *P, u64 far, int what) {
    P->far[P->count] = (u16)far;
    P->what[P->count++] = (u8)what;
    if (far) {
        P->literal.code[length_code(what) + LITERALS + 1].count++;
        P->distance.code[distance_code((int)far - 1)].count++;
    } else {
        P->literal.code[what].count++;
    }
    return P->count == P->full;
}

/* Keep the window as zlib would: this decides which blocks can be stored. */
static void fill(Packer *P) {
    while (P->filled - P->at < AHEAD) {
        if (P->at - P->base >= 2 * P->window - AHEAD) P->base += P->window;
        if (P->filled == P->size) return;
        u64 end = P->base + 2 * P->window;
        P->filled = end < P->size ? end : P->size;
    }
}

/* Add the string at p to its chain; returns the one before it, plus 1. */
static u64 insert(Packer *P, u64 p) {
    if (p + SHORTEST > P->size) return 0;
    u32 h = ((u32)P->in[p] << (2 * P->hash_shift) ^ (u32)P->in[p + 1] << P->hash_shift ^ P->in[p + 2])
            & P->hash_mask;
    u64 found = P->head[h];
    P->before[p & (P->window - 1)] = found;
    P->head[h] = p + 1;
    return found;
}

/* The longest match at the current place that beats `best`. */
static int longest(const Packer *P, u64 candidate, int best, u64 *from, int level) {
    const u8 *s = P->in + P->at;
    u64 left = P->filled - P->at, furthest = P->window - AHEAD;
    u64 limit = P->at - P->base > furthest ? P->at - furthest : P->base;
    int chain = levels[level].chain, nice = levels[level].nice;
    int most = left < LONGEST ? (int)left : LONGEST;
    if (best >= levels[level].good) chain >>= 2;
    if (nice > most) nice = most;
    if (best >= most) return best < (int)left ? best : (int)left;
    do {
        const u8 *m = P->in + candidate - 1;
        if (m[best] == s[best] && m[best - 1] == s[best - 1] && m[0] == s[0] && m[1] == s[1]) {
            int n = 2;
            while (n < most && m[n] == s[n]) n++;
            if (n > best) {
                *from = candidate - 1;
                best = n;
                if (n >= nice) break;
            }
        }
        candidate = P->before[(candidate - 1) & (P->window - 1)];
    } while (candidate && candidate - 1 > limit && --chain);
    return best;
}

static int reachable(const Packer *P, u64 found) {
    /* The first byte of the window cannot be told from "none". */
    return found && found - 1 > P->base && P->at - (found - 1) <= P->window - AHEAD;
}

/* Compress in, as zlib does at this level (1 to 9), memory level, strategy (0
 * or 1) and window (9 to 15 bits, negative for no header). Returns the size, or
 * 0 if there is no room, or if the result would differ from what is expected. */
u64 deflate_like_zlib(const u8 *in, u64 size, int level, int memory, int strategy, int window,
                      u8 *out, u64 room, const u8 *expected) {
    int bits = window < 0 ? -window : window, hash_bits = memory + 7;
    if (level < 1 || level > 9 || memory < 1 || memory > 9 || bits < 9 || bits > 15) return 0;
    Packer *P = calloc(1, sizeof *P);
    if (!P) return 0;
    P->in = in; P->size = size; P->out = out; P->room = room; P->expected = expected;
    P->window = 1ull << bits;
    P->hash_mask = (1u << hash_bits) - 1;
    P->hash_shift = (u32)(hash_bits + SHORTEST - 1) / SHORTEST;
    P->full = (1u << (memory + 6)) - 1;
    P->head = calloc((u64)P->hash_mask + 1, sizeof(u64));
    P->before = calloc(P->window, sizeof(u64));
    P->far = malloc((P->full + 1) * sizeof(u16));
    P->what = malloc(P->full + 1);
    u64 made = 0;
    if (!P->head || !P->before || !P->far || !P->what) goto done;

    u8 fixed_l[288], fixed_d[D_CODES];
    Code codes_l[288], codes_d[D_CODES];
    u16 per_length[16] = {0};
    per_length[7] = 24; per_length[8] = 152; per_length[9] = 112;
    for (int n = 0; n < 288; n++)
        codes_l[n].length = fixed_l[n] = n < 144 ? 8 : n < 256 ? 9 : n < 280 ? 7 : 8;
    assign_codes(codes_l, 287, per_length);
    memset(per_length, 0, sizeof per_length);
    per_length[5] = D_CODES;
    for (int n = 0; n < D_CODES; n++) codes_d[n].length = fixed_d[n] = 5;
    assign_codes(codes_d, D_CODES - 1, per_length);
    P->literal.fixed = fixed_l; P->literal.extra = length_extra;
    P->literal.extra_from = LITERALS + 1; P->literal.symbols = L_CODES; P->literal.longest = 15;
    P->distance.fixed = fixed_d; P->distance.extra = distance_extra;
    P->distance.symbols = D_CODES; P->distance.longest = 15;
    P->lengths.extra = repeat_extra; P->lengths.symbols = B_CODES; P->lengths.longest = 7;
    start_block(P);

    if (window > 0) {
        unsigned head = (unsigned)(8 + ((bits - 8) << 4)) << 8;
        head |= (level < 2 ? 0u : level < 6 ? 1u : level == 6 ? 2u : 3u) << 6;
        head += 31 - head % 31;
        put_byte(P, head >> 8);
        put_byte(P, head & 255);
    }

    int length = SHORTEST - 1, waiting = 0; /* waiting: a literal not yet noted */
    u64 from = 0;
    while (!P->failed) {
        if (P->filled - P->at < AHEAD) fill(P);
        if (P->filled == P->at) break;
        u64 found = insert(P, P->at);
        if (level < 4) {
            length = reachable(P, found) ? longest(P, found, SHORTEST - 1, &from, level) : SHORTEST - 1;
            int full;
            if (length >= SHORTEST) {
                full = note(P, P->at - from, length - SHORTEST);
                if (length <= levels[level].lazy && P->filled - P->at - (u64)length >= SHORTEST)
                    for (int i = 1; i < length; i++) insert(P, P->at + (u64)i);
                P->at += (u64)length;
            } else {
                full = note(P, 0, in[P->at++]);
            }
            if (full) end_block(P, codes_l, codes_d, 0);
            continue;
        }
        int last_length = length;
        u64 last_from = from;
        length = SHORTEST - 1;
        if (last_length < levels[level].lazy && reachable(P, found)) {
            length = longest(P, found, last_length, &from, level);
            if (length <= 5 && (strategy == FILTERED
                                || (length == SHORTEST && P->at - from > TOO_FAR)))
                length = SHORTEST - 1;
        }
        if (last_length >= SHORTEST && length <= last_length) {
            int full = note(P, P->at - 1 - last_from, last_length - SHORTEST);
            for (int i = 1; i < last_length - 1; i++) insert(P, P->at + (u64)i);
            P->at += (u64)last_length - 1;
            waiting = 0;
            length = SHORTEST - 1;
            if (full) end_block(P, codes_l, codes_d, 0);
        } else if (waiting) {
            if (note(P, 0, in[P->at - 1])) end_block(P, codes_l, codes_d, 0);
            P->at++;
        } else {
            waiting = 1;
            P->at++;
        }
    }
    if (!P->failed) {
        if (waiting) note(P, 0, in[P->at - 1]);
        end_block(P, codes_l, codes_d, 1);
        if (window > 0) {
            u32 a = 1, b = 0;
            for (u64 i = 0; i < size; i++) {
                a += in[i];
                if (a >= 65521) a -= 65521;
                b += a;
                if (b >= 65521) b -= 65521;
            }
            put_byte(P, b >> 8); put_byte(P, b & 255);
            put_byte(P, a >> 8); put_byte(P, a & 255);
        }
        check(P);
        made = P->failed ? 0 : P->made;
    }
done:
    free(P->head); free(P->before); free(P->far); free(P->what); free(P);
    return made;
}
