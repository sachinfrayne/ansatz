/* The slow parts of ansatz: the bit predictor, the arithmetic coder, and the
 * inner loops of the function search. native.py compiles and wraps this file.
 *
 * The encoder and decoder must compute identical predictions, so build with
 * -ffp-contract=off and without -ffast-math: plain float + and * then give the
 * same results on every machine. Nothing here may use log, exp and the like
 * from the C library, which may differ in the last digit; sqrt is exact.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef unsigned __int128 u128;

/* ------------------------------------------------------------- predictor
 *
 * Each context (the last 1 to 6 bytes, the current word, ...) looks up what
 * followed it before. A lookup finds a line of 16 slots: slot 0 identifies the
 * context, slots 1 to 15 are the binary tree of the next 4 bits. A slot is a
 * 16-bit state: how likely the bit is to be 1 (10 bits, on a logistic scale),
 * how often it was seen (4 bits) and the last 2 values. A second table learns
 * how far to trust each state. Eight mixers, each picking its weights by
 * something different, turn all this into probabilities that are then averaged
 * and corrected by how similar predictions turned out before.
 */

/* The rules that guess each bit, for text and for binary data. Those here
 * earned their time: many more were tried and hardly made a difference. */
#define TEXT_RULES 16
#define BINARY_RULES 19
#define CONTEXTS BINARY_RULES
#define NUMERIC 7 /* of the binary ones, guess the number being coded */
#define FIXED_INPUTS 8 /* 2 per match, a bias, padding; then PER per rule */
#define PER 2 /* inputs from each rule: what it says, and what that proved worth */
#define INPUTS ((FIXED_INPUTS + PER * CONTEXTS + 15) / 16 * 16) /* groups of 4 vectors */
#define LINE 16
#ifndef MAX_LINES_LOG
#define MAX_LINES_LOG 26 /* 2 GB */
#endif
#define TRUST_LEVELS 128 /* stretch() spans -9.01 to 9.01, in steps of 9/64 */
#define NEW_SLOT (1u << 31)    /* a 22-bit probability of 1/2, seen 0 times */
#define NEW_STATE (512 << 6)   /* likewise, as a 16-bit state */
#define MATCH_MIN 5
#define MATCH_MAX 400
#define TEXT_SETS 6   /* weight sets, each chosen by something different */
#define BINARY_SETS 7
#define SETS BINARY_SETS
#define WAYS 4 /* lines a context may be stored in */
#define RATE 0.002f       /* how fast weights change in the end, */
#define EARLY_RATE 0.02f  /* how much faster at first, */
#define SETTLE 30000.0f   /* and after how many bytes that has halved */
#define SMALL 0.01f    /* errors below this are not worth learning from */
#define SURE 256       /* bytes repeated so far that make more rules pointless */
#define FIRST_WEIGHT 0.08f
#define LOOK 4096      /* bytes between looks at the layout of binary data */
#define LOOK_MAX 16384 /* the same, once it has stopped changing */
#define MAX_ROW 8192   /* longest record or image row found */
#define TAPS 18        /* neighbours used by a fitted guess */
#define FINAL_RATE 0.0005f
#define APM_STEPS 33

typedef float vec __attribute__((vector_size(16), may_alias)); /* overlays float arrays */

/* How binary data is laid out, worked out from the bytes already seen. */
typedef struct {
    int binary;
    int record;                      /* bytes per record */
    int size, little, is_signed, phase; /* the integers, and where they start */
    int step, row;                   /* bytes to the one before, and above (or 0) */
} Layout;

/* A running least squares fit of a number to its neighbours. */
typedef struct {
    double cov[TAPS][TAPS], cross[TAPS], weight[TAPS], x[TAPS];
    int taps, seen;
} Fitted;

/* ------------------------------------------------------- number detective
 *
 * Numbers written in text are often functions of numbers before them: a total,
 * a share, the same area in other units. Every number seen is compared with
 * many formulas over those before it. A place (the text around a number, or
 * its column) remembers which formulas came true there, and the best one is
 * used to guess the next number in such a place, digit by digit.
 */
#define NEAR 10                  /* earlier numbers combined in pairs */
#define EARLIER (NEAR + 3)       /* numbers a formula can use, and the last here */
#define FORMULAS (4 * EARLIER + 6 * NEAR * NEAR + 2 * NEAR)
#define KEPT 8                   /* formulas remembered per place */
#define TOKEN 32
#define PLACES 3                 /* ways to describe where a number is */

/* How often a formula was tried, was exactly right, and had the first digits
 * right; the last two are recent averages out of 65535. */
typedef struct { u16 formula, tries, exact, close; } Rule;

typedef struct {
    u32 check;
    u8 decimals, width, grouped, used; /* how the last number here was written */
    Rule rules[KEPT];
    double sum_x[EARLIER], sum_y[EARLIER], apart[EARLIER], together[EARLIER], last;
} Place;

typedef struct {
    Place *places;
    u32 mask;
    double recent[EARLIER];      /* the latest first */
    char token[TOKEN];           /* the number being read */
    int size, bad;               /* its length; whether it is no plain number */
    u64 older, skeleton;              /* the text before it, digits left out */
    u32 column;
    int commas;                  /* above 0 if commas group digits */
    int after_comma;             /* 1 to 3 digits and a comma came just before */
    u64 key[PLACES];
    Place *at[PLACES];
    char guess[PLACES][TOKEN];        /* what each place expects */
    int guess_size[PLACES], trust[PLACES], fits[PLACES];
} Detective;

typedef struct {
    u16 *lines;                /* within lines_block, at a multiple of 128 */
    void *lines_block;
    u64 line_mask;
    u8 *history;
    u64 length, capacity;
    u32 *match_table;
    u32 match_mask;
    u64 match_pos;
    u32 match_len;
    u32 match_slots[64 * 2];
    u64 word, last_word, older_word;
    u32 word_len;
    u32 after1[256], after2[65536]; /* the last bytes that followed 1 or 2 bytes */
    u64 line_start, prev_line;
    u32 *long_table; /* like match_table, for matches of 20 bytes or more */
    u64 long_pos;
    u32 long_len, long_slots[64], sure_slots[64][8], unsure_slots[256];
    u16 order0[256];
    Layout layout, fields;
    u64 field_at;
    int64_t field_guess;
    u64 next_look, look_gap, number_at;  /* where the current number starts */
    int64_t guess[NUMERIC], base; /* guesses of the current number */
    int64_t near_guess;
    int last_error, rule_trust;
    Fitted near, before;
    Detective numbers;
    u32 trust[2][CONTEXTS][TRUST_LEVELS * 64]; /* these for text, then binary */
    float weights[2][SETS][4096][INPUTS] __attribute__((aligned(16)));
    float final_weights[2][256][SETS], final_weights2[2][2048][SETS];
    float apm1[65536][APM_STEPS], apm2[65536][APM_STEPS];
} Predictor;

static float stretch_table[4096], squash_table[8193];
static u32 rate_table[1024];
static u16 next_state[2][65536];
static float level_stretch[1024];
static double bit_cost[65537]; /* bits to code something this probable */

/* log and exp from the C library may differ in their last digit between
 * machines. These use only + - * /, which the IEEE standard makes exact. */
#if defined(__FLT_EVAL_METHOD__) && __FLT_EVAL_METHOD__ != 0
#error "ansatz needs plain 32 and 64 bit arithmetic; on old x86 use -msse2 -mfpmath=sse"
#endif
#ifdef __FAST_MATH__
#error "ansatz must not be built with -ffast-math"
#endif

static double plain_exp(double x) {
    double term = 1, sum = 1;
    x /= 1024;
    for (int i = 1; i <= 12; i++) { term *= x / i; sum += term; }
    for (int i = 0; i < 10; i++) sum *= sum;
    return sum;
}

static double plain_log(double x) {
    int halvings = 0;
    while (x > 1.5) { x /= 2; halvings++; }
    while (x < 0.75) { x *= 2; halvings--; }
    double z = (x - 1) / (x + 1), power = z, sum = 0;
    for (int i = 1; i < 60; i += 2) { sum += power / i; power *= z * z; }
    return 2 * sum + halvings * 0.69314718055994530942;
}

/* To the nearest whole number, for values well within 64 bits. */
static double plain_round(double x) { return (double)(int64_t)(x < 0 ? x - 0.5 : x + 0.5); }

static void make_tables(void) {
    if (rate_table[0]) return;
    for (int i = 0; i < 4096; i++)
        stretch_table[i] = (float)(plain_round(plain_log((i + 0.5) / (4095.5 - i)) * 1e5) / 1e5);
    for (int i = 0; i <= 8192; i++)
        squash_table[i] = (float)(plain_round(1e7 / (1 + plain_exp((4096 - i) * 12.0 / 4096))) / 1e7);
    double level_p[1024];
    for (int q = 0; q < 1024; q++) {
        double st = (q - 512) * (9.0 / 512);
        level_p[q] = plain_round(1e9 / (1 + plain_exp(-st))) / 1e9;
        level_stretch[q] = (float)(plain_round(st * 1e6) / 1e6);
    }
    /* A state is a 10-bit level, a 4-bit count and the last 2 bits. */
    static const double slow[4] = {14, 17, 22, 60};
    for (int v = 0; v < 65536; v++)
        for (int bit = 0; bit < 2; bit++) {
            int q = v >> 6, count = v >> 2 & 15, last = v & 3;
            double p = level_p[q], rate = count < 12 ? 1 / (count + 1.5) : 1 / slow[count - 12];
            p += (bit - p) * rate;
            p = p < 0.00012 ? 0.00012 : p > 0.99988 ? 0.99988 : p;
            int to = (int)floor(plain_log(p / (1 - p)) * (512 / 9.0) + 512.5 + 1e-7);
            if (to == q && bit && q < 1023) to++;
            if (to == q && !bit && q > 0) to--;
            to = to < 0 ? 0 : to > 1023 ? 1023 : to;
            next_state[bit][v] = (u16)(to << 6 | (count < 15 ? count + 1 : 15) << 2 | ((last << 1 | bit) & 3));
        }
    for (int i = 1; i <= 65536; i++) bit_cost[i] = 16 - plain_log(i) / 0.69314718055994530942;
    for (int n = 1023; n >= 0; n--) rate_table[n] = (u32)(65536 / (n + 1.5));
}

static inline float squash(float x) {
    if (x > 11.99f) x = 11.99f;
    if (x < -11.99f) x = -11.99f;
    return squash_table[(int)(x * (4096 / 12.0f) + 4096.5f)];
}

/* A 22-bit probability with a 10-bit count, for tables small enough. */
static inline void update_wide(u32 *slot, int bit, u32 limit) {
    u32 n = *slot & 1023, p = *slot >> 10;
    int64_t target = bit ? (1 << 22) - 1 : 0;
    p += (u32)((target - (int64_t)p) * rate_table[n] >> 16);
    *slot = p << 10 | (n < limit ? n + 1 : n);
}

void predictor_free(Predictor *P) {
    if (!P) return;
    free(P->numbers.places);
    free(P->lines_block); free(P->history); free(P->match_table); free(P->long_table);
    free(P);
}

Predictor *predictor_new(u64 total) {
    make_tables();
    Predictor *P = calloc(1, sizeof *P);
    if (!P) return NULL;
    int lines_log = 8, match_log = 10;
    while (lines_log < MAX_LINES_LOG && (1ull << lines_log) < total * 2) lines_log++;
    while (match_log < 24 && (1ull << match_log) < total) match_log++;
    P->line_mask = (1ull << lines_log) - 1;
    int places_log = 6;
    while (places_log < 18 && (16ull << places_log) < total) places_log++;
    P->numbers.mask = (1u << places_log) - 1;
    P->numbers.places = calloc((u64)P->numbers.mask + 1, sizeof(Place));
    P->match_mask = (1u << match_log) - 1;
    P->capacity = total;
    P->long_table = calloc((u64)P->match_mask + 1, sizeof(u32));
    for (int i = 0; i < 64; i++) P->long_slots[i] = NEW_SLOT;
    for (int i = 0; i < 512; i++) P->sure_slots[i / 8][i % 8] = 0xFFF00000u | 6;
    for (int i = 0; i < 256; i++) P->unsure_slots[i] = NEW_SLOT;
    P->next_look = 512;
    P->look_gap = LOOK;
    P->number_at = P->field_at = ~0ull;
    P->lines_block = malloc(((LINE * sizeof(u16)) << lines_log) + 128);
    P->lines = P->lines_block ? (u16 *)(((uintptr_t)P->lines_block + 127) & ~(uintptr_t)127) : NULL;
    P->history = malloc(total + 8);
    P->match_table = calloc((u64)P->match_mask + 1, sizeof(u32));
    if (!P->numbers.places || !P->lines || !P->history || !P->match_table || !P->long_table) {
        predictor_free(P);
        return NULL;
    }
    memset(P->lines, 0, (LINE * sizeof(u16)) << lines_log);
    for (int i = 0; i < 128; i++) P->match_slots[i] = NEW_SLOT;
    for (int i = 0; i < 256; i++) P->order0[i] = NEW_STATE;
    for (int i = 0; i < TRUST_LEVELS * 64; i++) {
        /* Start by trusting the level itself. */
        float p = squash(((float)(i / 64) - 63.5f) * (9.0f / 64));
        for (int c = 0; c < 2 * CONTEXTS; c++)
            P->trust[c / CONTEXTS][c % CONTEXTS][i] = (u32)(p * 4194303.0f) << 10 | 6;
    }
    for (int binary = 0; binary < 2; binary++) {
        int sets = binary ? BINARY_SETS : TEXT_SETS;
        for (int s = 0; s < sets; s++) {
            for (int i = 0; i < 4096; i++)
                for (int j = 0; j < INPUTS; j++)
                    P->weights[binary][s][i][j] = j == 5 || j == 6 || j == 7 ? 0 : FIRST_WEIGHT;
            for (int i = 0; i < 256; i++) P->final_weights[binary][i][s] = 1.0f / (float)sets;
            for (int i = 0; i < 2048; i++) P->final_weights2[binary][i][s] = 1.0f / (float)sets;
        }
    }
    for (int i = 0; i < 65536; i++)
        for (int j = 0; j < APM_STEPS; j++)
            P->apm1[i][j] = P->apm2[i][j] = squash((j - 16) * 0.5f);
    return P;
}

static inline u64 mix(u64 x) {
    x *= 0x9E3779B97F4A7C15ull;
    return x ^ x >> 32;
}

static inline u16 *find_line(Predictor *P, u64 context) {
    u64 h = mix(context);
    u16 check = (u16)(h >> 48) | 1;
    /* Take over the least used line if none is ours. */
    u16 *a = NULL;
    int least = 99;
    for (int w = 0; w < WAYS; w++) {
        u16 *line = P->lines + ((h & P->line_mask) ^ (u64)w) * LINE;
        if (line[0] == check) return line;
        int used = line[1] >> 2 & 15;
        if (used < least) { least = used; a = line; }
    }
    a[0] = check;
    for (int i = 1; i < LINE; i++) a[i] = NEW_STATE;
    return a;
}

/* Arithmetic coder state; the decoder also reads from a buffer. */
typedef struct {
    u32 low, high, value;
    const u8 *in;
    u64 in_pos, in_len;
} Decoder;

static inline u32 split(u32 low, u32 high, u16 p) {
    return low + (u32)((u64)(high - low) * p >> 16);
}

static inline int decode_bit(Decoder *d, u16 p) {
    u32 mid = split(d->low, d->high, p);
    int bit = d->value <= mid;
    if (bit) d->high = mid; else d->low = mid + 1;
    while (!((d->low ^ d->high) >> 24)) {
        d->low <<= 8;
        d->high = d->high << 8 | 255;
        d->value = d->value << 8 | (d->in_pos < d->in_len ? d->in[d->in_pos] : 0);
        d->in_pos++;
    }
    return bit;
}

static inline u64 magnitude(int64_t v) { return v < 0 ? 0 - (u64)v : (u64)v; }

static const double powers[16] = {1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7,
                                  1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};

static inline double apply(const double *x, const Place *A, int f) {
    if (f < EARLIER) return x[f];
    f -= EARLIER;
    if (f < EARLIER) return A->sum_x[f] != 0 ? x[f] * (A->sum_y[f] / A->sum_x[f]) : 0;
    f -= EARLIER;
    if (f < EARLIER) return x[f] + A->apart[f];
    f -= EARLIER;
    if (f < EARLIER) return A->together[f] - x[f];
    f -= EARLIER;
    if (f < 6 * NEAR * NEAR) {
        double a = x[f / 6 / NEAR], b = x[f / 6 % NEAR];
        switch (f % 6) {
            case 0: return a + b;
            case 1: return a - b;
            case 2: return a * b;
            case 3: return b != 0 ? a / b : 0;
            case 4: return a * b / 100;
            default: return b != 0 ? a / b * 100 : 0;
        }
    }
    f -= 6 * NEAR * NEAR;
    double sum = 0;
    for (int i = 0; i <= f % NEAR; i++) sum += x[i];
    return f < NEAR ? sum : 100 - sum;
}

static inline double rule_score(const Rule *r) {
    return (r->exact * 0.4 + r->close * 0.6) / 65535.0 * r->tries / (r->tries + 2.0);
}

/* v in units of the last decimal, or false if out of range. */
static inline int in_units(double v, int decimals, int64_t *units) {
    v *= powers[decimals];
    if (!(v > -1e15 && v < 1e15)) return 0;
    *units = (int64_t)(v < 0 ? v - 0.5 : v + 0.5);
    return 1;
}

static Place *place_at(Detective *D, u64 key, int make) {
    u64 h = mix(key);
    Place *A = D->places + (h & D->mask);
    u32 check = (u32)(h >> 32) | 1;
    if (A->check == check) return A;
    if (!make) return NULL;
    if (A->used > 1) { A->used--; return NULL; } /* keep places that recur */
    memset(A, 0, sizeof *A);
    A->check = check;
    return A;
}

static int write_number(char *out, int64_t units, const Place *A) {
    char digits[TOKEN];
    int n = 0, size = 0, negative = units < 0;
    u64 v = magnitude(units);
    while (v || n <= A->decimals || n < A->width) {
        digits[n++] = (char)('0' + v % 10);
        v /= 10;
        if (n >= 17) break;
    }
    if (negative) out[size++] = '-';
    for (int i = n - 1; i >= 0; i--) {
        out[size++] = digits[i];
        int left = i - A->decimals;
        if (left == 0 && i) out[size++] = '.';
        else if (A->grouped && left > 0 && left % 3 == 0) out[size++] = ',';
    }
    return size;
}

/* The best formula of a place, or -1, and what it gives. */
static int best_rule(const Detective *D, const Place *A, double *value) {
    double best = 0, x[EARLIER];
    int chosen = -1;
    for (int i = 0; i < KEPT; i++) {
        double score = rule_score(A->rules + i);
        if (score > best) { best = score; chosen = i; }
    }
    if (chosen < 0) return -1;
    memcpy(x, D->recent, sizeof x);
    x[EARLIER - 1] = A->last;
    *value = apply(x, A, A->rules[chosen].formula);
    return chosen;
}

/* How far to trust it, from 1 to 32. */
static int rule_trust(const Rule *r) {
    return 1 + (r->exact >> 13) * 4 + (r->tries < 3 ? 0 : 1 + (r->close > 32768) + (r->close > 52000));
}

/* Before a number may start: what do the places like this one expect? */
static void expect_number(Detective *D) {
    D->key[0] = D->skeleton * 4;
    D->key[1] = ((u64)D->column << 8 | (D->skeleton & 255)) * 4 + 1;
    D->key[2] = (mix(D->older) + D->skeleton) * 4 + 2;
    for (int k = 0; k < PLACES; k++) {
        Place *A = D->at[k] = place_at(D, D->key[k], 0);
        D->guess_size[k] = D->trust[k] = 0;
        D->fits[k] = 1;
        if (!A) continue;
        double value;
        int64_t units;
        int chosen = best_rule(D, A, &value);
        if (chosen < 0 || !in_units(value, A->decimals, &units)) continue;
        D->guess_size[k] = write_number(D->guess[k], units, A);
        D->trust[k] = rule_trust(A->rules + chosen);
    }
}

static void learn_number(Detective *D, int64_t units, int decimals, int grouped, int width, int places) {
    double y = (double)units / powers[decimals];
    for (int k = 0; k < places; k++) {
        Place *A = place_at(D, D->key[k], 1);
        if (!A) continue;
        double x[EARLIER];
        memcpy(x, D->recent, sizeof x);
        x[EARLIER - 1] = A->last;
        if (A->used) {
            u16 found[KEPT];
            int count = 0;
            int64_t got;
            for (int i = 0; i < KEPT; i++) {
                Rule *r = A->rules + i;
                if (!r->tries) continue;
                int exact = 0, close = 0;
                if (in_units(apply(x, A, r->formula), decimals, &got)) {
                    u64 off = magnitude(got - units), all = magnitude(units);
                    exact = got == units ? 65535 : 0;
                    close = exact ? exact : off * 50 < all || off < 2 ? 50000 : off * 8 < all ? 25000 : 0;
                }
                if (r->tries < 1000) r->tries++;
                int over = r->tries < 20 ? r->tries : 20;
                r->exact = (u16)(r->exact + (exact - r->exact) / over);
                r->close = (u16)(r->close + (close - r->close) / over);
            }
            /* Look for formulas that would have been right; a small number is
             * too easy to hit by chance, unless something simple gives it. */
            int simple = 4 * EARLIER, all = magnitude(units) >= 100 ? FORMULAS : simple;
            if (A->used >= 128 && A->used % 8) all = 0; /* look ever less often */
            for (int f = 0; f < all && count < KEPT; f++) {
                if (!in_units(apply(x, A, f), decimals, &got) || got != units) continue;
                int known = 0;
                for (int i = 0; i < KEPT; i++) known |= A->rules[i].tries && A->rules[i].formula == f;
                if (!known) found[count++] = (u16)f;
            }
            for (int j = 0; j < count; j++) {
                int worst = 0;
                double least = 9;
                for (int i = 0; i < KEPT; i++) {
                    double score = rule_score(A->rules + i);
                    if (score < least) { least = score; worst = i; }
                }
                if (least > 0.33) break;
                A->rules[worst] = (Rule){found[j], 1, 65535, 65535};
            }
        }
        for (int i = 0; i < EARLIER; i++) {
            /* The ratio of the sums averages out how both were rounded. */
            A->sum_x[i] = A->sum_x[i] * 0.98 + x[i];
            A->sum_y[i] = A->sum_y[i] * 0.98 + y;
            A->apart[i] = y - x[i];
            A->together[i] = y + x[i];
        }
        A->last = y;
        A->decimals = (u8)decimals;
        if (magnitude(units) >= 1000 * (u64)powers[decimals]) A->grouped = (u8)grouped;
        else if (!A->used) A->grouped = D->commas > 0;
        A->width = (u8)width;
        A->used = A->used < 255 ? A->used + 1 : 128;
    }
    memmove(D->recent + 1, D->recent, (EARLIER - 2) * sizeof(double));
    D->recent[0] = y;
}

static void end_number(Detective *D) {
    int size = D->size, decimals = 0, point = 0, digits = 0, grouped = 0;
    while (size && (D->token[size - 1] == '.' || D->token[size - 1] == ',')) size--;
    int64_t units = 0;
    for (int i = 0; i < size; i++) {
        char c = D->token[i];
        if (c == '.') point = 1;
        else if (c == ',') grouped = 1;
        else if (c != '-') {
            digits++;
            decimals += point;
            if (digits < 16) units = units * 10 + (c - '0');
        }
    }
    int negative = D->token[0] == '-', bad = D->bad || !digits || digits > 15;
    int zero = D->token[negative] == '0' && digits > decimals + 1;
    D->size = D->bad = 0;
    if (bad) return;
    if (negative) units = -units;
    learn_number(D, units, decimals, grouped, zero ? digits : 0, PLACES);
    D->older = D->older << 8 | D->skeleton >> 56;
    D->skeleton = D->skeleton << 8 | '0';
}

static inline int is_digit(u8 c) { return c >= '0' && c <= '9'; }

static void detect(Detective *D, u8 c, u8 before) {
    int digit = is_digit(c);
    if (D->size) {
        int go_on = digit;
        if (c == '.') go_on = is_digit(before) && !memchr(D->token, '.', (size_t)D->size);
        if (c == ',') go_on = D->commas > 0 && is_digit(before) && !memchr(D->token, '.', (size_t)D->size);
        if (go_on) {
            for (int k = 0; k < PLACES; k++)
                D->fits[k] = D->fits[k] && D->size < D->guess_size[k] && D->guess[k][D->size] == (char)c;
            if (D->size < TOKEN) D->token[D->size++] = (char)c; else D->bad = 1;
            return;
        }
        /* Do commas group digits here? Those that do have 3 digits after. */
        int size = D->size, last = 0;
        while (last < size && is_digit((u8)D->token[size - 1 - last])) last++;
        int grouping = last < size && D->token[size - 1 - last] == ',';
        if (last && (grouping || D->after_comma)) {
            D->commas += last == 3 ? 1 : -2;
            D->commas = D->commas > 8 ? 8 : D->commas < -8 ? -8 : D->commas;
        }
        D->after_comma = c == ',' && last == size && size < 4;
        end_number(D);
    } else if (!digit) {
        D->after_comma = 0;
    }
    int letter = (before | 32) >= 'a' && (before | 32) <= 'z';
    if (digit || (c == '-' && !letter && !is_digit(before))) {
        for (int k = 0; k < PLACES; k++)
            D->fits[k] = D->guess_size[k] > 0 && D->guess[k][0] == (char)c;
        D->token[0] = (char)c;
        D->size = 1;
        D->bad = letter;
        return;
    }
    D->older = D->older << 8 | D->skeleton >> 56;
    D->skeleton = D->skeleton << 8 | c;
    if (c == '\n') D->column = 0;
    else if (c == ',' || c == '\t' || c == ';' || c == '|' || c == ':' || c == '"') D->column++;
    expect_number(D);
}

/* What place k expects next, as a context. */
static inline u64 expect_char(const Detective *D, int k, u8 c1) {
    if (!D->guess_size[k]) return c1;
    if (!D->fits[k]) return 1ull << 32 | (u64)D->trust[k] << 8 | c1;
    int next = D->size < D->guess_size[k] ? D->guess[k][D->size] : 1;
    int after = D->size + 1 < D->guess_size[k] ? D->guess[k][D->size + 1] : 0;
    return 2ull << 32 | (u64)(after == '.' ? 3 : after >= '5' ? 2 : after > 0) << 24
         | (u64)D->trust[k] << 16 | (u64)next << 8 | (D->size < 7 ? (u64)D->size : 7);
}

/* Low byte first, whatever the machine's own order is. */
static inline u32 load32(const u8 *p) {
    return p[0] | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24;
}

static inline u64 load64(const u8 *p) { return load32(p) | (u64)load32(p + 4) << 32; }

static void add_byte(Predictor *P, u8 byte) {
    u8 *h = P->history;
    u64 n = P->length;
    int matched = P->match_len && h[P->match_pos] == byte;
    h[n] = byte;
    P->length = ++n;
    if (!P->layout.binary) detect(&P->numbers, byte, n > 1 ? h[n - 2] : 0);
    if (matched) {
        P->match_pos++;
        if (P->match_len < MATCH_MAX) P->match_len++;
    } else {
        P->match_len = 0;
    }
    if (n >= MATCH_MIN) {
        u64 key = 0;
        for (int i = 0; i < MATCH_MIN; i++) key |= (u64)h[n - MATCH_MIN + (u64)i] << (8 * i);
        u32 *entry = P->match_table + (mix(key) & P->match_mask);
        if (!P->match_len && *entry) {
            u64 from = *entry;
            u32 len = 0;
            while (len < MATCH_MAX && len < from && h[from - 1 - len] == h[n - 1 - len]) len++;
            if (len >= MATCH_MIN) { P->match_pos = from; P->match_len = len; }
        }
        *entry = (u32)n;
    }
    if (n >= 3) {
        u32 *a = &P->after1[h[n - 2]], *b = &P->after2[h[n - 2] | h[n - 3] << 8];
        *a = *a << 8 | byte;
        *b = *b << 8 | byte;
    }
    if (byte == 10) { P->prev_line = P->line_start; P->line_start = n; }
    if (n >= 20) {
        if (P->long_len && h[P->long_pos] == byte) {
            P->long_pos++;
            if (P->long_len < 65535) P->long_len++;
        } else {
            P->long_len = 0;
        }
        u64 k1 = load64(h + n - 20), k2 = load64(h + n - 12);
        u32 k3 = load32(h + n - 4);
        u32 *e = P->long_table + (mix(mix(mix(k1) + k2) + k3) & P->match_mask);
        if (!P->long_len && *e) {
            u64 from = *e; u32 len = 0;
            while (len < 2000 && len < from && h[from - 1 - len] == h[n - 1 - len]) len++;
            if (len >= 16) { P->long_pos = from; P->long_len = len; }
        }
        *e = (u32)n;
    }
    u8 c = byte >= 'A' && byte <= 'Z' ? byte + 32 : byte;
    if ((c >= 'a' && c <= 'z') || c >= 128) {
        P->word = mix(P->word + c + 1);
        P->word_len++;
    } else if (P->word) {
        P->older_word = P->last_word;
        P->last_word = P->word;
        P->word = 0;
        P->word_len = 0;
    }
}

/* ---------------------------------------------------- layout of binary data
 *
 * Every LOOK bytes, work out from the bytes seen so far how the data is laid
 * out. The decoder has seen the same bytes, so nothing needs to be stored.
 */
static inline int64_t number(const u8 *p, int size, int little, int is_signed) {
    u64 v = 0;
    for (int i = 0; i < size; i++) v = v << 8 | p[little ? size - 1 - i : i];
    int spare = 64 - 8 * size;
    return is_signed ? (int64_t)(v << spare) >> spare : (int64_t)v;
}

static inline int bits_in(u64 v) { return v ? 64 - __builtin_clzll(v) : 0; }


/* Bits needed for the changes between numbers lag bytes apart, in total. */
static inline __attribute__((always_inline)) int change_bits(const u8 *end, int first, int half, int skip,
                                                             int lag, int size, int little, int is_signed) {
    int bits = 0;
    if (size < 4) {
        for (int i = first; i + size <= half; i += skip) {
            int v = (int)number(end + i, size, little, is_signed) - (int)number(end + i - lag, size, little, is_signed);
            bits += 32 - __builtin_clz((u32)(v < 0 ? -v : v) << 1 | 1) - 1;
        }
        return bits;
    }
    for (int i = first; i + size <= half; i += skip)
        bits += bits_in(magnitude((int64_t)((u64)number(end + i, size, little, is_signed) -
                                            (u64)number(end + i - lag, size, little, is_signed))));
    return bits;
}

/* The same, compiled once for each format since this runs so often. */
static int changes(const u8 *end, int first, int half, int skip, int lag, int size, int little, int is_signed) {
#define FORMAT(s) case s: \
    if (little) return is_signed ? change_bits(end, first, half, skip, lag, s, 1, 1) \
                                 : change_bits(end, first, half, skip, lag, s, 1, 0); \
    return is_signed ? change_bits(end, first, half, skip, lag, s, 0, 1) \
                     : change_bits(end, first, half, skip, lag, s, 0, 0);
    switch (size) { FORMAT(1) FORMAT(2) FORMAT(3) FORMAT(4) FORMAT(8) }
    return 0;
#undef FORMAT
}

static void look(Predictor *P) {
    static const int sizes[] = {1, 2, 3, 4, 8};
    const u8 *h = P->history;
    u64 n = P->length;
    Layout *L = &P->layout, new = {0};
    int span = n < 2048 ? (int)n : 2048, control = 0, high = 0;
    for (u64 i = n - (u64)span; i < n; i++) {
        control += h[i] < 32 && h[i] != 9 && h[i] != 10 && h[i] != 13;
        high += h[i] >= 128;
    }
    P->next_look = n + (n < LOOK ? 512 : LOOK);
    new.binary = control * 200 > span || high * 2 > span;
    if (!new.binary) { *L = new; return; }

    /* Record length: the distance at which most bytes repeat. */
    int half = (int)(n / 2 < 2048 ? n / 2 : 2048);
    int far = (int)(n - (u64)half < MAX_ROW ? n - (u64)half : MAX_ROW);
    const u8 *end = h + n - half;
    int best = 0, sum = 0, same[MAX_ROW + 1];
    for (int lag = 2; lag <= far; lag++) {
        int equal = 0;
        for (int i = 0; i < half;) { /* in blocks that a byte can count */
            int stop = half - i < 240 ? half : i + 240;
            u8 some = 0;
            for (; i < stop; i++) some += end[i] == end[i - lag];
            equal += some;
        }
        same[lag] = equal;
        sum += equal;
        if (equal > best) best = equal;
    }
    int usual = far > 1 ? sum / (far - 1) : 0;
    new.record = L->record ? L->record : 4;
    if (best > usual + usual / 8 + half / 64)
        for (int lag = 2; lag <= far; lag++)
            if (same[lag] - usual >= (best - usual) * 7 / 8) { new.record = lag; break; }

    /* Integers: the format whose values change least, in bits per byte. */
    double least = 1e9;
    for (int s = 0; s < 5; s++)
        for (int form = 0; form < (s ? 4 : 2) * sizes[s]; form++)
            for (int channels = 1; channels <= 4; channels++) {
                int size = sizes[s], step = size * channels, phase = form % size;
                int is_signed = form / size & 1, little = form / size >> 1, used = 0, bits = 0;
                int first = (int)(((u64)phase + (u64)size - (n - (u64)half) % (u64)size) % (u64)size);
                int skip = size * (half / size > 256 ? half / size / 256 : 1);
                if ((u64)(half + 2 * step) > n) continue;
                if (first + size <= half) used = (half - size - first) / skip + 1;
                if (used < 16) continue;
                bits = changes(end, first, half, skip, step, size, little, is_signed);
                double cost = ((double)bits / used + 1.5) / size + 0.02 * channels;
                if (size == L->size && little == L->little && phase == L->phase
                    && is_signed == L->is_signed && step == L->step)
                    cost *= 0.97; /* change only for a clear reason */
                if (cost < least) {
                    least = cost;
                    new.size = size; new.little = little; new.is_signed = is_signed;
                    new.phase = phase; new.step = step;
                }
            }
    if (!new.size) { new.size = new.step = 1; }

    /* Rows: the distance at which whole numbers are closest. */
    int size = new.size, count = 0;
    int first = (int)(((u64)new.phase + (u64)size - (n - (u64)half) % (u64)size) % (u64)size);
    int skip = size * (half / size > 256 ? half / size / 256 : 1), lowest = 1 << 30, row = 0;
    int64_t all = 0;
    for (int lag = 16 * new.step; lag <= far; lag += new.step) {
        int bits = changes(end, first, half, skip, lag, size, new.little, new.is_signed);
        all += bits;
        count++;
        if (bits < lowest) { lowest = bits; row = lag; }
    }
    if (count > 8 && lowest < all / count * 7 / 8) new.row = row;
    /* A row found before may only look a little worse here. */
    if (L->row && L->step == new.step && L->size == size && L->row != new.row && L->row <= far) {
        int bits = changes(end, first, half, skip, L->row, size, new.little, new.is_signed);
        if (!new.row || bits <= lowest + lowest / 16) new.row = L->row;
    }
    if (new.size != L->size || new.step != L->step || new.little != L->little
        || new.is_signed != L->is_signed || new.phase != L->phase || new.row != L->row) {
        memset(&P->near, 0, sizeof P->near);
        memset(&P->before, 0, sizeof P->before);
        P->number_at = ~0ull;
    } else if (n >= 32 * LOOK) { /* nothing changed, so look less often */
        if (P->look_gap < LOOK_MAX) P->look_gap *= 2;
        P->next_look = n + P->look_gap;
        return;
    }
    P->look_gap = LOOK;
    *L = new;

    /* The number detective takes a record to be made of 32 or 16 bit fields. */
    Layout *F = &P->fields;
    int each = new.record < 6 || new.record % 2 ? 0 : new.record % 4 ? 2 : 4;
    if (each != F->size) F->phase = 0;
    F->size = each;
    if (new.size >= each && each) { F->phase = new.phase % each; F->little = new.little; }
    F->is_signed = 1;
    F->record = new.record;
}

/* Learn from the number that x led to, then solve for the weights. */
static void fit_learn(Fitted *F, double y) {
    int n = F->taps;
    if (F->seen >= 4096 && F->seen % 2 == 0) { F->seen++; return; } /* every other will do */
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) F->cov[i][j] = F->cov[i][j] * 0.998 + F->x[i] * F->x[j];
        F->cross[i] = F->cross[i] * 0.998 + F->x[i] * y;
    }
    F->seen++; /* solve again ever less often */
    if (F->seen % (F->seen < 64 ? 1 : F->seen < 16384 ? 2 : 8)) return;
    double low[TAPS][TAPS], z[TAPS], scale = 1;
    for (int i = 0; i < n; i++) scale += F->cov[i][i];
    double ridge = scale * 1e-5 / n + 1e-3;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double v = F->cov[i][j] + (i == j ? ridge : 0);
            for (int k = 0; k < j; k++) v -= low[i][k] * low[j][k];
            if (i == j) {
                if (!(v > 1e-12)) return;
                low[i][i] = sqrt(v);
            } else {
                low[i][j] = v / low[j][j];
            }
        }
        double v = F->cross[i];
        for (int k = 0; k < i; k++) v -= low[i][k] * z[k];
        z[i] = v / low[i][i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double v = z[i];
        for (int k = i + 1; k < n; k++) v -= low[k][i] * F->weight[k];
        F->weight[i] = v / low[i][i];
    }
}

static int64_t fit_guess(const Fitted *F, int64_t base) {
    double sum = 0;
    for (int i = 0; i < F->taps; i++) sum += F->weight[i] * F->x[i];
    if (!(sum > -4e18 && sum < 4e18)) return base;
    return (int64_t)((u64)base + (u64)(int64_t)(sum < 0 ? sum - 0.5 : sum + 0.5));
}

/* At the start of a number: guess it from those around it. */
static void guess_number(Predictor *P) {
    Layout *L = &P->layout;
    u64 n = P->length;
    int step = L->step, row = L->row;
#define AT(back) ((back) > 0 && n >= (u64)(back) \
        ? number(P->history + n - (back), L->size, L->little, L->is_signed) : 0)
    if (P->number_at + (u64)L->size == n) {
        int64_t v = AT(L->size);
        int64_t change = (int64_t)((u64)v - (u64)P->base);
        fit_learn(&P->near, (double)change);
        fit_learn(&P->before, (double)change);
        P->last_error = bits_in(magnitude((int64_t)((u64)v - (u64)P->near_guess)));
    }
    P->number_at = n;
    int64_t w = AT(step), ww = AT(2 * step), www = AT(3 * step);
    int64_t up = row ? AT(row) : ww, left_up = row ? AT(row + step) : www;
    int64_t right_up = row ? AT(row - step) : w, up2 = row ? AT(2 * row) : AT(4 * step);
#define LESS(a, b) ((int64_t)((u64)(a) - (u64)(b)))
#define PLUS(a, b) ((int64_t)((u64)(a) + (u64)(b)))
    P->base = w;
    Fitted *F = &P->near;
    int64_t around[TAPS] = {up, left_up, right_up, ww, up2, AT(L->size), AT(row + 2 * step),
        AT(row - 2 * step), AT(2 * row + step), AT(2 * row - step), www,
        row && step > L->size ? AT(row + L->size) : AT(5 * step)};
    F->taps = 12;
    for (int i = 0; i < 12; i++) F->x[i] = (double)LESS(around[i], w);
    F = &P->before;
    F->taps = TAPS;
    int others = step / L->size - 1, t = 0;
    for (int i = 1; i <= others && i <= 3; i++) {
        F->x[t++] = (double)LESS(AT(i * L->size), w);
        F->x[t++] = (double)LESS(AT(i * L->size + step), w);
    }
    for (int i = 2; t < TAPS; i++) F->x[t++] = (double)LESS(AT(i * step), w);
    int64_t near = fit_guess(&P->near, w), before = fit_guess(&P->before, w);
    int64_t plane = PLUS(w, LESS(up, left_up));
    int64_t low = w < up ? w : up, high = w < up ? up : w;
    (void)low; (void)high;
    int64_t *g = P->guess;
    g[0] = before;
    g[1] = PLUS(near, LESS(before, near) / 2);
    g[2] = plane;
    g[3] = w;
    g[4] = up;
    g[5] = PLUS(w, LESS(w, ww));
    g[6] = PLUS(near, LESS(w, left_up) / 8);
    P->near_guess = near;
#undef AT
#undef LESS
#undef PLUS
}

/* The next byte of a number as a context, given a guess of the whole number
 * and the bytes of it already known: what the byte should be, and `extra`
 * more bits of how the guess lies around that. */
static u64 expect_byte(const Predictor *P, const Layout *L, int64_t guess, int done, int extra) {
    const u8 *p = P->history + P->length - done;
    int bits = 8 * L->size;
    u64 mask = bits == 64 ? ~0ull : (1ull << bits) - 1, top = 1ull << (bits - 1);
    u64 g = ((u64)guess & mask) ^ (L->is_signed ? top : 0), known = 0;
    if (!L->little) {
        for (int i = 0; i < done; i++)
            known = known << 8 | (u8)(p[i] ^ (i == 0 && L->is_signed ? 128 : 0));
        int below = bits - 8 * done; /* bits still unknown */
        if (done) {
            u64 from = known << below, to = from + ((1ull << below) - 1);
            /* 1 and 2: the number is known to be above or below the guess. */
            if (g < from) return 1ull << 32 | (u64)bits_in((from - g) >> (below - 8)) << 1;
            if (g > to) return 2ull << 32 | (u64)bits_in((g - to) >> (below - 8)) << 1;
            g -= from;
        }
        int shift = below - 8 - extra;
        return shift >= 0 ? g >> shift : g << -shift;
    }
    /* Low bytes first: the number nearest the guess that ends as known. */
    for (int i = done - 1; i >= 0; i--) known = known << 8 | p[i];
    int have = 8 * done;
    u64 error = 0;
    if (done) {
        u64 low = (1ull << have) - 1;
        u64 up = (g & ~low) | known;
        error = (g - known) & low;               /* 0: the guess ends as known */
        if (g - up == error && error > low / 2) up += low + 1; /* round to nearest */
        else if (up > g && up - g > low / 2) up -= low + 1;
        g = up & mask;
        error >>= have - extra;
    } else {
        extra = 0;
    }
    u64 byte = g >> have & 255;
    if (L->is_signed && done == L->size - 1) byte ^= 128;
    return byte << extra | error;
}

/* At the start of a field: is it computed from others, as a total is? */
static void guess_field(Predictor *P) {
    const Layout *F = &P->fields;
    Detective *D = &P->numbers;
    u64 n = P->length;
    if (P->field_at + (u64)F->size == n)
        learn_number(D, number(P->history + n - F->size, F->size, F->little, 1), 0, 0, 0, 1);
    P->field_at = n;
    P->rule_trust = 0;
    D->key[0] = (n % (u64)F->record) * 4 + 3;
    Place *A = place_at(D, D->key[0], 0);
    double value;
    int chosen = A ? best_rule(D, A, &value) : -1;
    if (chosen >= 0 && in_units(value, 0, &P->field_guess)) P->rule_trust = rule_trust(A->rules + chosen);
}

/* Advance over count bytes. With data, predict it and store the probability
 * of each bit in probs (if not NULL). Without data, decode it from d. */
static void run(Predictor *P, const u8 *data, u64 count, u16 *probs, Decoder *d) {
    for (u64 k = 0; k < count; k++) {
        u64 recent = 0, n = P->length;
        if (n >= P->next_look) look(P);
        const Layout *L = &P->layout;
        int binary = L->binary, active = binary ? BINARY_RULES : TEXT_RULES;
        int sets = binary ? BINARY_SETS : TEXT_SETS;
        int vecs = (FIXED_INPUTS + PER * active + 15) / 16 * 4;
        for (int i = 0; i < 8 && (u64)i < n; i++)
            recent |= (u64)P->history[n - 1 - i] << (8 * i);
        u8 c1 = recent & 255;
        float rate = RATE + EARLY_RATE / (1.0f + (float)n / SETTLE);
        u64 column = n - P->line_start;
        u64 up = P->prev_line + column;
        u8 above = up < P->line_start ? P->history[up] : 0;
        u8 first = column ? P->history[P->line_start] : 0;
        int long_expected = P->long_len ? P->history[P->long_pos] | 256 : 0;
        int long_bucket = P->long_len < 32 ? P->long_len / 4
                        : P->long_len < 512 ? 8 + P->long_len / 32
                        : P->long_len < 8192 ? 24 + P->long_len / 1024 : 33;
        if (P->long_len >= SURE) {
            /* Deep in a long repeat, only ask whether it goes on. */
            int byte = data ? data[k] : 0, c = 1;
            for (int b = 7; b >= 0; b--) {
                int agrees = long_expected >> (b + 1) == c, want = long_expected >> b & 1, bit;
                u32 *slot = agrees ? &P->sure_slots[long_bucket][b] : &P->unsure_slots[c];
                int p = (int)(*slot >> 16);
                if (agrees && !want) p = 65536 - p;
                u16 p16 = (u16)(p < 1 ? 1 : p > 65535 ? 65535 : p);
                if (data) {
                    bit = byte >> b & 1;
                    if (probs) probs[k * 8 + (u64)(7 - b)] = p16;
                } else {
                    bit = decode_bit(d, p16);
                }
                update_wide(slot, agrees ? bit == want : bit, 1023);
                c = c << 1 | bit;
            }
            add_byte(P, (u8)c);
            continue;
        }
        const Detective *D = &P->numbers;
        u64 context[CONTEXTS] = {0, recent & 0xFF, recent & 0xFFFF, recent & 0xFFFFFF};
        u8 off[CONTEXTS] = {0}; /* rules with nothing to say are left out */
        u64 after1 = (u64)P->after1[c1] << 8 | c1;
        u64 after2 = (u64)(P->after2[recent & 65535] & 0xFFFFFF) << 16 | (recent & 0xFFFF);
        u64 field = 0, done = 0, *r = context + 4;
        int expecting = 0;
        if (!binary) {
            r[0] = recent & 0xFFFFFFFF;
            r[1] = mix(recent) + 1234567;
            r[2] = P->word + c1;
            r[3] = P->word + mix(P->last_word) + c1;
            r[4] = P->word + mix(P->older_word) + c1 + 77;
            r[5] = after1;
            r[6] = ((u64)above << 16 | c1) + ((u64)first << 32);
            r[7] = (u64)first << 32 | (recent & 0xFFFF) << 8 | (column < 255 ? column : 255);
            r[8] = recent & 0xFFFF0000;
            for (int i = 0; i < PLACES; i++) {
                r[9 + i] = expect_char(D, i, c1);
                off[4 + 9 + i] = !D->guess_size[i];
                expecting = expecting * 8 + (!D->guess_size[i] ? 0 : !D->fits[i] ? 7
                                             : 1 + D->trust[i] * 5 / 32);
            }
        } else {
            field = n % (u64)L->record;
            r[0] = recent & 0xFFFFFF00;
            r[1] = recent & 0xFFFF0000;
            r[2] = after2;
            r[3] = after1;
            r[4] = field | (u64)L->record << 16;
            u64 back = (u64)L->record, r1 = n >= back ? P->history[n - back] : 0;
            r[5] = field | r1 << 16;
            r[6] = n % 4 | (recent & 0xF0F0F0F0) << 8; /* machine code */
            done = (n + (u64)L->size - (u64)L->phase) % (u64)L->size;
            if (!done) guess_number(P);
            static const int extra[NUMERIC] = {3, 2, 2, 0, 0, 1, 3};
            u64 *g = r + 7;
            for (int i = 0; i < NUMERIC; i++)
                g[i] = expect_byte(P, L, P->guess[i], (int)done, extra[i]) ^ done << 52;
            g[1] ^= (u64)P->last_error << 46;
            /* A field computed from others. */
            const Layout *F = &P->fields;
            off[CONTEXTS - 1] = 1;
            if (F->size) {
                u64 into = (n + (u64)F->size - (u64)F->phase) % (u64)F->size;
                if (!into) guess_field(P);
                if (P->rule_trust) {
                    off[CONTEXTS - 1] = 0;
                    g[NUMERIC] = expect_byte(P, F, P->field_guess, (int)into, 0)
                               ^ into << 52 ^ (u64)P->rule_trust << 40;
                }
            } else {
                P->rule_trust = 0;
            }
        }
        u64 hashed[CONTEXTS];
        for (int i = 1; i < active; i++) hashed[i] = mix(context[i] + ((u64)i << 56)) + i;

        int byte = data ? data[k] : 0, c = 1;
        int expected = P->match_len ? P->history[P->match_pos] | 256 : 0;
        int length_bucket = P->match_len < 16 ? P->match_len
                          : P->match_len < 32 ? 16 + (P->match_len - 16) / 4
                          : 20 + (P->match_len - 32) / 32;
        u16 *line[CONTEXTS];
        int known = 0;
        float x[INPUTS] __attribute__((aligned(16))) = {0};
        x[4] = 0.3f;

        for (int b = 7; b >= 0; b--) {
            int node;
            if (b == 7 || b == 3) {
                u64 half = b == 7 ? 0 : (u64)c * 0xD6E8FEB86659FD93ull;
                for (int i = 1; i < active; i++) {
                    if (off[i]) continue;
                    u64 at = mix(hashed[i] + half) & P->line_mask;
                    __builtin_prefetch(P->lines + at * LINE, 1);
                }
                known = 0;
                for (int i = 1; i < active; i++) {
                    if (off[i]) continue;
                    line[i] = find_line(P, hashed[i] + half);
                    if (i >= 2 && i <= (binary ? 6 : 5)) known += (line[i][1] >> 2 & 15) != 0;
                }
            }
            node = b >= 4 ? c : (c & ((1 << (3 - b)) - 1)) | 1 << (3 - b);

            u16 *slot[CONTEXTS];
            u32 *trust[CONTEXTS];
            slot[0] = &P->order0[c];
            for (int i = 1; i < active; i++) slot[i] = off[i] ? NULL : line[i] + node;
            for (int i = 0; i < active; i++) {
                if (off[i]) continue; /* its inputs stay 0 */
                u32 v = *slot[i], n = v >> 2 & 15;
                x[FIXED_INPUTS + PER * i] = level_stretch[v >> 6];
                trust[i] = &P->trust[binary][i][(v >> 9) << 6 | (v & 63)];
                x[FIXED_INPUTS + PER * i + 1] = n ? stretch_table[*trust[i] >> 20] : 0;
            }
            int matching = expected >> (b + 1) == c, want = 0;
            u32 *match_slot = NULL;
            x[0] = x[1] = 0;
            if (matching) {
                want = expected >> b & 1;
                match_slot = &P->match_slots[length_bucket];
                u32 p = *match_slot >> 10;
                float s = stretch_table[p >> 10], e = ((float)p - 2097152.0f) / 1048576.0f;
                x[0] = want ? s : -s;
                x[1] = want ? e : -e;
            }

            u32 *long_slot = NULL;
            int long_want = 0;
            x[2] = x[3] = 0;
            if (long_expected >> (b + 1) == c) {
                long_want = long_expected >> b & 1;
                long_slot = &P->long_slots[long_bucket];
                u32 p = *long_slot >> 10;
                float s = stretch_table[p >> 10], e = ((float)p - 2097152.0f) / 1048576.0f;
                x[2] = long_want ? s : -s;
                x[3] = long_want ? e : -e;
            }
            int match_kind = !matching ? 0 : length_bucket < 12 ? 1 : length_bucket < 20 ? 2 : 3;
            float *w[SETS] = {
                P->weights[binary][0][(known * 4 + match_kind) * 8 + b],
                P->weights[binary][1][c1],
                P->weights[binary][2][recent >> 8 & 255],
                P->weights[binary][3][(P->word_len < 15 ? P->word_len : 15) << 3 | b],
                binary ? P->weights[1][4][first]
                       : P->weights[0][4][expecting << 3 | b],
                binary ? P->weights[1][5][matching ? expected & 255 : 256 + b]
                       : P->weights[0][5][(c1 >> 4) << 8 | c],
            };
            if (binary) w[6] = P->weights[1][6][(field & 511) << 3 | (u64)b];
            float out[SETS], guess[SETS], total = 0, total2 = 0;
            float *fw2 = P->final_weights2[binary][c1 << 3 | b], *fw = P->final_weights[binary][c];
            const vec *xv = (const vec *)x;
            for (int s = 0; s < sets; s++) {
                const vec *wv = (const vec *)w[s];
                vec a = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                for (int j = 0; j < vecs; j += 4) {
                    a += wv[j] * xv[j]; a1 += wv[j + 1] * xv[j + 1];
                    a2 += wv[j + 2] * xv[j + 2]; a3 += wv[j + 3] * xv[j + 3];
                }
                a = (a + a1) + (a2 + a3);
                float dot = (a[0] + a[1]) + (a[2] + a[3]);
                dot = dot > 11.9f ? 11.9f : dot < -11.9f ? -11.9f : dot;
                out[s] = dot;
                guess[s] = squash(dot);
                total += fw[s] * dot;
                total2 += fw2[s] * dot;
            }
            float mixed = squash(total), mixed2 = squash(total2);
            float mixed1 = mixed;
            total = (total + total2) * 0.5f;
            mixed = squash(total);

            /* Correct the result by how such predictions turned out before. */
            float at = total < -7.99f ? -7.99f : total > 7.99f ? 7.99f : total;
            float place = (at + 8) * 2;
            int j = (int)place;
            float part = place - (float)j;
            float *t1 = P->apm1[c | c1 << 8] + j;
            float r1 = t1[0] * (1 - part) + t1[1] * part;
            float *t2 = P->apm2[(matching ? (expected & 255) : 0) << 8 | c] + j;
            float r2 = t2[0] * (1 - part) + t2[1] * part;
            float final = (mixed * 2 + r1 + r2) * 0.25f;
            int code = (int)(final * 65536.0f);
            u16 p16 = (u16)(code < 1 ? 1 : code > 65535 ? 65535 : code);

            int bit;
            if (data) {
                bit = byte >> b & 1;
                if (probs) probs[k * 8 + (u64)(7 - b)] = p16;
            } else {
                bit = decode_bit(d, p16);
            }

            float y = (float)bit;
            float miss = y - mixed;
            if (miss > SMALL || miss < -SMALL) for (int s = 0; s < sets; s++) {
                float wrong = y - guess[s], step = wrong * rate;
                fw[s] += (y - mixed1) * FINAL_RATE * out[s];
                fw2[s] += (y - mixed2) * FINAL_RATE * out[s];
                vec sv = {step, step, step, step};
                vec *wv = (vec *)w[s];
                for (int i = 0; i < vecs; i++) wv[i] += sv * xv[i];
            }
            t1[part > 0.5f] += (y - t1[part > 0.5f]) * 0.02f;
            t2[part > 0.5f] += (y - t2[part > 0.5f]) * 0.02f;
            for (int i = 0; i < active; i++) {
                if (off[i]) continue;
                *slot[i] = next_state[bit][*slot[i]];
                update_wide(trust[i], bit, 1023);
            }
            if (long_slot) update_wide(long_slot, bit == long_want, 1023);
            if (matching) update_wide(match_slot, bit == want, 1023);
            c = c << 1 | bit;
        }
        add_byte(P, (u8)c);
    }
}

/* Remember bytes without learning from them. */
int predictor_skip(Predictor *P, const u8 *data, u64 count) {
    if (count > P->capacity - P->length) return -1;
    for (u64 i = 0; i < count; i++) add_byte(P, data[i]);
    return 0;
}

int predictor_learn(Predictor *P, const u8 *data, u64 count, u16 *probs) {
    if (count > P->capacity - P->length) return -1;
    run(P, data, count, probs, NULL);
    return 0;
}

int predictor_decode(Predictor *P, const u8 *code, u64 code_len, u8 *out, u64 count) {
    if (count > P->capacity - P->length) return -1;
    Decoder d = {0, 0xFFFFFFFFu, 0, code, 0, code_len};
    for (; d.in_pos < 4; d.in_pos++)
        d.value = d.value << 8 | (d.in_pos < code_len ? code[d.in_pos] : 0);
    u64 start = P->length;
    run(P, NULL, count, NULL, &d);
    memcpy(out, P->history + start, count);
    return 0;
}

/* Bits needed to code data given the probabilities of its bits. */
double coding_cost(const u8 *data, u64 count, const u16 *probs) {
    double cost = 0;
    for (u64 i = 0; i < count * 8; i++) {
        u32 p = probs[i];
        cost += bit_cost[data[i >> 3] >> (7 - (i & 7)) & 1 ? p : 65536 - p];
    }
    return cost;
}

/* Arithmetic code data into out; returns the length in bits. out needs room
 * for 2 bytes per input bit plus 8. */
u64 encode(const u8 *data, u64 count, const u16 *probs, u8 *out) {
    u32 low = 0, high = 0xFFFFFFFFu;
    u64 n = 0;
    for (u64 i = 0; i < count * 8; i++) {
        u32 mid = split(low, high, probs[i]);
        if (data[i >> 3] >> (7 - (i & 7)) & 1) high = mid; else low = mid + 1;
        while (!((low ^ high) >> 24)) {
            out[n++] = high >> 24;
            low <<= 8;
            high = high << 8 | 255;
        }
    }
    /* Shortest ending that stays in range when followed by zeros. */
    for (int size = 0; size <= 32; size++) {
        u64 step = 1ull << (32 - size), value = (low + step - 1) / step * step;
        if (value <= high) {
            for (int i = 0; i < 4; i++) out[n + i] = (u8)(value >> (24 - 8 * i));
            return n * 8 + size;
        }
    }
    return 0; /* not reached: size 32 always fits */
}

/* ------------------------------------------------------- function search */

/* Berlekamp-Massey over '0'/'1' characters. Returns the order of the shortest
 * xor recurrence, or -1 if it is above max_order; taps bit i is b(n-i). */
int solve_recurrence(const char *bits, int count, int max_order, u64 *taps) {
    u128 conn = 1, prev = 1, seen = 0;
    int order = 0, shift = 1;
    for (int n = 0; n < count; n++, shift++) {
        seen = seen << 1 | (bits[n] == '1');
        u128 hit = seen & conn;
        if (!((__builtin_popcountll((u64)hit) + __builtin_popcountll((u64)(hit >> 64))) & 1))
            continue;
        u128 old = conn;
        conn ^= prev << shift;
        if (2 * order <= n) {
            prev = old;
            order = n + 1 - order;
            shift = 0;
            if (order > max_order) return -1;
        }
    }
    if (count < 2 * order) return -1;
    *taps = (u64)conn;
    return order;
}

static inline u64 wrap_mask(int size) {
    return size == 8 ? ~0ull : (1ull << (8 * size)) - 1;
}

static inline int64_t as_signed(u64 v, int size) {
    int s = 64 - 8 * size;
    return (int64_t)(v << s) >> s;
}

static inline u64 load(const u8 *p, int size, int little) {
    u64 v = 0;
    for (int i = 0; i < size; i++) v = v << 8 | p[little ? size - 1 - i : i];
    return v;
}

/* For each integer layout, whether the next 4 values fit a quadratic. Returns
 * a bit mask; sizes and little describe the layouts. */
u32 counter_layouts(const u8 *data, int available, const int *sizes,
                    const int *little, int layouts) {
    u32 found = 0;
    for (int k = 0; k < layouts; k++) {
        int size = sizes[k];
        if (4 * size > available) continue;
        u64 v[4];
        for (int i = 0; i < 4; i++) v[i] = load(data + i * size, size, little[k]);
        if (!((v[3] - 3 * v[2] + 3 * v[1] - v[0]) & wrap_mask(size))) found |= 1u << k;
    }
    return found;
}

/* How many of count '0'/'1' characters an xor recurrence reproduces, given
 * that the first `order` are its seed. taps bit i is b(n-i). */
u64 recurrence_reach(const char *bits, u64 count, int order, u64 taps) {
    u64 seen = 0;
    for (u64 n = 0; n < count; n++) {
        int bit = bits[n] == '1';
        if (n >= (u64)order && (__builtin_popcountll(seen & (taps >> 1)) & 1) != bit) return n;
        seen = seen << 1 | (u64)bit;
    }
    return count;
}

static inline int bit_length(u64 v) { return v ? 64 - __builtin_clzll(v) : 0; }

/* Average share of each integer's bits needed for the change since the last
 * value in its channel, or since the last difference between channels. */
double layout_score(const u8 *data, int count, int size, int little, int channels) {
    u64 v[64], total = 0;
    if (count > 64) count = 64;
    for (int i = 0; i < count; i++) v[i] = load(data + i * size, size, little);
    for (int c = 0; c < channels; c++) {
        u64 alone = 0, linked = 0;
        for (int i = c + channels; i < count; i += channels) {
            int64_t a = as_signed(v[i] - v[i - channels], size);
            alone += bit_length(a < 0 ? -(u64)a : (u64)a);
            if (c) {
                a = as_signed(v[i] - v[i - 1] - v[i - channels] + v[i - channels - 1], size);
                linked += bit_length(a < 0 ? -(u64)a : (u64)a);
            }
        }
        total += c && linked < alone ? linked : alone;
    }
    return ((double)total / (count - channels) + 1 + 0.05 * channels) / (8 * size);
}

typedef struct {
    int64_t slope;
    u64 start;
    double cost;
    int order, rice, linked;
} Fit;

static double rice_cost(const u64 *u, u64 n, int k, int width, int escape) {
    u64 cost = 0;
    for (u64 i = 0; i < n; i++) {
        u64 q = u[i] >> k;
        cost += q < (u64)escape ? q + 1 + k : (u64)(escape + width);
    }
    return (double)cost;
}

static void fit_track(const u64 *v, u64 n, int size, int escape, u64 *work, Fit *best) {
    int width = 8 * size;
    u64 mask = wrap_mask(size), *diff = work, *folded = work + n;
    double mid = (n - 1) / 2.0, sum = 0, slope = 0;
    for (u64 i = 0; i < n; i++) {
        double near = (double)as_signed(v[i] - v[0], size);
        sum += near;
        slope += ((double)i - mid) * near;
    }
    slope /= (double)n * ((double)n * (double)n - 1) / 12;
    double offset = sum / n - slope * mid, fixed = slope * 65536;
    best->cost = INFINITY;
    int line_fits = fabs(offset) < 4e18 && fabs(fixed) * n < 4e18;
    int64_t step = line_fits ? llround(fixed) : 0;
    u64 start = (v[0] + (u64)(line_fits ? llround(offset) : 0)) & mask;
    memcpy(diff, v, n * sizeof *v);
    for (int order = 0; order <= 3; order++) {
        u64 count = n - order;
        u128 total = 0;
        for (u64 i = 0; i < count; i++) {
            u64 e;
            if (order) e = diff[i] = diff[i + 1] - diff[i];
            else e = v[i] - start - (u64)(step * (int64_t)i >> 16);
            int64_t s = as_signed(e, size);
            folded[i] = s >= 0 ? 2 * (u64)s : 2 * (0 - (u64)s) - 1;
            total += folded[i];
        }
        int guess = bit_length((u64)(total / count));
        for (int k = guess > 2 ? guess - 2 : 0; k <= guess && k < width; k++) {
            double cost = rice_cost(folded, count, k, width, escape)
                        + width * (order ? order : 1);
            if (cost < best->cost) {
                best->cost = cost;
                best->order = order;
                best->rice = k;
                best->start = start;
                best->slope = step;
            }
        }
    }
}

/* Fit each of the interleaved channels; returns the total cost in bits. */
double fit_channels(const u8 *data, u64 count, int size, int little, int channels,
                    int escape, Fit *fits) {
    u64 n = count / channels, mask = wrap_mask(size);
    u64 *buffer = malloc(5 * n * sizeof(u64) + 8);
    if (!buffer) return INFINITY;
    u64 *now = buffer, *before = buffer + n, *gaps = buffer + 2 * n, *work = buffer + 3 * n;
    double total = 0;
    for (int c = 0; c < channels; c++) {
        for (u64 i = 0; i < n; i++) now[i] = load(data + (i * channels + c) * size, size, little);
        fit_track(now, n, size, escape, work, &fits[c]);
        fits[c].linked = 0;
        if (c) {
            Fit other;
            for (u64 i = 0; i < n; i++) gaps[i] = (now[i] - before[i]) & mask;
            fit_track(gaps, n, size, escape, work, &other);
            if (other.cost < fits[c].cost) { fits[c] = other; fits[c].linked = 1; }
        }
        total += fits[c].cost + 9;
        u64 *swap = now; now = before; before = swap;
    }
    free(buffer);
    return total;
}

/* ------------------------------------------------------------ machine code
 *
 * x86 calls and jumps are E8 or E9 and a 32-bit distance. ARM ones are aligned
 * 32-bit words with a 26-bit distance in words, and ADRP has a 21-bit distance
 * in 4 KB pages. Distances become targets, kept in the same range of values so
 * that the change can be undone. On x86 the high byte is put first.
 */
static void store32(u8 *p, u32 v) {
    for (int i = 0; i < 4; i++) p[i] = (u8)(v >> (8 * i));
}

void move_branches(u8 *d, u64 start, u64 end, int kind, int back) {
    if (kind == 1) {
        for (u64 i = start; i + 5 <= end; i++) {
            if ((d[i] & 0xFE) != 0xE8) continue;
            u8 *p = d + i + 1;
            u32 v = back ? __builtin_bswap32(load32(p)) : load32(p);
            if (v >> 24 == 0 || v >> 24 == 255) {
                u32 at = (u32)i, moved = (back ? v - at : v + at) & 0x1FFFFFF;
                v = moved & 0x1000000 ? moved | 0xFF000000u : moved;
            }
            store32(p, back ? v : __builtin_bswap32(v));
            i += 4;
        }
        return;
    }
    for (u64 i = (start + 3) & ~3ull; i + 4 <= end; i += 4) {
        u32 v = load32(d + i);
        if (v >> 26 == 0x25) {
            u32 at = (u32)(i >> 2);
            v = (v & 0xFC000000u) | ((back ? v - at : v + at) & 0x3FFFFFF);
        } else if ((v & 0x9F000000u) == 0x90000000u) {
            u32 at = (u32)(i >> 12), far = (v >> 29 & 3) | (v >> 5 & 0x7FFFF) << 2;
            far = (back ? far - at : far + at) & 0x1FFFFF;
            v = (v & 0x9F00001Fu) | (far & 3) << 29 | (far >> 2) << 5;
        } else {
            continue;
        }
        store32(d + i, v);
    }
}

/* Which blocks are machine code: 0, 1 for x86 or 2 for ARM. Calls to targets
 * seen shortly before must be more common than equal distances. */
void code_kinds(const u8 *d, u64 count, u64 block, u8 *kinds) {
    enum { SLOTS = 4096 };
    static const int least = 8;
    u32 *seen = calloc(4 * SLOTS, sizeof(u32));
    if (!seen) return;
    for (u64 b = 0; b * block < count; b++) {
        u64 start = b * block, end = start + block < count ? start + block : count;
        int score[2] = {0, 0};
        for (u64 i = start; i + 5 <= end; i++) {
            u32 far, at;
            int kind;
            if ((d[i] & 0xFE) == 0xE8 && (d[i + 4] == 0 || d[i + 4] == 255)) {
                kind = 0; far = load32(d + i + 1); at = (u32)i;
                if (far + 256 < 512) continue;
            } else if (i % 4 == 0 && d[i + 3] >> 2 == 0x25) {
                kind = 1; far = load32(d + i) & 0x3FFFFFF; at = (u32)(i >> 2);
            } else {
                continue;
            }
            u32 target = (far + at) | 1u << 31, same = far | 1u << 31;
            u32 *t = seen + 2 * kind * SLOTS + (mix(target) >> 20) % SLOTS;
            u32 *s = seen + (2 * kind + 1) * SLOTS + (mix(same) >> 20) % SLOTS;
            score[kind] += (*t == target) - (*s == same);
            *t = target;
            *s = same;
        }
        kinds[b] = score[0] >= least && score[0] >= score[1] ? 1 : score[1] >= least ? 2 : 0;
    }
    /* Fill gaps of a few blocks inside code. */
    u64 blocks = (count + block - 1) / block, last = blocks;
    for (u64 b = 0; b < blocks; b++) {
        if (!kinds[b]) continue;
        if (last < b && b - last <= 3 && kinds[last] == kinds[b])
            for (u64 i = last + 1; i < b; i++) kinds[i] = kinds[b];
        last = b;
    }
    free(seen);
}
