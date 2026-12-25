/*
 * Pristine 1 - a UCI chess engine written in C17
 * Copyright (c) 2026 BH12963
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#if defined(_WIN32)
#include <malloc.h>
static inline void *aligned_alloc_64(size_t size) {
  return _aligned_malloc((size + 63u) & ~(size_t)63u, 64);
}
static inline void aligned_free_64(void *ptr) { _aligned_free(ptr); }
#else
static inline void *aligned_alloc_64(size_t size) {
  void *ptr = NULL;
  size_t rounded = (size + 63u) & ~(size_t)63u;
  if (posix_memalign(&ptr, 64, rounded) != 0)
    return NULL;
  return ptr;
}
static inline void aligned_free_64(void *ptr) { free(ptr); }
#endif
#include <string.h>
#include <time.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define HL 1024
#define QA 255
#define QB 64
#define SCALE 400
#define EVAL_MAX 20000
#define NET_BYTES (((size_t)768 * HL + HL + (size_t)2 * HL + 1u) * (size_t)2)

#define BIT(s) (1ULL << (s))
#define LSB(x) __builtin_ctzll(x)
#define POP(x) __builtin_popcountll(x)
#define FROM(m) ((m) & 63)
#define TO(m) (((m) >> 6) & 63)
#define PROMO(m) (((m) >> 12) & 7)
#define MK_MV(f, t, p) ((Move)((f) | ((t) << 6) | ((p) << 12)))

#define INF 30000
#define MATE 29000
#define MAX_PLY 120
#define MAX_THREADS 1024
#define MAX_HASH_MB ((int64_t)1024 * 1024)
#define MAX_MULTIPV 1024
#define NONE_EVAL (-32000)

typedef uint64_t Bb;
typedef uint16_t Move;

enum { P, N, B, R, Q, K, EMPTY };
enum { WHITE, BLACK };
enum { TT_EXACT = 1, TT_BETA = 2, TT_ALPHA = 3 };

typedef struct {
  Bb pt[6];
  Bb occ[2];
  uint64_t key;
  uint64_t pk;
  uint64_t npk[2];
  uint8_t sq[64];
  int stm;
  int ep_sq;
  int cs;
  int hm;
  int npm[2];
} Head;

typedef struct {
  Head h;
  _Alignas(64) int16_t acc[2][HL];
  int acc_ok;
  int na;
  int ns;
  uint16_t af[2][2];
  uint16_t sf[2][3];
} Node;

// lock-free TT (key XOR data)
typedef struct {
  _Atomic uint64_t k;
  _Atomic uint64_t d;
} TTEntry;

typedef struct {
  int score;
  int eval;
  Move mv;
  int depth;
  int flag;
  int age;
  int ttpv;
} TTInfo;

typedef struct {
  Move list[256];
  int sc[256];
  int16_t see_cache[256];
  Move tt_mv;
  Move excl;
  int stage;
  int max_stage;
  int cnt;
  int idx;
  int ply;
} MovePicker;

typedef struct {
  int score;
  int seldepth;
  Move bm;
  Move pm;
  int pv_len;
  Move pv[64];
} PVLine;

static uint64_t Z_PC[2][6][64], Z_EP[64], Z_CS[16], Z_STM;
static uint64_t Z_PAWN[2][64], Z_NP[2][6][64];
static Bb N_ATK[64], K_ATK[64], P_ATK[2][64], LINE_MSK[3][64];
static uint8_t RANK_TAB[8][64], CASTLE_MSK[64];
static int LMR_TAB[64][64];

static const char *PIECES = "pnbrqk";
static const char *PROMOS = "?nbrq";
static const int PIECE_VAL[7] = {100, 320, 330, 500, 900, 20000, 0};

static TTEntry *tt;
static uint64_t tt_mask;
static _Atomic int tt_age = 0;

static int opt_hash = 64;
static int opt_threads = 1;
static int opt_move_overhead = 10;
static int opt_multipv = 1;
static int opt_ponder = 0;

static _Atomic int stop_flag = 0;
static _Atomic int is_ponder = 0;
static int search_running = 0;
static pthread_t main_srch_tid;
static _Atomic int64_t g_t0_ms = 0;
static _Atomic int64_t g_hard_ms = 0;
static double g_soft_ms = 0.0;
static _Atomic int64_t g_node_lim = 0;
static int g_max_depth = 64;
static int g_verbose = 1;

typedef struct {
  Node stk[MAX_PLY + 8];
  uint64_t hk[2048];
  int hn;
  int r0;
  int hist[2][64][64];
  Move killers[MAX_PLY + 8][2];
  int ev[MAX_PLY + 8];
  int de_cnt[MAX_PLY + 8];
  Move cm[2][6][64];
  int16_t ch1[2][6][64][6][64];
  int16_t ch2[2][6][64][6][64];
  int16_t ch4[2][6][64][6][64];
  int16_t ph[2][512][6][64];
  int16_t caph[6][64][6];
  uint8_t mpc[MAX_PLY + 8][2];
  int16_t ch_p[2][16384];
  int16_t ch_n[2][2][16384];
  int16_t ch_m[2][64][64];
  int16_t ch_c[2][6][64];
  Move pv_tbl[MAX_PLY + 8][MAX_PLY + 8];
  int pv_len[MAX_PLY + 8];
  int64_t node_tbl[64][64];
  int64_t local_nodes;
  _Atomic int64_t nodes;
  int seldepth;
  int min_nmp_ply;
  int rd;
  int tid;
  Move rb;
  Move root_excl[MAX_MULTIPV];
  int n_root_excl;
  int root_score;
} Thread;

static Thread *threads[MAX_THREADS];
static int n_alloc_threads = 0;

// NNUE net baked into binary
#ifndef NET_FILE
#define NET_FILE "net.bin"
#endif
#if defined(_WIN32)
__asm__(".section .rodata\n"
        ".balign 64\n"
        ".global net_start\n"
        "net_start:\n"
        ".incbin \"" NET_FILE "\"\n"
        ".global net_end\n"
        "net_end:\n"
        ".text\n");
#else
__asm__(".section .rodata\n"
        ".balign 64\n"
        ".global net_start\n"
        "net_start:\n"
        ".incbin \"" NET_FILE "\"\n"
        ".global net_end\n"
        "net_end:\n"
        ".previous\n");
#endif
extern const unsigned char net_start[], net_end[];

static const int16_t *FT_W, *FT_B, *OUT_W;
static int OUT_B;

static inline uint64_t pack_te(const TTInfo *ti) {
  uint64_t u = (uint16_t)ti->score;
  u |= (uint64_t)(uint16_t)ti->eval << 16;
  u |= (uint64_t)(uint16_t)ti->mv << 32;
  u |= (uint64_t)(uint8_t)(int8_t)ti->depth << 48;
  uint8_t f =
      (uint8_t)((ti->flag & 3) | ((ti->age & 31) << 2) | (ti->ttpv ? 128 : 0));
  u |= (uint64_t)f << 56;
  return u;
}

static inline void unpack_te(uint64_t data, TTInfo *ti) {
  ti->score = (int16_t)(data & 0xFFFFULL);
  ti->eval = (int16_t)((data >> 16) & 0xFFFFULL);
  ti->mv = (Move)((data >> 32) & 0xFFFFULL);
  ti->depth = (int)(int8_t)(uint8_t)((data >> 48) & 0xFFULL);
  uint8_t f = (uint8_t)((data >> 56) & 0xFFULL);
  ti->flag = f & 3;
  ti->age = (f >> 2) & 31;
  ti->ttpv = (f & 128) != 0;
}

static void load_net(void) {
  size_t sz = (size_t)((uintptr_t)net_end - (uintptr_t)net_start);
  if (sz < NET_BYTES || sz >= NET_BYTES + 64) {
    fprintf(stderr, "bad net: %zu bytes, expected %zu\n", sz, NET_BYTES);
    exit(1);
  }

  FT_W = (const int16_t *)net_start;
  FT_B = FT_W + (ptrdiff_t)768 * HL;
  OUT_W = FT_B + HL;
  OUT_B = OUT_W[(ptrdiff_t)2 * HL];

  // clamp weights so mullo doesn't overflow
  for (int i = 0; i < 2 * HL; i++) {
    if (OUT_W[i] > 128 || OUT_W[i] < -128) {
      fprintf(stderr, "bad net: output weight out of range\n");
      exit(1);
    }
  }
}

static inline int feat_idx(int view, int col, int pt, int sq) {
  return (col != view) * 384 + pt * 64 + (view == BLACK ? sq ^ 56 : sq);
}

static inline void apply_delta_view(const int16_t *src, int16_t *dst,
                                    const uint16_t *af, int na,
                                    const uint16_t *sf, int ns) {
  if (__builtin_expect(na == 0 && ns == 0, 0)) {
    memcpy(dst, src, HL * sizeof(int16_t));
    return;
  }

#if defined(__AVX512F__) && defined(__AVX512BW__)
  if (__builtin_expect(na == 1 && ns == 1, 1)) {
    const int16_t *a0 = FT_W + (size_t)af[0] * HL;
    const int16_t *s0 = FT_W + (size_t)sf[0] * HL;
    for (int i = 0; i < HL; i += 64) {
      __m512i x0 = _mm512_load_si512((const void *)(src + i));
      __m512i x1 = _mm512_load_si512((const void *)(src + i + 32));
      x0 = _mm512_add_epi16(x0, _mm512_load_si512((const void *)(a0 + i)));
      x1 = _mm512_add_epi16(x1, _mm512_load_si512((const void *)(a0 + i + 32)));
      x0 = _mm512_sub_epi16(x0, _mm512_load_si512((const void *)(s0 + i)));
      x1 = _mm512_sub_epi16(x1, _mm512_load_si512((const void *)(s0 + i + 32)));
      _mm512_store_si512((void *)(dst + i), x0);
      _mm512_store_si512((void *)(dst + i + 32), x1);
    }
  } else if (__builtin_expect(na == 1 && ns == 2, 1)) {
    const int16_t *a0 = FT_W + (size_t)af[0] * HL;
    const int16_t *s0 = FT_W + (size_t)sf[0] * HL;
    const int16_t *s1 = FT_W + (size_t)sf[1] * HL;
    for (int i = 0; i < HL; i += 64) {
      __m512i x0 = _mm512_load_si512((const void *)(src + i));
      __m512i x1 = _mm512_load_si512((const void *)(src + i + 32));
      x0 = _mm512_add_epi16(x0, _mm512_load_si512((const void *)(a0 + i)));
      x1 = _mm512_add_epi16(x1, _mm512_load_si512((const void *)(a0 + i + 32)));
      x0 = _mm512_sub_epi16(x0, _mm512_load_si512((const void *)(s0 + i)));
      x1 = _mm512_sub_epi16(x1, _mm512_load_si512((const void *)(s0 + i + 32)));
      x0 = _mm512_sub_epi16(x0, _mm512_load_si512((const void *)(s1 + i)));
      x1 = _mm512_sub_epi16(x1, _mm512_load_si512((const void *)(s1 + i + 32)));
      _mm512_store_si512((void *)(dst + i), x0);
      _mm512_store_si512((void *)(dst + i + 32), x1);
    }
  } else if (__builtin_expect(na == 2 && ns == 2, 1)) {
    const int16_t *a0 = FT_W + (size_t)af[0] * HL;
    const int16_t *a1 = FT_W + (size_t)af[1] * HL;
    const int16_t *s0 = FT_W + (size_t)sf[0] * HL;
    const int16_t *s1 = FT_W + (size_t)sf[1] * HL;
    for (int i = 0; i < HL; i += 64) {
      __m512i x0 = _mm512_load_si512((const void *)(src + i));
      __m512i x1 = _mm512_load_si512((const void *)(src + i + 32));
      x0 = _mm512_add_epi16(x0, _mm512_load_si512((const void *)(a0 + i)));
      x1 = _mm512_add_epi16(x1, _mm512_load_si512((const void *)(a0 + i + 32)));
      x0 = _mm512_add_epi16(x0, _mm512_load_si512((const void *)(a1 + i)));
      x1 = _mm512_add_epi16(x1, _mm512_load_si512((const void *)(a1 + i + 32)));
      x0 = _mm512_sub_epi16(x0, _mm512_load_si512((const void *)(s0 + i)));
      x1 = _mm512_sub_epi16(x1, _mm512_load_si512((const void *)(s0 + i + 32)));
      x0 = _mm512_sub_epi16(x0, _mm512_load_si512((const void *)(s1 + i)));
      x1 = _mm512_sub_epi16(x1, _mm512_load_si512((const void *)(s1 + i + 32)));
      _mm512_store_si512((void *)(dst + i), x0);
      _mm512_store_si512((void *)(dst + i + 32), x1);
    }
  } else {
    for (int i = 0; i < HL; i += 32) {
      __m512i x = _mm512_load_si512((const void *)(src + i));
      for (int j = 0; j < na; j++)
        x = _mm512_add_epi16(
            x,
            _mm512_load_si512((const void *)(FT_W + (size_t)af[j] * HL + i)));
      for (int j = 0; j < ns; j++)
        x = _mm512_sub_epi16(
            x,
            _mm512_load_si512((const void *)(FT_W + (size_t)sf[j] * HL + i)));
      _mm512_store_si512((void *)(dst + i), x);
    }
  }
#elif defined(__AVX2__)
  for (int i = 0; i < HL; i += 16) {
    __m256i x = _mm256_load_si256((const __m256i *)(src + i));
    for (int j = 0; j < na; j++)
      x = _mm256_add_epi16(
          x,
          _mm256_loadu_si256((const __m256i *)(FT_W + (size_t)af[j] * HL + i)));
    for (int j = 0; j < ns; j++)
      x = _mm256_sub_epi16(
          x,
          _mm256_loadu_si256((const __m256i *)(FT_W + (size_t)sf[j] * HL + i)));
    _mm256_store_si256((__m256i *)(dst + i), x);
  }
#elif defined(__aarch64__) || defined(__ARM_NEON)
  /* ARM NEON: eight signed 16-bit accumulator lanes per iteration. */
  for (int i = 0; i < HL; i += 8) {
    int16x8_t x = vld1q_s16(src + i);
    for (int j = 0; j < na; j++)
      x = vaddq_s16(x, vld1q_s16(FT_W + (size_t)af[j] * HL + i));
    for (int j = 0; j < ns; j++)
      x = vsubq_s16(x, vld1q_s16(FT_W + (size_t)sf[j] * HL + i));
    vst1q_s16(dst + i, x);
  }
#else
  for (int i = 0; i < HL; i++) {
    int x = src[i];
    for (int j = 0; j < na; j++)
      x += FT_W[(size_t)af[j] * HL + (size_t)i];
    for (int j = 0; j < ns; j++)
      x -= FT_W[(size_t)sf[j] * HL + (size_t)i];
    dst[i] = (int16_t)x;
  }
#endif
}

static inline void ensure_acc(Thread *th, int ply) {
  if (__builtin_expect(th->stk[ply].acc_ok, 1))
    return;

  int p = ply - 1;
  while (p > 0 && !th->stk[p].acc_ok)
    p--;

  for (int q = p + 1; q <= ply; q++) {
    apply_delta_view(th->stk[q - 1].acc[0], th->stk[q].acc[0], th->stk[q].af[0],
                     th->stk[q].na, th->stk[q].sf[0], th->stk[q].ns);
    apply_delta_view(th->stk[q - 1].acc[1], th->stk[q].acc[1], th->stk[q].af[1],
                     th->stk[q].na, th->stk[q].sf[1], th->stk[q].ns);
    th->stk[q].acc_ok = 1;
  }
}

static inline void acc_add_full(Node *nd, int col, int pt, int sq) {
  for (int v = 0; v < 2; v++) {
    const int16_t *w = FT_W + (size_t)feat_idx(v, col, pt, sq) * HL;
#if defined(__aarch64__) || defined(__ARM_NEON)
    for (int i = 0; i < HL; i += 8) {
      int16x8_t a = vld1q_s16(nd->acc[v] + i);
      int16x8_t b = vld1q_s16(w + i);
      vst1q_s16(nd->acc[v] + i, vaddq_s16(a, b));
    }
#else
    for (int i = 0; i < HL; i++)
      nd->acc[v][i] = (int16_t)(nd->acc[v][i] + w[i]);
#endif
  }
}

static int eval_ply(Thread *th, int ply) {
  ensure_acc(th, ply);
  const Node *nd = &th->stk[ply];
  const int16_t *side[2] = {nd->acc[nd->h.stm], nd->acc[nd->h.stm ^ 1]};
  int64_t sum = 0;

#if defined(__AVX512F__) && defined(__AVX512BW__)
  const __m512i zero = _mm512_setzero_si512();
  const __m512i qa = _mm512_set1_epi16(QA);
  __m512i acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
  const int16_t *a0 = side[0], *w0p = OUT_W;
  const int16_t *a1 = side[1], *w1p = OUT_W + HL;

  for (int i = 0; i < HL; i += 64) {
    __m512i v0 = _mm512_min_epi16(
        _mm512_max_epi16(_mm512_load_si512((const void *)(a0 + i)), zero), qa);
    __m512i v1 = _mm512_min_epi16(
        _mm512_max_epi16(_mm512_load_si512((const void *)(a0 + i + 32)), zero),
        qa);
    __m512i w0 = _mm512_load_si512((const void *)(w0p + i));
    __m512i w1 = _mm512_load_si512((const void *)(w0p + i + 32));
    acc0 = _mm512_add_epi32(acc0,
                            _mm512_madd_epi16(_mm512_mullo_epi16(v0, w0), v0));
    acc1 = _mm512_add_epi32(acc1,
                            _mm512_madd_epi16(_mm512_mullo_epi16(v1, w1), v1));

    __m512i u0 = _mm512_min_epi16(
        _mm512_max_epi16(_mm512_load_si512((const void *)(a1 + i)), zero), qa);
    __m512i u1 = _mm512_min_epi16(
        _mm512_max_epi16(_mm512_load_si512((const void *)(a1 + i + 32)), zero),
        qa);
    __m512i z0 = _mm512_load_si512((const void *)(w1p + i));
    __m512i z1 = _mm512_load_si512((const void *)(w1p + i + 32));
    acc2 = _mm512_add_epi32(acc2,
                            _mm512_madd_epi16(_mm512_mullo_epi16(u0, z0), u0));
    acc3 = _mm512_add_epi32(acc3,
                            _mm512_madd_epi16(_mm512_mullo_epi16(u1, z1), u1));
  }
  sum = _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(acc0, acc1),
                                                 _mm512_add_epi32(acc2, acc3)));
#elif defined(__AVX2__)
  const __m256i zero = _mm256_setzero_si256();
  const __m256i qa = _mm256_set1_epi16(QA);
  __m256i acc = zero;

  for (int k = 0; k < 2; k++) {
    const int16_t *a = side[k], *w = OUT_W + (ptrdiff_t)k * HL;
    for (int i = 0; i < HL; i += 16) {
      __m256i v = _mm256_load_si256((const __m256i *)(a + i));
      __m256i ww = _mm256_loadu_si256((const __m256i *)(w + i));
      v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
      acc = _mm256_add_epi32(acc,
                             _mm256_madd_epi16(_mm256_mullo_epi16(v, ww), v));
    }
  }
  int32_t tmp[8];
  _mm256_storeu_si256((__m256i *)tmp, acc);
  for (int j = 0; j < 8; j++)
    sum += tmp[j];
#elif defined(__aarch64__) || defined(__ARM_NEON)
  /*
   * SCReLU output layer. Keep each four-lane accumulator separate so the
   * signed 32-bit partial sums stay within range before widening to int64_t.
   */
  const int16x8_t zero = vdupq_n_s16(0);
  const int16x8_t qa = vdupq_n_s16(QA);
  for (int k = 0; k < 2; k++) {
    const int16_t *a = side[k], *w = OUT_W + (ptrdiff_t)k * HL;
    int32x4_t acc_lo = vdupq_n_s32(0);
    int32x4_t acc_hi = vdupq_n_s32(0);
    for (int i = 0; i < HL; i += 8) {
      int16x8_t v = vld1q_s16(a + i);
      int16x8_t ww = vld1q_s16(w + i);
      v = vmaxq_s16(v, zero);
      v = vminq_s16(v, qa);
      int16x8_t vw = vmulq_s16(v, ww);
      acc_lo = vmlal_s16(acc_lo, vget_low_s16(vw), vget_low_s16(v));
      acc_hi = vmlal_s16(acc_hi, vget_high_s16(vw), vget_high_s16(v));
    }
    int32x4_t pair_sum = vaddq_s32(acc_lo, acc_hi);
    int32_t lanes[4];
    vst1q_s32(lanes, pair_sum);
    sum += (int64_t)lanes[0] + (int64_t)lanes[1] +
           (int64_t)lanes[2] + (int64_t)lanes[3];
  }
#else
  for (int k = 0; k < 2; k++) {
    const int16_t *a = side[k], *w = OUT_W + k * HL;
    for (int i = 0; i < HL; i++) {
      int v = a[i] < 0 ? 0 : (a[i] > QA ? QA : a[i]);
      sum += (int64_t)(v * w[i]) * v;
    }
  }
#endif

  // SCReLU → centipawns
  int64_t out = (sum / QA + OUT_B) * SCALE / ((int64_t)QA * QB);
  if (nd->h.hm > 0)
    out = out * (200 - nd->h.hm) / 200;
  if (out > EVAL_MAX)
    out = EVAL_MAX;
  if (out < -EVAL_MAX)
    out = -EVAL_MAX;
  return (int)out;
}

static Bb slide_atk(Bb occ, int sq, int kind) {
  Bb m = LINE_MSK[kind][sq];
  Bb f = occ & m;
  Bb r = __builtin_bswap64(f);
  f -= BIT(sq);
  r -= __builtin_bswap64(BIT(sq));
  f ^= __builtin_bswap64(r);
  return f & m;
}

static Bb rook_slow(int sq, Bb occ) {
  return slide_atk(occ, sq, 0) |
         ((Bb)RANK_TAB[sq & 7][(occ >> ((sq & 56) + 1)) & 63] << (sq & 56));
}

static Bb bish_slow(int sq, Bb occ) {
  return slide_atk(occ, sq, 1) | slide_atk(occ, sq, 2);
}

#ifdef __BMI2__
static Bb B_MSK[64], R_MSK[64], B_ATK[64][512], R_ATK[64][4096];

static void init_pext(void) {
  for (int s = 0; s < 64; s++) {
    int f = s & 7, r = s >> 3;
    Bb bm = 0, rm = 0;
    for (int t = 0; t < 64; t++) {
      int tf = t & 7, tr = t >> 3;
      if (t == s)
        continue;
      if ((tf - tr == f - r || tf + tr == f + r) && tf > 0 && tf < 7 &&
          tr > 0 && tr < 7)
        bm |= BIT(t);
      if (tf == f && tr > 0 && tr < 7)
        rm |= BIT(t);
      if (tr == r && tf > 0 && tf < 7)
        rm |= BIT(t);
    }
    B_MSK[s] = bm;
    R_MSK[s] = rm;

    Bb sub = 0;
    do {
      B_ATK[s][_pext_u64(sub, bm)] = bish_slow(s, sub);
      sub = (sub - bm) & bm;
    } while (sub);

    sub = 0;
    do {
      R_ATK[s][_pext_u64(sub, rm)] = rook_slow(s, sub);
      sub = (sub - rm) & rm;
    } while (sub);
  }
}

static inline Bb bish_atk(int sq, Bb occ) {
  return B_ATK[sq][_pext_u64(occ, B_MSK[sq])];
}
static inline Bb rook_atk(int sq, Bb occ) {
  return R_ATK[sq][_pext_u64(occ, R_MSK[sq])];
}
#else
#define bish_atk bish_slow
#define rook_atk rook_slow
#endif

static inline Bb atk_to(const Head *h, int sq, Bb occ) {
  return (N_ATK[sq] & h->pt[N]) | (K_ATK[sq] & h->pt[K]) |
         (P_ATK[BLACK][sq] & h->pt[P] & h->occ[WHITE]) |
         (P_ATK[WHITE][sq] & h->pt[P] & h->occ[BLACK]) |
         (bish_atk(sq, occ) & (h->pt[B] | h->pt[Q])) |
         (rook_atk(sq, occ) & (h->pt[R] | h->pt[Q]));
}

static inline int is_att(const Head *h, int sq, int by) {
  Bb occ = h->occ[0] | h->occ[1];
  Bb m = h->occ[by];
  return (N_ATK[sq] & h->pt[N] & m) || (K_ATK[sq] & h->pt[K] & m) ||
         (P_ATK[by ^ 1][sq] & h->pt[P] & m) ||
         (bish_atk(sq, occ) & (h->pt[B] | h->pt[Q]) & m) ||
         (rook_atk(sq, occ) & (h->pt[R] | h->pt[Q]) & m);
}

static inline uint64_t xorshift64(uint64_t *s) {
  uint64_t x = *s;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *s = x;
  return x;
}

static void init_zobrist(void) {
  uint64_t seed = 0x9E3779B97F4A7C15ULL;
  for (int c = 0; c < 2; c++) {
    for (int p = 0; p < 6; p++) {
      for (int i = 0; i < 64; i++) {
        Z_PC[c][p][i] = xorshift64(&seed);
        Z_NP[c][p][i] = xorshift64(&seed);
      }
    }
    for (int i = 0; i < 64; i++)
      Z_PAWN[c][i] = xorshift64(&seed);
  }
  for (int i = 1; i < 64; i++)
    Z_EP[i] = xorshift64(&seed);
  for (int i = 1; i < 16; i++)
    Z_CS[i] = xorshift64(&seed);
  Z_STM = xorshift64(&seed);
}

static void init_tables(void) {
  init_zobrist();

  static const int nd[8][2] = {{1, 2},  {2, 1},  {-1, 2},  {-2, 1},
                               {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
  for (int i = 0; i < 64; i++) {
    int f = i & 7, r = i >> 3;
    for (int k = 0; k < 8; k++) {
      int rr = r + nd[k][0], ff = f + nd[k][1];
      if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8)
        N_ATK[i] |= BIT(rr * 8 + ff);
    }
    for (int j = -1; j <= 1; j++) {
      for (int k = -1; k <= 1; k++) {
        int rr = r + j, ff = f + k;
        if ((j || k) && rr >= 0 && rr < 8 && ff >= 0 && ff < 8)
          K_ATK[i] |= BIT(rr * 8 + ff);
      }
    }
    for (int k = -1; k <= 1; k += 2) {
      if (f + k < 0 || f + k >= 8)
        continue;
      if (r < 7)
        P_ATK[WHITE][i] |= BIT((r + 1) * 8 + f + k);
      if (r > 0)
        P_ATK[BLACK][i] |= BIT((r - 1) * 8 + f + k);
    }
    for (int j = 0; j < 64; j++) {
      if (j == i)
        continue;
      int rr = j >> 3, ff = j & 7;
      if (ff == f)
        LINE_MSK[0][i] |= BIT(j);
      if (rr - ff == r - f)
        LINE_MSK[1][i] |= BIT(j);
      if (rr + ff == r + f)
        LINE_MSK[2][i] |= BIT(j);
    }
  }

  for (int f = 0; f < 8; f++) {
    for (int i = 0; i < 64; i++) {
      int o = i << 1, a = 0;
      for (int k = f + 1; k < 8; k++) {
        a |= 1 << k;
        if (o & (1 << k))
          break;
      }
      for (int k = f - 1; k >= 0; k--) {
        a |= 1 << k;
        if (o & (1 << k))
          break;
      }
      RANK_TAB[f][i] = (uint8_t)a;
    }
  }

  memset(CASTLE_MSK, 15, 64);
  CASTLE_MSK[0] = 13;
  CASTLE_MSK[7] = 14;
  CASTLE_MSK[4] = 12;
  CASTLE_MSK[56] = 7;
  CASTLE_MSK[63] = 11;
  CASTLE_MSK[60] = 3;

  // LMR table (×1024)
  for (int i = 1; i < 64; i++) {
    for (int j = 1; j < 64; j++)
      LMR_TAB[i][j] = (int)(1024.0 * (0.75 + log(i) * log(j) / 2.15));
  }

#ifdef __BMI2__
  init_pext();
#endif
  load_net();
}

static inline void put_init(Node *nd, int col, int pt, int sq) {
  assert(sq >= 0 && sq < 64);
  nd->h.pt[pt] |= BIT(sq);
  nd->h.occ[col] |= BIT(sq);
  nd->h.sq[sq] = (uint8_t)pt;
  nd->h.key ^= Z_PC[col][pt][sq];
  if (pt == P) {
    nd->h.pk ^= Z_PAWN[col][sq];
  } else {
    nd->h.npk[col] ^= Z_NP[col][pt][sq];
    nd->h.npm[col] += PIECE_VAL[pt];
  }
  acc_add_full(nd, col, pt, sq);
}

static inline int make_move(const Node *b, Node *nb, Move mv) {
  int na = 0, ns = 0;
  Head *h = &nb->h;
  *h = b->h;

  int from = FROM(mv), to = TO(mv), pr = PROMO(mv);
  int stm = h->stm, ntm = stm ^ 1;
  int pt = h->sq[from], cap = h->sq[to], old_ep = h->ep_sq;

#define ADD_FEAT(c, p, s)                                                      \
  do {                                                                         \
    nb->af[0][na] = (uint16_t)feat_idx(0, c, p, s);                            \
    nb->af[1][na] = (uint16_t)feat_idx(1, c, p, s);                            \
    na++;                                                                      \
  } while (0)

#define SUB_FEAT(c, p, s)                                                      \
  do {                                                                         \
    nb->sf[0][ns] = (uint16_t)feat_idx(0, c, p, s);                            \
    nb->sf[1][ns] = (uint16_t)feat_idx(1, c, p, s);                            \
    ns++;                                                                      \
  } while (0)

#define DEL_PC(c, p, s)                                                        \
  do {                                                                         \
    h->pt[(p)] &= ~BIT(s);                                                     \
    h->occ[(c)] &= ~BIT(s);                                                    \
    h->sq[(s)] = EMPTY;                                                        \
    h->key ^= Z_PC[(c)][(p)][(s)];                                             \
    if ((p) == P)                                                              \
      h->pk ^= Z_PAWN[(c)][(s)];                                               \
    else {                                                                     \
      h->npk[(c)] ^= Z_NP[(c)][(p)][(s)];                                      \
      h->npm[(c)] -= PIECE_VAL[(p)];                                           \
    }                                                                          \
    SUB_FEAT(c, p, s);                                                         \
  } while (0)

#define PUT_PC(c, p, s)                                                        \
  do {                                                                         \
    h->pt[(p)] |= BIT(s);                                                      \
    h->occ[(c)] |= BIT(s);                                                     \
    h->sq[(s)] = (uint8_t)(p);                                                 \
    h->key ^= Z_PC[(c)][(p)][(s)];                                             \
    if ((p) == P)                                                              \
      h->pk ^= Z_PAWN[(c)][(s)];                                               \
    else {                                                                     \
      h->npk[(c)] ^= Z_NP[(c)][(p)][(s)];                                      \
      h->npm[(c)] += PIECE_VAL[(p)];                                           \
    }                                                                          \
    ADD_FEAT(c, p, s);                                                         \
  } while (0)

  h->key ^= Z_EP[old_ep] ^ Z_CS[h->cs];
  h->ep_sq = 0;
  h->hm++;

  if (cap < EMPTY) {
    DEL_PC(ntm, cap, to);
    h->hm = 0;
  }

  DEL_PC(stm, pt, from);
  if (pt == P) {
    h->hm = 0;
    if (to == old_ep && old_ep && (from & 7) != (to & 7))
      DEL_PC(ntm, P, to ^ 8);
    else if (to - from == 16 || from - to == 16)
      h->ep_sq = (from + to) >> 1;
    PUT_PC(stm, pr ? pr : P, to);
  } else {
    PUT_PC(stm, pt, to);
  }

  if (pt == K && (to - from == 2 || from - to == 2)) {
    int rf = to > from ? to + 1 : to - 2;
    int rt = to > from ? to - 1 : to + 1;
    DEL_PC(stm, R, rf);
    PUT_PC(stm, R, rt);
  }

  h->cs &= CASTLE_MSK[from] & CASTLE_MSK[to];
  h->key ^= Z_EP[h->ep_sq] ^ Z_CS[h->cs] ^ Z_STM;
  h->stm = ntm;

#undef ADD_FEAT
#undef SUB_FEAT
#undef DEL_PC
#undef PUT_PC

  if (is_att(h, LSB(h->pt[K] & h->occ[stm]), ntm))
    return 0;

  nb->na = na;
  nb->ns = ns;
  nb->acc_ok = 0;
  return 1;
}

static const char *START_FEN =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static void set_fen(Node *nd, const char *s) {
  memset(nd, 0, sizeof *nd);
  memset(nd->h.sq, EMPTY, 64);
  memcpy(nd->acc[0], FT_B, sizeof nd->acc[0]);
  memcpy(nd->acc[1], FT_B, sizeof nd->acc[1]);

  int r = 7, f = 0;
  for (; *s && *s != ' '; s++) {
    if (*s == '/') {
      r--;
      f = 0;
      continue;
    }
    if (*s >= '1' && *s <= '8') {
      f += *s - '0';
      continue;
    }
    const char *pp = strchr(PIECES, *s | 32);
    if (pp && r >= 0 && r < 8 && f >= 0 && f < 8)
      put_init(nd, *s < 'a' ? WHITE : BLACK, (int)(pp - PIECES), r * 8 + f);
    f++;
  }

  while (*s == ' ')
    s++;
  if (*s) {
    nd->h.stm = (*s == 'b');
    s++;
  }

  while (*s == ' ')
    s++;
  for (; *s && *s != ' '; s++)
    nd->h.cs |= *s == 'K'   ? 1
                : *s == 'Q' ? 2
                : *s == 'k' ? 4
                : *s == 'q' ? 8
                            : 0;

  while (*s == ' ')
    s++;
  if (*s && *s != '-') {
    if (s[0] >= 'a' && s[0] <= 'h' && s[1] >= '1' && s[1] <= '8')
      nd->h.ep_sq = (s[1] - '1') * 8 + (s[0] - 'a');
    while (*s && *s != ' ')
      s++;
  } else if (*s == '-') {
    s++;
  }

  while (*s == ' ')
    s++;
  if (*s) {
    int hm = (int)strtol(s, NULL, 10);
    nd->h.hm = hm < 0 ? 0 : hm;
  }

  nd->h.key ^= Z_CS[nd->h.cs] ^ Z_EP[nd->h.ep_sq] ^ (nd->h.stm ? Z_STM : 0);
  nd->acc_ok = 1;
}

static int gen_pawn_moves(const Head *h, Move *list, int mode, int n) {
  int stm = h->stm, ntm = stm ^ 1;
  Bb occ = h->occ[0] | h->occ[1], op = h->occ[ntm];
  Bb pawns = h->pt[P] & h->occ[stm];
  int up = stm ? -8 : 8;

  while (pawns) {
    int from = LSB(pawns);
    pawns &= pawns - 1;
    int r = from >> 3;
    int on_7th = stm ? (r == 1) : (r == 6);
    int on_start = stm ? (r == 6) : (r == 1);
    int to = from + up;

    if (to >= 0 && to < 64 && !(occ & BIT(to))) {
      if (on_7th) {
        if (mode != 2)
          list[n++] = MK_MV(from, to, Q);
        if (mode != 1) {
          list[n++] = MK_MV(from, to, N);
          list[n++] = MK_MV(from, to, B);
          list[n++] = MK_MV(from, to, R);
        }
      } else if (mode != 1) {
        list[n++] = MK_MV(from, to, 0);
        if (on_start && !(occ & BIT(to + up)))
          list[n++] = MK_MV(from, to + up, 0);
      }
    }

    if (mode == 2)
      continue;
    Bb caps = P_ATK[stm][from] & (op | (h->ep_sq ? BIT(h->ep_sq) : 0));
    while (caps) {
      to = LSB(caps);
      caps &= caps - 1;
      if (!on_7th) {
        list[n++] = MK_MV(from, to, 0);
        continue;
      }
      list[n++] = MK_MV(from, to, Q);
      if (mode == 0) {
        list[n++] = MK_MV(from, to, N);
        list[n++] = MK_MV(from, to, B);
        list[n++] = MK_MV(from, to, R);
      }
    }
  }
  return n;
}

// gen mode: 0=all, 1=caps+Q, 2=quiets+under
static int gen_mode(const Head *h, Move *list, int mode) {
  int n = gen_pawn_moves(h, list, mode, 0);
  int stm = h->stm, ntm = stm ^ 1;
  Bb occ = h->occ[0] | h->occ[1], mi = h->occ[stm], op = h->occ[ntm];
  Bb tg = mode == 1 ? op : (mode == 2 ? ~occ : ~mi);

  for (int pt = N; pt <= Q; pt++) {
    Bb x = h->pt[pt] & mi;
    while (x) {
      int from = LSB(x);
      x &= x - 1;
      Bb atk = pt == N   ? N_ATK[from]
               : pt == B ? bish_atk(from, occ)
               : pt == R ? rook_atk(from, occ)
                         : (bish_atk(from, occ) | rook_atk(from, occ));
      atk &= tg;
      while (atk) {
        int to = LSB(atk);
        atk &= atk - 1;
        list[n++] = MK_MV(from, to, 0);
      }
    }
  }

  int ksq = LSB(h->pt[K] & mi);
  Bb katks = K_ATK[ksq] & tg;
  while (katks) {
    int to = LSB(katks);
    katks &= katks - 1;
    list[n++] = MK_MV(ksq, to, 0);
  }

  if (mode != 1) {
    int c = h->cs >> (stm * 2), hh = stm * 56;
    if ((c & 1) && !(occ & (0x60ULL << hh)) && !is_att(h, 4 + hh, ntm) &&
        !is_att(h, 5 + hh, ntm))
      list[n++] = MK_MV(4 + hh, 6 + hh, 0);
    if ((c & 2) && !(occ & (0x0EULL << hh)) && !is_att(h, 4 + hh, ntm) &&
        !is_att(h, 3 + hh, ntm))
      list[n++] = MK_MV(4 + hh, 2 + hh, 0);
  }
  return n;
}

static inline int gen_moves(const Head *h, Move *list, int qs) {
  return gen_mode(h, list, qs ? 1 : 0);
}

static int see(const Head *h, Move mv) {
  int from = FROM(mv), to = TO(mv), pr = PROMO(mv);
  int pt = h->sq[from], stm = h->stm;
  int gain[34], d = 0;
  Bb occ = h->occ[0] | h->occ[1], fb = BIT(from);

  gain[0] = PIECE_VAL[h->sq[to]];
  if (pt == P && to == h->ep_sq && h->ep_sq && h->sq[to] == EMPTY) {
    gain[0] = 100;
    occ ^= BIT(to ^ 8);
  }
  if (pr >= N && pr <= Q) {
    gain[0] += PIECE_VAL[pr] - 100;
    pt = pr; // use promo piece for recapture
  }

  for (;;) {
    if (++d >= 33)
      break;
    gain[d] = PIECE_VAL[pt] - gain[d - 1];
    if (-gain[d - 1] < 0 && gain[d] < 0)
      break;

    occ ^= fb;
    stm ^= 1;
    Bb s = atk_to(h, to, occ) & occ & h->occ[stm];
    if (!s)
      break;

    for (pt = 0; pt < 6 && !(s & h->pt[pt]); pt++) {
    }
    if (pt >= 6)
      break;
    fb = s & h->pt[pt];
    fb = fb & (0ULL - fb);
  }

  while (--d)
    gain[d - 1] = -(-gain[d - 1] > gain[d] ? -gain[d - 1] : gain[d]);
  return gain[0];
}

static int64_t now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000LL + (int64_t)(t.tv_nsec / 1000000L);
}

static inline void check_time(Thread *th) {
  atomic_store_explicit(&th->nodes, th->local_nodes, memory_order_relaxed);
  if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
    return;

  int64_t nlim = atomic_load_explicit(&g_node_lim, memory_order_relaxed);
  if (nlim && th->local_nodes >= nlim && th->tid == 0) {
    atomic_store_explicit(&stop_flag, 1, memory_order_relaxed);
    return;
  }

  if (atomic_load_explicit(&is_ponder, memory_order_relaxed))
    return;
  int64_t t0 = atomic_load_explicit(&g_t0_ms, memory_order_relaxed);
  int64_t hard = atomic_load_explicit(&g_hard_ms, memory_order_relaxed);
  if (now_ms() - t0 >= hard)
    atomic_store_explicit(&stop_flag, 1, memory_order_relaxed);
}

static inline int is_cap_mv(const Head *h, Move mv) {
  return h->sq[TO(mv)] < EMPTY ||
         (h->sq[FROM(mv)] == P && TO(mv) == h->ep_sq && h->ep_sq);
}

static inline int is_pseudo_legal(const Head *h, Move mv) {
  if (!mv)
    return 0;
  int from = FROM(mv), to = TO(mv), pr = PROMO(mv);
  int stm = h->stm, ntm = stm ^ 1, pt = h->sq[from];

  if (pt == EMPTY || !(h->occ[stm] & BIT(from)))
    return 0;
  if (h->occ[stm] & BIT(to))
    return 0;
  if (pr && (pt != P || pr < N || pr > Q))
    return 0;

  Bb occ = h->occ[0] | h->occ[1];
  if (pt == P) {
    int r = from >> 3, up = stm ? -8 : 8;
    int on_7th = stm ? (r == 1) : (r == 6);
    if (on_7th != (pr != 0))
      return 0;
    if (to == from + up && !(occ & BIT(to)))
      return 1;
    if (to == from + 2 * up && (stm ? (r == 6) : (r == 1)) &&
        !(occ & (BIT(from + up) | BIT(to))))
      return 1;
    return (P_ATK[stm][from] & BIT(to)) &&
           ((h->occ[ntm] & BIT(to)) || (h->ep_sq && to == h->ep_sq));
  }

  if (pt == N)
    return (N_ATK[from] & BIT(to)) != 0;
  if (pt == B)
    return (bish_atk(from, occ) & BIT(to)) != 0;
  if (pt == R)
    return (rook_atk(from, occ) & BIT(to)) != 0;
  if (pt == Q)
    return ((bish_atk(from, occ) | rook_atk(from, occ)) & BIT(to)) != 0;
  if (K_ATK[from] & BIT(to))
    return 1;

  if (to - from == 2 || from - to == 2) {
    int c = h->cs >> (stm * 2), hh = stm * 56;
    if (from != 4 + hh)
      return 0;
    if (to == 6 + hh)
      return (c & 1) && !(occ & (0x60ULL << hh)) && !is_att(h, 4 + hh, ntm) &&
             !is_att(h, 5 + hh, ntm);
    if (to == 2 + hh)
      return (c & 2) && !(occ & (0x0EULL << hh)) && !is_att(h, 4 + hh, ntm) &&
             !is_att(h, 3 + hh, ntm);
  }
  return 0;
}

static inline int adjust_eval(const Thread *th, const Head *h, int raw,
                              int ply) {
  int stm = h->stm;
  int c = th->ch_p[stm][h->pk & 16383] * 2 +
          th->ch_n[stm][0][h->npk[0] & 16383] +
          th->ch_n[stm][1][h->npk[1] & 16383] +
          th->ch_m[stm][(h->npm[stm] >> 8) & 63][(h->npm[stm ^ 1] >> 8) & 63];
  if (ply >= 1 && th->mpc[ply - 1][0] < 6)
    c += th->ch_c[stm][th->mpc[ply - 1][0]][th->mpc[ply - 1][1]];

  int e = raw + c / 512;
  if (e > 10000)
    e = 10000;
  if (e < -10000)
    e = -10000;
  return e;
}

static inline void upd_hist(int *h, int g) {
  *h += g - *h * (g < 0 ? -g : g) / 16384;
}

static inline void upd_hist16(int16_t *h, int g) {
  int v = *h;
  v += g - v * (g < 0 ? -g : g) / 16384;
  *h = (int16_t)v;
}

static int cont_hist(const Thread *th, const Head *h, int ply, int from,
                     int to) {
  int stm = h->stm, ntm = stm ^ 1, pt = h->sq[from];
  int s = th->hist[stm][from][to] + th->ph[stm][h->pk & 511][pt][to] / 2;
  if (ply >= 1 && th->mpc[ply - 1][0] < 6)
    s += th->ch1[ntm][th->mpc[ply - 1][0]][th->mpc[ply - 1][1]][pt][to];
  if (ply >= 2 && th->mpc[ply - 2][0] < 6)
    s += th->ch2[stm][th->mpc[ply - 2][0]][th->mpc[ply - 2][1]][pt][to];
  if (ply >= 4 && th->mpc[ply - 4][0] < 6)
    s += th->ch4[stm][th->mpc[ply - 4][0]][th->mpc[ply - 4][1]][pt][to] / 2;
  return s;
}

static void score_moves(const Thread *th, const Head *h, MovePicker *mp,
                        int save_see) {
  int stm = h->stm, ntm = stm ^ 1, ply = mp->ply;
  int pp1 = ply >= 1 ? th->mpc[ply - 1][0] : 6;
  int pt1 = ply >= 1 ? th->mpc[ply - 1][1] : 0;

  for (int i = 0; i < mp->cnt; i++) {
    Move mv = mp->list[i];
    int from = FROM(mv), to = TO(mv), pt = h->sq[from], vic = h->sq[to],
        pr = PROMO(mv);
    int cap = vic < EMPTY || (pt == P && to == h->ep_sq && h->ep_sq);
    if (save_see)
      mp->see_cache[i] = NONE_EVAL;

    if (mv == mp->tt_mv) {
      mp->sc[i] = 100000000;
    } else if (cap) {
      int vv = vic < EMPTY ? PIECE_VAL[vic] : 100;
      int sv = vv >= PIECE_VAL[pt] ? vv - PIECE_VAL[pt] : see(h, mv);
      if (save_see && vv < PIECE_VAL[pt])
        mp->see_cache[i] = (int16_t)sv;
      int s = (sv >= 0 ? 2000000 : -1000000) + vv * 32 - pt;
      s += th->caph[pt][to][vic < EMPTY ? vic : P];
      if (pr == Q)
        s += 200000;
      else if (pr)
        s = -3000000;
      mp->sc[i] = s;
    } else if (pr) {
      mp->sc[i] = pr == Q ? 2100000 : -3000000;
    } else if (mv == th->killers[ply][0]) {
      mp->sc[i] = 1500000;
    } else if (mv == th->killers[ply][1]) {
      mp->sc[i] = 1400000;
    } else if (pp1 < 6 && mv == th->cm[ntm][pp1][pt1]) {
      mp->sc[i] = 1300000;
    } else {
      mp->sc[i] = cont_hist(th, h, ply, from, to);
    }
  }
}

static inline void mp_swap_best(MovePicker *mp, int i, int use_see) {
  int j = i;
  for (int k = i + 1; k < mp->cnt; k++) {
    if (mp->sc[k] > mp->sc[j])
      j = k;
  }
  Move tm = mp->list[j];
  mp->list[j] = mp->list[i];
  mp->list[i] = tm;
  int ts = mp->sc[j];
  mp->sc[j] = mp->sc[i];
  mp->sc[i] = ts;
  if (use_see) {
    int16_t sv = mp->see_cache[j];
    mp->see_cache[j] = mp->see_cache[i];
    mp->see_cache[i] = sv;
  }
}

static inline void mp_init(MovePicker *mp, Move tt_mv, Move excl, int ply,
                           int max_stage) {
  mp->tt_mv = tt_mv;
  mp->excl = excl;
  mp->stage = 0;
  mp->max_stage = max_stage;
  mp->cnt = 0;
  mp->idx = 0;
  mp->ply = ply;
}

static Move mp_next(MovePicker *mp, const Thread *th, const Head *h,
                    int *sc_out, int16_t *see_out) {
  for (;;) {
    if (mp->stage == 0) {
      mp->stage = 1;
      if (!mp->tt_mv || mp->tt_mv == mp->excl)
        continue;
      *sc_out = 100000000;
      *see_out = NONE_EVAL;
      return mp->tt_mv;
    }

    if (mp->idx >= mp->cnt) {
      if (mp->stage > mp->max_stage)
        return 0;
      mp->cnt = gen_mode(h, mp->list, mp->stage);
      Move saved_tt = mp->tt_mv;
      mp->tt_mv = 0;
      score_moves(th, h, mp, mp->stage == 1);
      mp->tt_mv = saved_tt;
      mp->idx = 0;
      mp->stage++;
      continue;
    }

    int use_see = (mp->stage == 2);
    mp_swap_best(mp, mp->idx, use_see);
    int i = mp->idx++;
    Move mv = mp->list[i];
    if (mv == mp->tt_mv || mv == mp->excl)
      continue;
    *sc_out = mp->sc[i];
    *see_out = use_see ? mp->see_cache[i] : (int16_t)NONE_EVAL;
    return mv;
  }
}

static inline int tt_probe(uint64_t key, TTInfo *ti) {
  TTEntry *bucket = &tt[key & tt_mask & ~3ULL];
  for (int i = 0; i < 4; i++) {
    uint64_t d = atomic_load_explicit(&bucket[i].d, memory_order_relaxed);
    uint64_t k = atomic_load_explicit(&bucket[i].k, memory_order_relaxed);
    if ((k ^ d) == key) {
      unpack_te(d, ti);
      return 1;
    }
  }
  return 0;
}

static inline void tt_store(uint64_t key, TTInfo ti, int ply) {
  if (ti.score > MATE - MAX_PLY)
    ti.score += ply;
  else if (ti.score < -MATE + MAX_PLY)
    ti.score -= ply;

  ti.age = atomic_load_explicit(&tt_age, memory_order_relaxed);
  TTEntry *bucket = &tt[key & tt_mask & ~3ULL];
  int rep = 0, best_val = 1000000;

  for (int i = 0; i < 4; i++) {
    uint64_t d = atomic_load_explicit(&bucket[i].d, memory_order_relaxed);
    uint64_t k = atomic_load_explicit(&bucket[i].k, memory_order_relaxed);
    if ((k ^ d) == key) {
      TTInfo old;
      unpack_te(d, &old);
      if (!ti.mv)
        ti.mv = old.mv;
      if (ti.eval == NONE_EVAL)
        ti.eval = old.eval;
      if (ti.flag != TT_EXACT && ti.depth + 2 < old.depth && old.age == ti.age)
        return;
      rep = i;
      break;
    }
    if (k == 0 && d == 0) {
      rep = i;
      break;
    }
    int oa = (int)((d >> 58) & 31ULL);
    int od = (int)(int8_t)(uint8_t)((d >> 48) & 0xFFULL);
    int val = od - 4 * ((ti.age - oa) & 31);
    if (val < best_val) {
      best_val = val;
      rep = i;
    }
  }

  uint64_t nd = pack_te(&ti);
  atomic_store_explicit(&bucket[rep].d, nd, memory_order_relaxed);
  atomic_store_explicit(&bucket[rep].k, key ^ nd, memory_order_relaxed);
}

static int tt_hashfull(void) {
  int used = 0;
  int lim = (tt_mask + 1) < 4000 ? (int)(tt_mask + 1) : 4000;
  for (int i = 0; i < lim; i++) {
    uint64_t k = atomic_load_explicit(&tt[i].k, memory_order_relaxed);
    uint64_t d = atomic_load_explicit(&tt[i].d, memory_order_relaxed);
    if (k || d)
      used++;
  }
  return (int)((int64_t)used * 1000 / (lim ? lim : 1));
}

static void upd_quiet_entry(Thread *th, const Head *h, int ply, Move mv,
                            int g) {
  int stm = h->stm, ntm = stm ^ 1;
  int from = FROM(mv), to = TO(mv), pc = h->sq[from];
  upd_hist(&th->hist[stm][from][to], g);
  upd_hist16(&th->ph[stm][h->pk & 511][pc][to], g);
  if (ply >= 1 && th->mpc[ply - 1][0] < 6)
    upd_hist16(&th->ch1[ntm][th->mpc[ply - 1][0]][th->mpc[ply - 1][1]][pc][to],
               g);
  if (ply >= 2 && th->mpc[ply - 2][0] < 6)
    upd_hist16(&th->ch2[stm][th->mpc[ply - 2][0]][th->mpc[ply - 2][1]][pc][to],
               g);
  if (ply >= 4 && th->mpc[ply - 4][0] < 6)
    upd_hist16(&th->ch4[stm][th->mpc[ply - 4][0]][th->mpc[ply - 4][1]][pc][to],
               g);
}

static void upd_corr_hist(Thread *th, const Head *h, int ply, int depth,
                          int diff) {
  int stm = h->stm, ntm = stm ^ 1;
  if (diff > 300)
    diff = 300;
  if (diff < -300)
    diff = -300;
  int g = diff * (depth + 1 > 16 ? 16 : depth + 1);

  upd_hist16(&th->ch_p[stm][h->pk & 16383], g);
  upd_hist16(&th->ch_n[stm][0][h->npk[0] & 16383], g);
  upd_hist16(&th->ch_n[stm][1][h->npk[1] & 16383], g);
  upd_hist16(&th->ch_m[stm][(h->npm[stm] >> 8) & 63][(h->npm[ntm] >> 8) & 63],
             g);
  if (ply >= 1 && th->mpc[ply - 1][0] < 6)
    upd_hist16(&th->ch_c[stm][th->mpc[ply - 1][0]][th->mpc[ply - 1][1]], g);
}

static int is_root_excluded(const Thread *th, Move mv) {
  for (int i = 0; i < th->n_root_excl; i++) {
    if (th->root_excl[i] == mv)
      return 1;
  }
  return 0;
}

static int is_draw(const Thread *th, const Head *h, int ply) {
  if (h->hm >= 100)
    return 1;
  for (int i = ply + th->r0 - 2; i >= 0 && i >= ply + th->r0 - h->hm; i -= 2) {
    if (th->hk[i] == h->key)
      return 1;
  }
  return !(h->pt[P] | h->pt[R] | h->pt[Q]) && POP(h->pt[N] | h->pt[B]) < 2;
}

static int qsearch(Thread *th, int ply, int alpha, int beta) {
  Node *nd = &th->stk[ply];
  Head *h = &nd->h;

  if (ply > th->seldepth)
    th->seldepth = ply;
  if (!(++th->local_nodes & 2047))
    check_time(th);
  if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
    return 0;
  if (ply >= MAX_PLY)
    return adjust_eval(th, h, eval_ply(th, ply), ply);

  TTInfo tti = {0, NONE_EVAL, 0, -1, 0, 0, 0};
  int tt_hit = tt_probe(h->key, &tti);
  if (tt_hit && tti.mv && !is_pseudo_legal(h, tti.mv))
    tti.mv = 0;

  int in_chk = is_att(h, LSB(h->pt[K] & h->occ[h->stm]), h->stm ^ 1);
  int oa = alpha, best = -INF, stand_pat = 0;
  int raw = tt_hit ? tti.eval : NONE_EVAL;

  if (tt_hit) {
    if (tti.score > MATE - MAX_PLY)
      tti.score -= ply;
    else if (tti.score < -MATE + MAX_PLY)
      tti.score += ply;
    if (!in_chk && beta - alpha <= 1 &&
        (tti.flag == TT_EXACT || (tti.flag == TT_BETA && tti.score >= beta) ||
         (tti.flag == TT_ALPHA && tti.score <= alpha)))
      return tti.score;
  }

  if (!in_chk) {
    if (raw == NONE_EVAL)
      raw = eval_ply(th, ply);
    best = stand_pat = adjust_eval(th, h, raw, ply);
    if (tt_hit && abs(tti.score) < MATE - MAX_PLY &&
        (tti.flag == TT_EXACT || (tti.flag == TT_BETA && tti.score > best) ||
         (tti.flag == TT_ALPHA && tti.score < best)))
      best = tti.score;
    if (best >= beta)
      return best;
    if (best > alpha)
      alpha = best;
    if (tti.mv && !is_cap_mv(h, tti.mv) && PROMO(tti.mv) != Q)
      tti.mv = 0;
  }

  MovePicker mp;
  mp_init(&mp, tti.mv, 0, ply, in_chk ? 2 : 1);

  int legal = 0, m_sc = 0;
  int16_t m_see = NONE_EVAL;
  Move mv, best_mv = 0;
  while ((mv = mp_next(&mp, th, h, &m_sc, &m_see)) != 0) {
    if (!in_chk) {
      if (m_sc < 0)
        continue;
      int cv = h->sq[TO(mv)] < EMPTY ? PIECE_VAL[h->sq[TO(mv)]] : 100;
      if (!PROMO(mv) && stand_pat + cv + 200 < alpha)
        continue;
    }
    th->mpc[ply][0] = h->sq[FROM(mv)];
    th->mpc[ply][1] = (uint8_t)TO(mv);
    if (!make_move(nd, &th->stk[ply + 1], mv))
      continue;

    __builtin_prefetch(&tt[th->stk[ply + 1].h.key & tt_mask & ~3ULL]);
    legal++;
    int s = -qsearch(th, ply + 1, -beta, -alpha);
    if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
      return 0;
    if (s <= best)
      continue;

    best = s;
    best_mv = mv;
    if (s > alpha) {
      alpha = s;
      if (alpha >= beta)
        break;
    }
  }

  if (in_chk && !legal)
    return -MATE + ply;
  if (!in_chk) {
    TTInfo st = {best,
                 raw,
                 best_mv,
                 0,
                 best >= beta ? TT_BETA : (best > oa ? TT_EXACT : TT_ALPHA),
                 0,
                 tti.ttpv};
    tt_store(h->key, st, ply);
  }
  return best;
}

static int srch(Thread *th, int ply, int depth, int alpha, int beta,
                int null_ok, int cutnode, Move excl) {
  int is_pv = beta - alpha > 1;
  int orig_alpha = alpha;
  Node *nd = &th->stk[ply];
  Head *h = &nd->h;

  assert(alpha < beta);
  if (is_pv)
    th->pv_len[ply] = ply;
  if (ply > th->seldepth)
    th->seldepth = ply;

  if (ply) {
    if (is_draw(th, h, ply))
      return 0;
    if (alpha < -MATE + ply)
      alpha = -MATE + ply;
    if (beta > MATE - ply - 1)
      beta = MATE - ply - 1;
    if (alpha >= beta)
      return alpha;
  }
  if (th->r0 + ply < 2048)
    th->hk[th->r0 + ply] = h->key;
  th->de_cnt[ply] = ply ? th->de_cnt[ply - 1] : 0;

  int in_chk = is_att(h, LSB(h->pt[K] & h->occ[h->stm]), h->stm ^ 1);
  if (in_chk)
    depth++;
  if (depth <= 0)
    return qsearch(th, ply, alpha, beta);
  if (ply >= MAX_PLY - 1)
    return adjust_eval(th, h, eval_ply(th, ply), ply);
  if (!(++th->local_nodes & 2047))
    check_time(th);
  if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
    return 0;

  uint64_t tkey =
      excl ? h->key ^ 0x9E3779B97F4A7C15ULL * ((uint64_t)excl | 0x40000000ULL)
           : h->key;
  TTInfo tti = {0, NONE_EVAL, 0, -1, 0, 0, is_pv};
  int tt_hit = tt_probe(tkey, &tti);
  if (tt_hit && tti.mv && !is_pseudo_legal(h, tti.mv))
    tti.mv = 0;

  int ttpv = is_pv || (tt_hit && tti.ttpv);
  if (tt_hit) {
    if (tti.score > MATE - MAX_PLY)
      tti.score -= ply;
    else if (tti.score < -MATE + MAX_PLY)
      tti.score += ply;
    if (!is_pv && tti.depth >= depth &&
        (tti.flag == TT_EXACT || (tti.flag == TT_BETA && tti.score >= beta) ||
         (tti.flag == TT_ALPHA && tti.score <= alpha)))
      return tti.score;
  }

  int raw = tt_hit ? tti.eval : NONE_EVAL;
  int s_eval = -INF;
  if (!in_chk) {
    if (raw == NONE_EVAL)
      raw = eval_ply(th, ply);
    s_eval = adjust_eval(th, h, raw, ply);
  }
  th->ev[ply] = s_eval;
  int improving =
      ply >= 2 && !in_chk && th->ev[ply - 2] > -INF && s_eval > th->ev[ply - 2];

  // RFP + NMP
  if (!is_pv && !in_chk && ply) {
    if (depth <= 8 && s_eval - 70 * (depth - improving) >= beta &&
        abs(s_eval) < MATE - MAX_PLY)
      return s_eval;

    if (null_ok && ply >= th->min_nmp_ply && depth >= 3 && s_eval >= beta &&
        !excl && (h->occ[h->stm] & ~(h->pt[P] | h->pt[K]))) {
      Node *next = &th->stk[ply + 1];
      next->h = *h;
      next->h.key ^= Z_EP[h->ep_sq] ^ Z_STM;
      next->h.ep_sq = 0;
      next->h.stm ^= 1;
      next->h.hm++;
      next->na = 0;
      next->ns = 0;
      next->acc_ok = 0;
      th->mpc[ply][0] = 6;
      th->mpc[ply][1] = 0;

      int r =
          3 + depth / 3 + ((s_eval - beta) > 600 ? 3 : (s_eval - beta) / 200);
      int s =
          -srch(th, ply + 1, depth - 1 - r, -beta, -beta + 1, 0, !cutnode, 0);
      if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
        return 0;
      if (s >= beta) {
        if (s >= MATE - MAX_PLY)
          s = beta;
        if (depth < 12)
          return s;

        int prev_nmp = th->min_nmp_ply;
        th->min_nmp_ply = ply + (depth - r) * 3 / 4;
        int vs = srch(th, ply, depth - r, beta - 1, beta, 0, 0, 0);
        th->min_nmp_ply = prev_nmp;
        if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
          return 0;
        if (vs >= beta)
          return s;
      }
    }
  }

  // IIR
  if (!tti.mv && depth >= 4 && (!is_pv || depth >= 5))
    depth--;

  MovePicker mp;
  mp_init(&mp, tti.mv, excl, ply, 2);

  Move q[64], qc[64];
  int nq = 0, nqc = 0, played = 0;
  int best = -INF, m_sc = 0;
  int16_t m_see = NONE_EVAL;
  Move mv, best_mv = 0;
  int stm = h->stm, ntm = stm ^ 1;
  int pp1 = ply >= 1 ? th->mpc[ply - 1][0] : 6;
  int pt1 = ply >= 1 ? th->mpc[ply - 1][1] : 0;

  while ((mv = mp_next(&mp, th, h, &m_sc, &m_see)) != 0) {
    if (!ply && th->n_root_excl > 0 && is_root_excluded(th, mv))
      continue;

    int from = FROM(mv), to = TO(mv), pr = PROMO(mv);
    int cap = is_cap_mv(h, mv);
    int quiet = !cap && !pr;

    if (!is_pv && !in_chk && best > -MATE + MAX_PLY && played > 0) {
      if (quiet && depth <= 8 &&
          played >= (3 + depth * depth) / (2 - improving))
        continue;
      if (quiet && depth <= 5 &&
          cont_hist(th, h, ply, from, to) < -2000 * depth)
        continue;
      if (cap && !pr && depth <= 6 && m_sc < 0) {
        int sv = m_see != NONE_EVAL ? m_see : see(h, mv);
        if (sv < -90 * depth)
          continue;
      }
    }

    // singular extension
    int ext = 0;
    if (mv == tti.mv && ply && !excl && depth >= 8 && tti.flag != TT_ALPHA &&
        tti.depth >= depth - 3 && abs(tti.score) < MATE - MAX_PLY) {
      int s_beta = tti.score - 3 * depth;
      if (s_beta > -MATE + MAX_PLY && s_beta < MATE - MAX_PLY) {
        Node tmp;
        if (!make_move(nd, &tmp, tti.mv))
          continue;

        int saved_ev = th->ev[ply];
        int se = srch(th, ply, (depth - 1) >> 1, s_beta - 1, s_beta, 1, cutnode,
                      tti.mv);
        th->ev[ply] = saved_ev;
        if (th->r0 + ply < 2048)
          th->hk[th->r0 + ply] = nd->h.key;
        if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
          return 0;

        if (se < s_beta) {
          ext = 1;
          if (!is_pv && se < s_beta - 20 && ply < 2 * th->rd &&
              th->de_cnt[ply] < 6) {
            ext = 2;
            th->de_cnt[ply]++;
          }
        } else if (s_beta >= beta) {
          return s_beta;
        } else if (tti.score >= beta) {
          ext = -1;
        }
      }
    }

    if (!make_move(nd, &th->stk[ply + 1], mv))
      continue;
    __builtin_prefetch(&tt[th->stk[ply + 1].h.key & tt_mask & ~3ULL]);

    int gives_chk = is_att(
        &th->stk[ply + 1].h,
        LSB(th->stk[ply + 1].h.pt[K] & th->stk[ply + 1].h.occ[ntm]), stm);
    if (!is_pv && !in_chk && best > -MATE + MAX_PLY && played > 0 &&
        !gives_chk && quiet) {
      if (depth <= 6 && s_eval + 120 + 90 * depth <= alpha)
        continue;
      if (depth <= 6 && see(h, mv) < -25 * depth * depth)
        continue;
    }

    int64_t n_before = th->local_nodes;
    played++;
    if (quiet && nq < 64)
      q[nq++] = mv;
    if (cap && nqc < 64)
      qc[nqc++] = mv;
    th->mpc[ply][0] = h->sq[from];
    th->mpc[ply][1] = (uint8_t)to;

    int r = 0;
    if (depth >= 3 && played > 1 && (quiet || (cap && m_sc < 0))) {
      r = LMR_TAB[depth < 64 ? depth : 63][played < 64 ? played : 63] >> 10;
      if (!is_pv)
        r++;
      if (cutnode)
        r++;
      if (ttpv)
        r--;
      if (improving)
        r--;
      if (gives_chk || in_chk)
        r--;

      if (quiet) {
        if (mv == th->killers[ply][0] || mv == th->killers[ply][1] ||
            (pp1 < 6 && mv == th->cm[ntm][pp1][pt1]))
          r--;
        int pc = h->sq[from];
        int hh = th->hist[stm][from][to] + th->ph[stm][h->pk & 511][pc][to] / 4;
        if (pp1 < 6)
          hh += th->ch1[ntm][pp1][pt1][pc][to] / 2;
        if (ply >= 2 && th->mpc[ply - 2][0] < 6)
          hh += th->ch2[stm][th->mpc[ply - 2][0]][th->mpc[ply - 2][1]][pc][to] /
                2;
        if (ply >= 4 && th->mpc[ply - 4][0] < 6)
          hh += th->ch4[stm][th->mpc[ply - 4][0]][th->mpc[ply - 4][1]][pc][to] /
                4;
        int dr = hh / 6144;
        if (dr > 2)
          dr = 2;
        if (dr < -2)
          dr = -2;
        r -= dr;
      }
      if (r > depth - 2)
        r = depth - 2;
      if (r < 0)
        r = 0;
    }

    int s;
    if (played == 1) {
      s = -srch(th, ply + 1, depth - 1 + ext, -beta, -alpha, 1,
                is_pv ? 0 : !cutnode, 0);
    } else {
      s = -srch(th, ply + 1, depth - 1 - r, -alpha - 1, -alpha, 1, !cutnode, 0);
      if (s > alpha && r) {
        int ndep = depth - 1 + (s > best + 40 + 10 * depth ? 1 : 0);
        s = -srch(th, ply + 1, ndep, -alpha - 1, -alpha, 1, !cutnode, 0);
      }
      if (s > alpha && s < beta)
        s = -srch(th, ply + 1, depth - 1, -beta, -alpha, 1, 0, 0);
    }

    if (!ply)
      th->node_tbl[from][to] += th->local_nodes - n_before;
    if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
      return 0;

    if (s <= best)
      continue;
    best = s;
    best_mv = mv;
    if (s <= alpha)
      continue;

    alpha = s;
    if (!ply)
      th->rb = mv;
    if (is_pv) {
      th->pv_tbl[ply][ply] = mv;
      for (int k = ply + 1; k < th->pv_len[ply + 1]; k++)
        th->pv_tbl[ply][k] = th->pv_tbl[ply + 1][k];
      th->pv_len[ply] = th->pv_len[ply + 1];
    }

    if (alpha >= beta) {
      int bonus = 16 * depth * depth + 128 * depth - 128;
      if (bonus > 2000)
        bonus = 2000;
      if (bonus < 0)
        bonus = 0;
      int malus = bonus * 3 / 4;

      if (cap) {
        int vic = h->sq[to];
        upd_hist16(&th->caph[h->sq[from]][to][vic < EMPTY ? vic : P], bonus);
      } else if (!pr) {
        if (th->killers[ply][0] != mv) {
          th->killers[ply][1] = th->killers[ply][0];
          th->killers[ply][0] = mv;
        }
        if (pp1 < 6)
          th->cm[ntm][pp1][pt1] = mv;
        upd_quiet_entry(th, h, ply, mv, bonus);
      }

      for (int i = 0; i < nq; i++) {
        if (q[i] != mv)
          upd_quiet_entry(th, h, ply, q[i], -malus);
      }
      for (int i = 0; i < nqc; i++) {
        if (qc[i] == mv)
          continue;
        int vic = h->sq[TO(qc[i])];
        upd_hist16(
            &th->caph[h->sq[FROM(qc[i])]][TO(qc[i])][vic < EMPTY ? vic : P],
            -malus);
      }
      break;
    }
  }

  if (!played)
    return in_chk ? -MATE + ply : 0;

  if (!excl && !in_chk &&
      (!best_mv || (!is_cap_mv(h, best_mv) && !PROMO(best_mv))) &&
      th->ev[ply] > -INF && abs(best) < MATE - 2 * MAX_PLY) {
    int sev = th->ev[ply];
    if (!((best >= beta && best <= sev) || (best <= orig_alpha && best >= sev)))
      upd_corr_hist(th, h, ply, depth, best - sev);
  }

  if (ply > 0 || th->n_root_excl == 0) {
    TTInfo st = {best,
                 raw,
                 best_mv,
                 depth,
                 best >= beta ? TT_BETA
                              : (best > orig_alpha ? TT_EXACT : TT_ALPHA),
                 0,
                 ttpv};
    tt_store(tkey, st, ply);
  }
  return best;
}

static void set_hash(int64_t mb) {
  if (mb < 1)
    mb = 1;
  if (mb > MAX_HASH_MB)
    mb = MAX_HASH_MB;
  opt_hash = (int)mb;

  uint64_t want =
      (uint64_t)opt_hash * (uint64_t)1024 * (uint64_t)1024 / sizeof(TTEntry);
  size_t n = 4;
  while (n <= want / 2)
    n *= 2;

  size_t bytes = n * sizeof(TTEntry);
  aligned_free_64(tt);
  tt = aligned_alloc_64(bytes);
  if (!tt) {
    fprintf(stderr, "out of memory\n");
    exit(1);
  }
  memset(tt, 0, bytes);
  tt_mask = (uint64_t)(n - 1);
}

static void ensure_threads(int nt) {
  if (nt < 1)
    nt = 1;
  if (nt > MAX_THREADS)
    nt = MAX_THREADS;
  while (n_alloc_threads < nt) {
    size_t th_sz = (sizeof(Thread) + 63u) & ~(size_t)63u;
    Thread *th = aligned_alloc_64(th_sz);
    if (!th) {
      fprintf(stderr, "out of memory\n");
      exit(1);
    }
    memset(th, 0, sizeof(Thread));
    th->tid = n_alloc_threads;
    atomic_init(&th->nodes, 0);
    threads[n_alloc_threads++] = th;
  }
}

static void clear_thread_hist(Thread *th) {
  memset(th->hist, 0, sizeof th->hist);
  memset(th->killers, 0, sizeof th->killers);
  memset(th->cm, 0, sizeof th->cm);
  memset(th->ch1, 0, sizeof th->ch1);
  memset(th->ch2, 0, sizeof th->ch2);
  memset(th->ch4, 0, sizeof th->ch4);
  memset(th->ph, 0, sizeof th->ph);
  memset(th->caph, 0, sizeof th->caph);
  memset(th->ch_p, 0, sizeof th->ch_p);
  memset(th->ch_n, 0, sizeof th->ch_n);
  memset(th->ch_m, 0, sizeof th->ch_m);
  memset(th->ch_c, 0, sizeof th->ch_c);
}

static void new_game(void) {
  memset(tt, 0, (tt_mask + 1) * sizeof(TTEntry));
  ensure_threads(opt_threads);
  for (int i = 0; i < n_alloc_threads; i++)
    clear_thread_hist(threads[i]);
  atomic_store_explicit(&tt_age, 0, memory_order_relaxed);
}

static void move_to_str(Move mv, char *s) {
  if (!mv) {
    memcpy(s, "0000", 5);
    return;
  }
  s[0] = (char)('a' + (FROM(mv) & 7));
  s[1] = (char)('1' + (FROM(mv) >> 3));
  s[2] = (char)('a' + (TO(mv) & 7));
  s[3] = (char)('1' + (TO(mv) >> 3));
  s[4] = PROMO(mv) ? PROMOS[PROMO(mv)] : 0;
  s[5] = 0;
}

static int parse_int(const char *s) {
  char *end = NULL;
  long v = strtol(s, &end, 10);
  if (end == s)
    return 0;
  if (v > INT32_MAX)
    return INT32_MAX;
  if (v < INT32_MIN)
    return INT32_MIN;
  return (int)v;
}

static int parse_arg(const char *line, const char *key, int def) {
  const char *p = strstr(line, key);
  return p ? parse_int(p + strlen(key)) : def;
}

static int64_t parse_arg64(const char *line, const char *key, int64_t def) {
  const char *p = strstr(line, key);
  if (!p)
    return def;
  char *end = NULL;
  long long v = strtoll(p + strlen(key), &end, 10);
  return end == p + strlen(key) ? def : (int64_t)v;
}

static void sync_thread_from_main(Thread *th) {
  Thread *m = threads[0];
  th->stk[0] = m->stk[0];
  th->hn = m->hn;
  th->r0 = m->r0;
  memcpy(th->hk, m->hk, (size_t)m->hn * sizeof(uint64_t));
  memset(th->killers, 0, sizeof th->killers);
  memset(th->node_tbl, 0, sizeof th->node_tbl);
  th->local_nodes = 0;
  atomic_store_explicit(&th->nodes, 0, memory_order_relaxed);
  th->seldepth = 0;
  th->min_nmp_ply = 0;
  th->n_root_excl = 0;
}

static void *helper_entry(void *argp) {
  Thread *th = (Thread *)argp;

  int sc = 0;
  for (int d = 1 + (th->tid % 2); d <= g_max_depth && d < MAX_PLY - 4; d++) {
    if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
      break;
    int alpha = d >= 5 ? sc - 16 : -INF;
    int beta = d >= 5 ? sc + 16 : INF;
    int w = 16, s = 0;

    for (;;) {
      s = srch(th, 0, d, alpha, beta, 0, 0, 0);
      if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
        break;
      if (s <= alpha) {
        alpha = s - w < -INF ? -INF : s - w;
        w *= 2;
        if (w > 400)
          alpha = -INF;
      } else if (s >= beta) {
        beta = s + w > INF ? INF : s + w;
        w *= 2;
        if (w > 400)
          beta = INF;
      } else
        break;
    }
    if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
      break;
    sc = s;
    th->rd = d;
  }

  atomic_store_explicit(&th->nodes, th->local_nodes, memory_order_relaxed);
  return NULL;
}

static int cmp_pvline(const void *pa, const void *pb) {
  const PVLine *a = (const PVLine *)pa, *b = (const PVLine *)pb;
  return (b->score > a->score) - (b->score < a->score);
}

static void print_pv_lines(Thread *th, const PVLine *lines, int mpv, int d) {
  atomic_store_explicit(&th->nodes, th->local_nodes, memory_order_relaxed);
  int64_t total_nodes = 0;
  for (int t = 0; t < opt_threads; t++)
    total_nodes +=
        atomic_load_explicit(&threads[t]->nodes, memory_order_relaxed);

  int64_t el = now_ms() - atomic_load_explicit(&g_t0_ms, memory_order_relaxed);
  if (el < 0)
    el = 0;
  int64_t nps =
      (int64_t)((double)total_nodes * 1000.0 / (el > 1 ? (double)el : 1.0));
  int hf = tt_hashfull();

  for (int i = 0; i < mpv; i++) {
    char pvbuf[2048] = {0};
    int pos = 0;
    for (int k = 0; k < lines[i].pv_len && k < 64; k++) {
      char mv[8];
      move_to_str(lines[i].pv[k], mv);
      pos += snprintf(pvbuf + pos, sizeof(pvbuf) - (size_t)pos, "%s%s",
                      k ? " " : "", mv);
    }
    if (!pos)
      move_to_str(lines[i].bm, pvbuf);

    int s = lines[i].score;
    if (abs(s) > MATE - MAX_PLY) {
      int mate_in = s > 0 ? (MATE - s + 1) / 2 : -(MATE + s) / 2;
      printf("info depth %d seldepth %d multipv %d score mate %d nodes %lld "
             "nps %lld hashfull %d time %lld pv %s\n",
             d, lines[i].seldepth, i + 1, mate_in, (long long)total_nodes,
             (long long)nps, hf, (long long)el, pvbuf);
    } else {
      printf("info depth %d seldepth %d multipv %d score cp %d nodes %lld nps "
             "%lld hashfull %d time %lld pv %s\n",
             d, lines[i].seldepth, i + 1, s, (long long)total_nodes,
             (long long)nps, hf, (long long)el, pvbuf);
    }
  }
}

static int search_root_line(Thread *th, int d, int prev_s, int use_asp,
                            double *lim, PVLine *out) {
  int alpha = use_asp ? prev_s - 16 : -INF;
  int beta = use_asp ? prev_s + 16 : INF;
  int w = 16, s = 0;
  th->pv_len[0] = 0;
  th->rb = 0;

  for (;;) {
    s = srch(th, 0, d, alpha, beta, 0, 0, 0);
    if (atomic_load_explicit(&stop_flag, memory_order_relaxed))
      return 0;
    if (s <= alpha) {
      alpha = s - w < -INF ? -INF : s - w;
      w *= 2;
      if (w > 400)
        alpha = -INF;
      if (d >= 6 && use_asp)
        *lim = g_soft_ms * 1.5;
    } else if (s >= beta) {
      beta = s + w > INF ? INF : s + w;
      w *= 2;
      if (w > 400)
        beta = INF;
    } else {
      break;
    }
  }

  Move bm = th->rb ? th->rb : (th->pv_len[0] > 0 ? th->pv_tbl[0][0] : 0);
  if (bm && th->n_root_excl < MAX_MULTIPV)
    th->root_excl[th->n_root_excl++] = bm;
  out->score = s;
  out->seldepth = th->seldepth;
  out->bm = bm;
  out->pm = th->pv_len[0] > 1 ? th->pv_tbl[0][1] : 0;
  out->pv_len = th->pv_len[0] < 64 ? th->pv_len[0] : 64;
  for (int k = 0; k < out->pv_len; k++)
    out->pv[k] = th->pv_tbl[0][k];
  return 1;
}

static void *search_main_entry(void *unused) {
  (void)unused;
  Thread *th = threads[0];
  Move list[256], legal[256];
  int n = gen_moves(&th->stk[0].h, list, 0), nl = 0;
  for (int i = 0; i < n; i++) {
    Node nb;
    if (make_move(&th->stk[0], &nb, list[i]))
      legal[nl++] = list[i];
  }

  Move bm = nl ? legal[0] : 0, pm = 0;
  th->rb = bm;
  memset(th->killers, 0, sizeof th->killers);
  memset(th->node_tbl, 0, sizeof th->node_tbl);
  th->local_nodes = 0;
  atomic_store_explicit(&th->nodes, 0, memory_order_relaxed);
  th->seldepth = 0;
  th->min_nmp_ply = 0;
  th->n_root_excl = 0;
  atomic_store_explicit(
      &tt_age, (atomic_load_explicit(&tt_age, memory_order_relaxed) + 1) & 31,
      memory_order_relaxed);

  int n_helpers = opt_threads - 1, started = 0;
  static pthread_t helpers[MAX_THREADS - 1];
  for (int i = 0; i < n_helpers; i++) {
    sync_thread_from_main(threads[i + 1]);
    if (pthread_create(&helpers[started], NULL, helper_entry, threads[i + 1]) ==
        0)
      started++;
  }

  int mpv = opt_multipv < nl ? opt_multipv : (nl > 0 ? nl : 1);
  if (mpv > MAX_MULTIPV)
    mpv = MAX_MULTIPV;
  double lim = g_soft_ms;

  if (nl > 1) {
    int sc = 0, stab = 0, bm_changes = 0;
    Move pbm = 0;
    static PVLine lines[MAX_MULTIPV];
    for (int d = 1; d <= g_max_depth && d < MAX_PLY - 4; d++) {
      th->n_root_excl = 0;
      int ok = 1;
      for (int i = 0; i < mpv; i++) {
        if (!search_root_line(th, d, sc, d >= 5 && i == 0 && mpv == 1, &lim,
                              &lines[i])) {
          ok = 0;
          break;
        }
      }
      if (!ok)
        break;
      if (mpv > 1)
        qsort(lines, (size_t)mpv, sizeof(PVLine), cmp_pvline);

      int prev_sc = sc;
      sc = lines[0].score;
      th->root_score = sc;
      if (lines[0].bm)
        bm = lines[0].bm;
      pm = lines[0].pm;
      if (bm == pbm)
        stab++;
      else {
        if (d >= 4)
          bm_changes++;
        stab = 0;
        pbm = bm;
      }
      if (d >= 6 && sc < prev_sc - 25)
        lim = g_soft_ms * 1.55;
      if (g_verbose)
        print_pv_lines(th, lines, mpv, d);

      th->rd = d;
      if (atomic_load_explicit(&is_ponder, memory_order_relaxed))
        continue;
      double el = (double)(now_ms() - atomic_load_explicit(
                                          &g_t0_ms, memory_order_relaxed));
      double nscale = (d >= 6 && th->local_nodes > 0)
                          ? (1.5 - (double)th->node_tbl[FROM(bm)][TO(bm)] /
                                       (double)th->local_nodes) *
                                1.35
                          : 1.0;
      double sscale = stab >= 4 ? 0.58 : (stab >= 2 ? 0.78 : 1.10);
      double fscale = (d >= 6 && sc < prev_sc - 15) ? 1.15 : 1.0;
      double bscale = (d >= 6 && bm_changes >= 2) ? 1.10 : 1.0;
      if (el > lim * nscale * sscale * fscale * bscale)
        break;
      if (d >= 8 && mpv == 1 && (sc > MATE - MAX_PLY || sc < -MATE + MAX_PLY))
        break;
    }
  }

  while (g_verbose && atomic_load_explicit(&is_ponder, memory_order_relaxed) &&
         !atomic_load_explicit(&stop_flag, memory_order_relaxed)) {
    struct timespec ts = {0, 1000000L};
    nanosleep(&ts, NULL);
  }

  atomic_store_explicit(&stop_flag, 1, memory_order_relaxed);
  atomic_store_explicit(&th->nodes, th->local_nodes, memory_order_relaxed);
  for (int i = 0; i < started; i++)
    pthread_join(helpers[i], NULL);

  if (g_verbose) {
    char bs[8];
    move_to_str(bm, bs);
    if (opt_ponder && pm) {
      char ps[8];
      move_to_str(pm, ps);
      printf("bestmove %s ponder %s\n", bs, ps);
    } else
      printf("bestmove %s\n", bs);
  }
  return NULL;
}

static void stop_search(void) {
  if (!search_running)
    return;
  atomic_store_explicit(&stop_flag, 1, memory_order_relaxed);
  pthread_join(main_srch_tid, NULL);
  search_running = 0;
}

static void cmd_go(const char *ln) {
  stop_search();
  ensure_threads(opt_threads);

  int wt = parse_arg(ln, "wtime ", -1), bt = parse_arg(ln, "btime ", -1);
  int wi = parse_arg(ln, "winc ", 0), bi = parse_arg(ln, "binc ", 0);
  int mtg = parse_arg(ln, "movestogo ", 0), mt = parse_arg(ln, "movetime ", -1);
  int inf = strstr(ln, "infinite") != NULL;
  int pnd = strstr(ln, "ponder") != NULL;
  int md = parse_arg(ln, "depth ", 64);
  g_max_depth = md < 1 ? 1 : (md > MAX_PLY - 4 ? MAX_PLY - 4 : md);

  int64_t nlim = parse_arg64(ln, "nodes ", 0);
  atomic_store_explicit(&g_node_lim, nlim > 0 ? nlim : 0, memory_order_relaxed);
  g_verbose = 1;

  Thread *th = threads[0];
  int rem = th->stk[0].h.stm ? bt : wt;
  int inc = th->stk[0].h.stm ? bi : wi;
  double soft = 1e9, hard = 1e9;
  if (!inf && mt >= 0) {
    double t = mt - opt_move_overhead;
    soft = hard = t < 1 ? 1 : t;
  } else if (!inf && rem >= 0) {
    int avail = rem - opt_move_overhead;
    if (avail < 1)
      avail = 1;
    soft = (double)avail / (mtg > 0 ? mtg : 26) + inc * 0.80;
    hard = soft * 3.8;
    if (hard > avail * 0.35)
      hard = avail * 0.35;
    if (soft > hard)
      soft = hard;
    if (soft < 1)
      soft = 1;
    if (hard < 1)
      hard = 1;
  }

  g_soft_ms = soft;
  atomic_store_explicit(&g_hard_ms, (int64_t)hard, memory_order_relaxed);
  atomic_store_explicit(&g_t0_ms, now_ms(), memory_order_relaxed);
  atomic_store_explicit(&stop_flag, 0, memory_order_relaxed);
  atomic_store_explicit(&is_ponder, pnd ? 1 : 0, memory_order_relaxed);
  search_running = 1;
  pthread_create(&main_srch_tid, NULL, search_main_entry, NULL);
}

static void push_key(Thread *th) {
  if (!th->stk[0].h.hm)
    th->hn = 0;
  if (th->hn < 1900)
    th->hk[th->hn++] = th->stk[0].h.key;
}

static void cmd_position(const char *ln) {
  Thread *th = threads[0];
  const char *p;
  if (strstr(ln, "startpos")) {
    set_fen(&th->stk[0], START_FEN);
  } else {
    p = strstr(ln, "fen ");
    if (!p)
      return;
    set_fen(&th->stk[0], p + 4);
  }

  th->hn = 0;
  th->hk[th->hn++] = th->stk[0].h.key;
  p = strstr(ln, "moves");
  if (!p) {
    th->r0 = th->hn - 1;
    return;
  }

  p += 5;
  while (*p) {
    while (*p == ' ')
      p++;
    if (p[0] < 'a' || p[0] > 'h' || p[1] < '1' || p[1] > '8' || p[2] < 'a' ||
        p[2] > 'h' || p[3] < '1' || p[3] > '8')
      break;

    int from = p[0] - 'a' + (p[1] - '1') * 8;
    int to = p[2] - 'a' + (p[3] - '1') * 8;
    int pr = (p[4] && strchr("nbrq", p[4]))
                 ? (int)(strchr(PROMOS, p[4]) - PROMOS)
                 : 0;

    Move list[256];
    int n = gen_moves(&th->stk[0].h, list, 0), found = 0;
    for (int i = 0; i < n; i++) {
      if (FROM(list[i]) != from || TO(list[i]) != to || PROMO(list[i]) != pr)
        continue;
      if (make_move(&th->stk[0], &th->stk[1], list[i])) {
        ensure_acc(th, 1);
        th->stk[0] = th->stk[1];
        th->stk[0].acc_ok = 1;
        found = 1;
      }
      break;
    }
    if (!found)
      break;
    push_key(th);
    while (*p && *p != ' ')
      p++;
  }
  th->r0 = th->hn - 1;
}

static void run_bench(int depth) {
  static const char *fens[] = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 "
       "10")};

  int64_t total = 0, start = now_ms();
  int saved_threads = opt_threads;
  opt_threads = 1;
  g_verbose = 0;
  g_max_depth = depth < 1 ? 1 : (depth > MAX_PLY - 4 ? MAX_PLY - 4 : depth);
  atomic_store_explicit(&g_node_lim, 0, memory_order_relaxed);

  for (int i = 0; i < 4; i++) {
    new_game();
    Thread *th = threads[0];
    set_fen(&th->stk[0], fens[i]);
    th->hn = 0;
    th->hk[th->hn++] = th->stk[0].h.key;
    th->r0 = 0;
    g_soft_ms = 1e12;
    atomic_store_explicit(&g_hard_ms, 1000000000000LL, memory_order_relaxed);
    atomic_store_explicit(&g_t0_ms, now_ms(), memory_order_relaxed);
    atomic_store_explicit(&stop_flag, 0, memory_order_relaxed);
    atomic_store_explicit(&is_ponder, 0, memory_order_relaxed);
    search_main_entry(NULL);
    total += th->local_nodes;
  }

  opt_threads = saved_threads;
  g_verbose = 1;
  int64_t el = now_ms() - start;
  if (el < 0)
    el = 0;
  printf("bench nodes %lld time %lld nps %lld\n", (long long)total,
         (long long)el, (long long)((double)total * 1000.0 / (double)(el + 1)));
}

static void print_uci(void) {
  puts("id name Pristine 1");
  puts("id author Bui Hoang Bach");
  puts("option name Hash type spin default 64 min 1 max 1048576");
  puts("option name Threads type spin default 1 min 1 max 1024");
  puts("option name Move Overhead type spin default 10 min 0 max 5000");
  puts("option name MultiPV type spin default 1 min 1 max 1024");
  puts("option name Ponder type check default false");
  puts("option name Clear Hash type button");
  puts("uciok");
}

int main(int argc, char **argv) {
  static char line[65536];
  setvbuf(stdout, NULL, _IONBF, 0);
  init_tables();
  ensure_threads(1);
  set_hash(64);

  if (argc > 1 && !strcmp(argv[1], "bench")) {
    run_bench(argc > 2 ? parse_int(argv[2]) : 13);
    for (int i = 0; i < n_alloc_threads; i++)
      aligned_free_64(threads[i]);
    aligned_free_64(tt);
    return 0;
  }

  set_fen(&threads[0]->stk[0], START_FEN);
  threads[0]->hk[threads[0]->hn++] = threads[0]->stk[0].h.key;

  while (fgets(line, sizeof line, stdin)) {
    line[strcspn(line, "\r\n")] = 0;
    if (!strcmp(line, "uci"))
      print_uci();
    else if (!strcmp(line, "isready"))
      puts("readyok");
    else if (!strcmp(line, "ucinewgame")) {
      stop_search();
      new_game();
    } else if (!strcmp(line, "stop"))
      stop_search();
    else if (!strcmp(line, "ponderhit")) {
      atomic_store_explicit(&g_t0_ms, now_ms(), memory_order_relaxed);
      atomic_store_explicit(&is_ponder, 0, memory_order_relaxed);
    } else if (!strncmp(line, "setoption name Hash value ", 26)) {
      stop_search();
      set_hash(strtoll(line + 26, NULL, 10));
    } else if (!strncmp(line, "setoption name Threads value ", 29)) {
      stop_search();
      int v = parse_int(line + 29);
      opt_threads = v < 1 ? 1 : (v > MAX_THREADS ? MAX_THREADS : v);
      ensure_threads(opt_threads);
    } else if (!strncmp(line, "setoption name Move Overhead value ", 35)) {
      int v = parse_int(line + 35);
      opt_move_overhead = v < 0 ? 0 : (v > 5000 ? 5000 : v);
    } else if (!strncmp(line, "setoption name MultiPV value ", 29)) {
      int v = parse_int(line + 29);
      opt_multipv = v < 1 ? 1 : (v > MAX_MULTIPV ? MAX_MULTIPV : v);
    } else if (!strncmp(line, "setoption name Ponder value ", 28)) {
      opt_ponder = !strcmp(line + 28, "true");
    } else if (!strcmp(line, "setoption name Clear Hash")) {
      stop_search();
      memset(tt, 0, (tt_mask + 1) * sizeof(TTEntry));
    } else if (!strncmp(line, "position", 8)) {
      stop_search();
      cmd_position(line);
    } else if (!strncmp(line, "go", 2)) {
      cmd_go(line);
    } else if (!strcmp(line, "eval")) {
      printf("eval cp %d\n", eval_ply(threads[0], 0));
    } else if (!strncmp(line, "bench", 5)) {
      stop_search();
      run_bench(parse_arg(line, "bench ", 13));
    } else if (!strcmp(line, "quit")) {
      stop_search();
      break;
    }
  }

  stop_search();
  for (int i = 0; i < n_alloc_threads; i++)
    aligned_free_64(threads[i]);
  aligned_free_64(tt);
  return 0;
}
