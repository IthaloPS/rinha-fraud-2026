/*
 * Offline benchmark / nprobe calibration.
 *
 * Loads index.bin, samples S reference vectors to use as queries, and for each
 * compares the IVF vote (at several nprobe values) against the exact brute-force
 * vote. Reports decision-disagreement rate and per-query latency.
 *
 * Usage: bench <index.bin> [num_queries]
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "common.h"

static const float    *g_centroids;
static const uint32_t *g_offset;
static const int16_t  *g_vectors;
static const uint8_t  *g_labels;
static uint32_t g_K, g_n;

static inline int64_t dist2(const int16_t *a, const int16_t *b) {
#if defined(__AVX2__)
    __m256i va = _mm256_loadu_si256((const __m256i *)a);
    __m256i vb = _mm256_loadu_si256((const __m256i *)b);
    __m256i d  = _mm256_sub_epi16(va, vb);
    __m256i m  = _mm256_madd_epi16(d, d);
    __m128i lo = _mm256_castsi256_si128(m);
    __m128i hi = _mm256_extracti128_si256(m, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    __m128i s64 = _mm_add_epi64(_mm_cvtepi32_epi64(s),
                                _mm_cvtepi32_epi64(_mm_srli_si128(s, 8)));
    int64_t tmp[2]; _mm_storeu_si128((__m128i *)tmp, s64);
    return tmp[0] + tmp[1];
#else
    int64_t s = 0; for (int d = 0; d < DIM; d++) { int64_t df = a[d]-b[d]; s += df*df; } return s;
#endif
}

static int vote_exact(const int16_t *q) {
    int64_t nd[KNN]; uint8_t nl[KNN];
    for (int i = 0; i < KNN; i++) { nd[i] = INT64_MAX; nl[i] = 0; }
    int worst = 0;
    for (uint32_t j = 0; j < g_n; j++) {
        int64_t dd = dist2(q, g_vectors + (size_t)j * DIMP);
        if (dd < nd[worst]) {
            nd[worst] = dd; nl[worst] = g_labels[j];
            int64_t wv = -1; int wi = 0;
            for (int i = 0; i < KNN; i++) if (nd[i] > wv) { wv = nd[i]; wi = i; }
            worst = wi;
        }
    }
    int f = 0; for (int i = 0; i < KNN; i++) if (nl[i]) f++; return f;
}

static int vote_ivf(const int16_t *q, int np) {
    float qf[DIMP]; for (int d = 0; d < DIMP; d++) qf[d] = (float)q[d];
    if ((uint32_t)np > g_K) np = (int)g_K;
    float cd[512]; uint32_t ci[512];
    if (np > 512) np = 512;
    for (int i = 0; i < np; i++) { cd[i] = 1e30f; ci[i] = 0; }
    int worst = 0;
    for (uint32_t c = 0; c < g_K; c++) {
        const float *cc = g_centroids + (size_t)c * DIMP;
        float dist = 0.f;
        for (int d = 0; d < DIM; d++) { float df = qf[d]-cc[d]; dist += df*df; }
        if (dist < cd[worst]) {
            cd[worst] = dist; ci[worst] = c;
            float wv = -1.f; int wi = 0;
            for (int i = 0; i < np; i++) if (cd[i] > wv) { wv = cd[i]; wi = i; }
            worst = wi;
        }
    }
    int64_t nd[KNN]; uint8_t nl[KNN];
    for (int i = 0; i < KNN; i++) { nd[i] = INT64_MAX; nl[i] = 0; }
    int nworst = 0;
    for (int k = 0; k < np; k++) {
        uint32_t c = ci[k], s = g_offset[c], en = g_offset[c+1];
        for (uint32_t j = s; j < en; j++) {
            int64_t dd = dist2(q, g_vectors + (size_t)j * DIMP);
            if (dd < nd[nworst]) {
                nd[nworst] = dd; nl[nworst] = g_labels[j];
                int64_t wv = -1; int wi = 0;
                for (int i = 0; i < KNN; i++) if (nd[i] > wv) { wv = nd[i]; wi = i; }
                nworst = wi;
            }
        }
    }
    int f = 0; for (int i = 0; i < KNN; i++) if (nd[i] != INT64_MAX && nl[i]) f++; return f;
}

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "index.bin";
    int S = (argc > 2) ? atoi(argv[2]) : 4000;
    int noise = (argc > 3) ? atoi(argv[3]) : 0; /* int16-scaled uniform +/- noise */

    int fd = open(path, O_RDONLY);
    struct stat st; fstat(fd, &st);
    void *base = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    const IndexHeader *h = base;
    g_n = h->n; g_K = h->num_clusters;
    const char *p = (const char *)base + sizeof(IndexHeader);
    g_centroids = (const float *)p;    p += (size_t)g_K * DIMP * sizeof(float);
    g_offset    = (const uint32_t *)p; p += ((size_t)g_K + 1) * sizeof(uint32_t);
    g_vectors   = (const int16_t *)p;  p += (size_t)g_n * DIMP * sizeof(int16_t);
    g_labels    = (const uint8_t *)p;
    printf("index: n=%u K=%u  queries=%d\n", g_n, g_K, S);

    uint32_t *qidx = malloc(S * sizeof(uint32_t));
    srand(987);
    for (int i = 0; i < S; i++) qidx[i] = (uint32_t)(((uint64_t)rand() * 2654435761u) % g_n);

    /* Build query set, optionally perturbed to simulate novel (non-member) points. */
    int16_t *queries = malloc((size_t)S * DIMP * sizeof(int16_t));
    for (int i = 0; i < S; i++) {
        const int16_t *src = g_vectors + (size_t)qidx[i] * DIMP;
        int16_t *dst = queries + (size_t)i * DIMP;
        for (int d = 0; d < DIMP; d++) {
            int16_t v = src[d];
            if (noise > 0 && v != SENTINEL_Q && d < DIM) {
                int delta = (rand() % (2 * noise + 1)) - noise;
                int nv = v + delta;
                if (nv < 0) nv = 0; if (nv > SCALE) nv = SCALE;
                v = (int16_t)nv;
            }
            dst[d] = v;
        }
    }
    printf("noise=+/-%d (int16 scaled, ~%.3f normalized)\n", noise, (double)noise / SCALE);

    int *exact = malloc(S * sizeof(int));
    double t0 = now_ms();
    for (int i = 0; i < S; i++) exact[i] = vote_exact(queries + (size_t)i * DIMP);
    double te = now_ms() - t0;
    printf("exact: %.3f ms/query\n", te / S);

    int nprobes[] = {8, 12, 16, 24, 32, 48, 64};
    for (unsigned k = 0; k < sizeof(nprobes)/sizeof(nprobes[0]); k++) {
        int np = nprobes[k];
        int disagree = 0, vote_diff = 0;
        double s0 = now_ms();
        for (int i = 0; i < S; i++) {
            int v = vote_ivf(queries + (size_t)i * DIMP, np);
            if ((v >= 3) != (exact[i] >= 3)) disagree++;
            if (v != exact[i]) vote_diff++;
        }
        double sm = now_ms() - s0;
        printf("nprobe=%-3d  decision_disagree=%-5d (%.3f%%)  vote_diff=%-5d  %.4f ms/query\n",
               np, disagree, 100.0*disagree/S, vote_diff, sm / S);
    }
    return 0;
}
