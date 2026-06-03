/*
 * Build-time preprocessor.
 *
 * Reads the gzipped reference dataset (3,000,000 labeled 14-dim vectors),
 * quantizes the vectors to int16 (value * SCALE), trains an IVF index with
 * k-means, reorders the vectors so each cluster is contiguous, and writes a
 * single binary file that the server mmaps at startup.
 *
 * Usage: preprocess <references.json.gz> <out.bin> [num_clusters] [iterations]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <zlib.h>

#include "common.h"

#ifdef _OPENMP
#include <omp.h>
#endif

/* ---------- gzip slurp ---------------------------------------------------- */

static char *slurp_gz(const char *path, size_t *out_len) {
    gzFile f = gzopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    size_t cap = 1u << 28; /* 256MB */
    size_t len = 0;
    char *buf = malloc(cap);
    if (!buf) { fprintf(stderr, "oom\n"); exit(1); }
    for (;;) {
        if (len + (1u << 20) > cap) {
            cap *= 2;
            buf = realloc(buf, cap);
            if (!buf) { fprintf(stderr, "oom\n"); exit(1); }
        }
        int r = gzread(f, buf + len, 1u << 20);
        if (r < 0) { fprintf(stderr, "gzread error\n"); exit(1); }
        if (r == 0) break;
        len += (size_t)r;
    }
    gzclose(f);
    *out_len = len;
    return buf;
}

/* ---------- minimal JSON scanning ---------------------------------------- */

/* Parse a float starting at *p (already positioned on the number). */
static double scan_double(const char **p) {
    char *end;
    double v = strtod(*p, &end);
    *p = end;
    return v;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <refs.json.gz> <out.bin> [K] [iters]\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1];
    const char *out_path = argv[2];
    uint32_t K = (argc > 3) ? (uint32_t)atoi(argv[3]) : 1024;
    int iters = (argc > 4) ? atoi(argv[4]) : 18;

    fprintf(stderr, "[preprocess] reading %s ...\n", in_path);
    size_t len;
    char *buf = slurp_gz(in_path, &len);
    fprintf(stderr, "[preprocess] decompressed %zu bytes\n", len);

    /* Upper bound on records: ~ len / 60. Use generous initial capacity.
       Vectors are stored with physical stride DIMP (padded with zeros). */
    size_t cap = 3200000;
    int16_t *vecs = calloc(cap * DIMP, sizeof(int16_t));
    uint8_t *labels = malloc(cap);
    if (!vecs || !labels) { fprintf(stderr, "oom vecs\n"); return 1; }

    const char *p = buf;
    const char *endp = buf + len;
    size_t n = 0;

    /* Scan record by record: each record contains "vector":[...] and "label":"..." */
    while (p < endp) {
        const char *v = memchr(p, '"', endp - p);
        if (!v) break;
        /* match key "vector" */
        if (endp - v >= 8 && memcmp(v, "\"vector\"", 8) == 0) {
            p = v + 8;
            /* advance to '[' */
            while (p < endp && *p != '[') p++;
            if (p >= endp) break;
            p++;
            if (n >= cap) {
                size_t oldcap = cap;
                cap *= 2;
                vecs = realloc(vecs, cap * DIMP * sizeof(int16_t));
                labels = realloc(labels, cap);
                if (!vecs || !labels) { fprintf(stderr, "oom grow\n"); return 1; }
                memset(vecs + oldcap * DIMP, 0, (cap - oldcap) * DIMP * sizeof(int16_t));
            }
            int16_t *dst = vecs + n * DIMP;
            for (int d = 0; d < DIM; d++) {
                while (p < endp && (*p == ' ' || *p == ',' || *p == '\n' ||
                                    *p == '\r' || *p == '\t')) p++;
                double val = scan_double(&p);
                long q = lround(val * SCALE);
                if (q > 32767) q = 32767;
                if (q < -32768) q = -32768;
                dst[d] = (int16_t)q;
            }
            /* find "label" then its string value */
            const char *lk = p;
            while (lk < endp && !(endp - lk >= 7 && memcmp(lk, "\"label\"", 7) == 0))
                lk++;
            if (lk >= endp) break;
            lk += 7;
            while (lk < endp && *lk != ':') lk++;
            lk++;
            while (lk < endp && *lk != '"') lk++;
            lk++; /* first char of label value: 'f' or 'l' */
            labels[n] = (lk < endp && *lk == 'f') ? 1 : 0;
            /* move p past the label value */
            while (lk < endp && *lk != '"') lk++;
            p = (lk < endp) ? lk + 1 : endp;
            n++;
        } else {
            p = v + 1;
        }
    }
    free(buf);
    fprintf(stderr, "[preprocess] parsed %zu records\n", n);
    if (n < KNN) { fprintf(stderr, "too few records\n"); return 1; }

    /* ---------- k-means (Lloyd) on float copies in scaled space ---------- */
    if (K > n) K = (uint32_t)n;
    float *centroids = calloc((size_t)K * DIMP, sizeof(float));
    uint32_t *assign = malloc(n * sizeof(uint32_t));
    if (!centroids || !assign) { fprintf(stderr, "oom kmeans\n"); return 1; }

    /* init: evenly spaced samples (deterministic, good spread for this data) */
    for (uint32_t c = 0; c < K; c++) {
        size_t idx = ((size_t)c * n) / K;
        for (int d = 0; d < DIM; d++)
            centroids[(size_t)c * DIMP + d] = (float)vecs[idx * DIMP + d];
    }

    double *sum = malloc((size_t)K * DIM * sizeof(double));
    uint32_t *cnt = malloc((size_t)K * sizeof(uint32_t));

    /* Train centroids on a strided subsample to keep build time reasonable;
       the final full assignment over all n happens after the loop. */
    size_t sample = 400000;
    if (sample > n) sample = n;
    size_t stride = n / sample;
    if (stride < 1) stride = 1;

    for (int it = 0; it < iters; it++) {
        memset(sum, 0, (size_t)K * DIM * sizeof(double));
        memset(cnt, 0, (size_t)K * sizeof(uint32_t));
#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            double *lsum = calloc((size_t)K * DIM, sizeof(double));
            uint32_t *lcnt = calloc((size_t)K, sizeof(uint32_t));
#ifdef _OPENMP
            #pragma omp for schedule(static) nowait
#endif
            for (long si = 0; si < (long)sample; si++) {
                size_t i = (size_t)si * stride;
                const int16_t *vi = vecs + i * DIMP;
                float best = 1e30f; uint32_t bestc = 0;
                for (uint32_t c = 0; c < K; c++) {
                    const float *cc = centroids + (size_t)c * DIMP;
                    float dist = 0.0f;
                    for (int d = 0; d < DIM; d++) {
                        float diff = (float)vi[d] - cc[d];
                        dist += diff * diff;
                    }
                    if (dist < best) { best = dist; bestc = c; }
                }
                double *s = lsum + (size_t)bestc * DIM;
                for (int d = 0; d < DIM; d++) s[d] += vi[d];
                lcnt[bestc]++;
            }
#ifdef _OPENMP
            #pragma omp critical
#endif
            {
                for (size_t k = 0; k < (size_t)K * DIM; k++) sum[k] += lsum[k];
                for (uint32_t c = 0; c < K; c++) cnt[c] += lcnt[c];
            }
            free(lsum); free(lcnt);
        }
        for (uint32_t c = 0; c < K; c++) {
            if (cnt[c] == 0) continue;
            float *cc = centroids + (size_t)c * DIMP;
            double *s = sum + (size_t)c * DIM;
            for (int d = 0; d < DIM; d++) cc[d] = (float)(s[d] / cnt[c]);
        }
        fprintf(stderr, "[preprocess] kmeans iter %d/%d done\n", it + 1, iters);
    }
    free(sum); free(cnt);

    /* final full assignment of all n vectors */
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (long i = 0; i < (long)n; i++) {
        const int16_t *vi = vecs + (size_t)i * DIMP;
        float best = 1e30f; uint32_t bestc = 0;
        for (uint32_t c = 0; c < K; c++) {
            const float *cc = centroids + (size_t)c * DIMP;
            float dist = 0.0f;
            for (int d = 0; d < DIM; d++) {
                float diff = (float)vi[d] - cc[d];
                dist += diff * diff;
            }
            if (dist < best) { best = dist; bestc = c; }
        }
        assign[i] = bestc;
    }
    fprintf(stderr, "[preprocess] full assignment done\n");

    /* ---------- reorder vectors by cluster ------------------------------- */
    uint32_t *offset = calloc((size_t)K + 1, sizeof(uint32_t));
    for (size_t i = 0; i < n; i++) offset[assign[i] + 1]++;
    for (uint32_t c = 0; c < K; c++) offset[c + 1] += offset[c];

    int16_t *rvecs = calloc(n * DIMP, sizeof(int16_t));
    uint8_t *rlabels = malloc(n);
    uint32_t *cursor = malloc((size_t)K * sizeof(uint32_t));
    if (!offset || !rvecs || !rlabels || !cursor) { fprintf(stderr, "oom reorder\n"); return 1; }
    for (uint32_t c = 0; c < K; c++) cursor[c] = offset[c];
    for (size_t i = 0; i < n; i++) {
        uint32_t c = assign[i];
        uint32_t pos = cursor[c]++;
        memcpy(rvecs + (size_t)pos * DIMP, vecs + i * DIMP, DIMP * sizeof(int16_t));
        rlabels[pos] = labels[i];
    }
    free(cursor); free(vecs); free(labels); free(assign);

    /* ---------- write output --------------------------------------------- */
    IndexHeader h;
    memset(&h, 0, sizeof(h));
    h.magic = INDEX_MAGIC;
    h.version = INDEX_VERSION;
    h.n = (uint32_t)n;
    h.dim = DIM;
    h.num_clusters = K;
    h.scale = SCALE;

    FILE *out = fopen(out_path, "wb");
    if (!out) { fprintf(stderr, "cannot write %s\n", out_path); return 1; }
    fwrite(&h, sizeof(h), 1, out);
    fwrite(centroids, sizeof(float), (size_t)K * DIMP, out);
    fwrite(offset, sizeof(uint32_t), (size_t)K + 1, out);
    fwrite(rvecs, sizeof(int16_t), n * DIMP, out);
    fwrite(rlabels, 1, n, out);
    fclose(out);

    fprintf(stderr, "[preprocess] wrote %s (n=%zu, K=%u)\n", out_path, n, K);
    return 0;
}
