/*
 * Fraud-detection API server (Rinha de Backend 2026).
 *
 * Single-threaded, non-blocking epoll event loop. Loads the prebuilt IVF index
 * via mmap (shared, read-only -> page cache is shared across instances and is
 * reclaimable, so it does not pin anonymous memory). For each POST /fraud-score
 * it vectorizes the payload (14 dims), routes the query to the nearest IVF
 * clusters, scans those clusters with integer SIMD distance, takes the 5 nearest
 * neighbors and votes.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/epoll.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

#ifndef SO_BUSY_POLL
#define SO_BUSY_POLL 46
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "common.h"

/* ---------------- global index (mmap) ----------------------------------- */

static const IndexHeader *g_hdr;
static const float    *g_centroids; /* [K * DIMP] */
static const uint32_t *g_offset;    /* [K + 1]    */
static const int16_t  *g_vectors;   /* [n * DIMP] */
static const uint8_t  *g_labels;    /* [n]        */
static uint32_t g_K;
static int g_nprobe = 64;

static void load_index(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open index"); exit(1); }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); exit(1); }
    void *base = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); exit(1); }
    close(fd);
    madvise(base, st.st_size, MADV_WILLNEED);
    madvise(base, st.st_size, MADV_RANDOM);   /* access pattern is scattered */
#ifdef MADV_HUGEPAGE
    madvise(base, st.st_size, MADV_HUGEPAGE); /* fewer TLB misses on the scan */
#endif

    /* Prefault + lock the whole index into RAM so the request path never takes
       a page fault (the dominant source of p99 tail latency for an mmap index). */
    volatile uint64_t touch = 0;
    const volatile uint8_t *bp = (const volatile uint8_t *)base;
    for (size_t off = 0; off < (size_t)st.st_size; off += 4096) touch += bp[off];
    (void)touch;
    if (mlock(base, st.st_size) != 0)
        fprintf(stderr, "[server] warn: mlock failed (%s), continuing\n", strerror(errno));

    const IndexHeader *h = (const IndexHeader *)base;
    if (h->magic != INDEX_MAGIC || h->version != INDEX_VERSION ||
        h->dim != DIM || h->scale != SCALE) {
        fprintf(stderr, "bad index file\n");
        exit(1);
    }
    g_hdr = h;
    g_K = h->num_clusters;
    const char *p = (const char *)base + sizeof(IndexHeader);
    g_centroids = (const float *)p;       p += (size_t)g_K * DIMP * sizeof(float);
    g_offset    = (const uint32_t *)p;    p += ((size_t)g_K + 1) * sizeof(uint32_t);
    g_vectors   = (const int16_t *)p;     p += (size_t)h->n * DIMP * sizeof(int16_t);
    g_labels    = (const uint8_t *)p;

    fprintf(stderr, "[server] index loaded: n=%u K=%u nprobe=%d\n",
            h->n, g_K, g_nprobe);
}

/* ---------------- distance --------------------------------------------- */

static inline int64_t dist2(const int16_t *a, const int16_t *b) {
#if defined(__AVX2__)
    __m256i va = _mm256_loadu_si256((const __m256i *)a);
    __m256i vb = _mm256_loadu_si256((const __m256i *)b);
    __m256i d  = _mm256_sub_epi16(va, vb);
    __m256i m  = _mm256_madd_epi16(d, d);           /* 8 x int32 */
    __m128i lo = _mm256_castsi256_si128(m);
    __m128i hi = _mm256_extracti128_si256(m, 1);
    __m128i s  = _mm_add_epi32(lo, hi);             /* 4 x int32 */
    __m128i s64 = _mm_add_epi64(_mm_cvtepi32_epi64(s),
                                _mm_cvtepi32_epi64(_mm_srli_si128(s, 8)));
    int64_t tmp[2];
    _mm_storeu_si128((__m128i *)tmp, s64);
    return tmp[0] + tmp[1];
#else
    int64_t s = 0;
    for (int d = 0; d < DIM; d++) { int64_t df = a[d] - b[d]; s += df * df; }
    return s;
#endif
}

/* ---------------- vectorization ---------------------------------------- */

static inline float clampf(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }

static float mcc_risk(const char *s, int len) {
    static const struct { const char *k; float v; } t[] = {
        {"5411", 0.15f}, {"5812", 0.30f}, {"5912", 0.20f}, {"5944", 0.45f},
        {"7801", 0.80f}, {"7802", 0.75f}, {"7995", 0.85f}, {"4511", 0.35f},
        {"5311", 0.25f}, {"5999", 0.50f},
    };
    if (len == 4)
        for (unsigned i = 0; i < sizeof(t) / sizeof(t[0]); i++)
            if (memcmp(s, t[i].k, 4) == 0) return t[i].v;
    return 0.5f;
}

/* days since 1970-01-01 for a proleptic Gregorian date (Hinnant). */
static long days_from_civil(int y, int m, int d) {
    y -= (m <= 2);
    long era = (y >= 0 ? y : y - 399) / 400;
    long yoe = y - era * 400;
    long doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

/* parse "YYYY-MM-DDTHH:MM:SSZ"; returns epoch seconds, sets *hour, *wday. */
static long parse_ts(const char *s, int len, int *hour, int *wday) {
    if (len < 19) { if (hour) *hour = 0; if (wday) *wday = 0; return 0; }
    int y  = (s[0]-'0')*1000 + (s[1]-'0')*100 + (s[2]-'0')*10 + (s[3]-'0');
    int mo = (s[5]-'0')*10 + (s[6]-'0');
    int da = (s[8]-'0')*10 + (s[9]-'0');
    int hh = (s[11]-'0')*10 + (s[12]-'0');
    int mi = (s[14]-'0')*10 + (s[15]-'0');
    int se = (s[17]-'0')*10 + (s[18]-'0');
    long days = days_from_civil(y, mo, da);
    if (hour) *hour = hh;
    if (wday) *wday = (int)(((days % 7) + 3 + 7) % 7); /* mon=0 .. sun=6 */
    return days * 86400L + hh * 3600 + mi * 60 + se;
}

/* ---------------- minimal JSON parsing --------------------------------- */

typedef struct { const char *s; int len; } Str;

static void skip_ws(const char **p, const char *e) {
    while (*p < e) {
        char c = **p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') (*p)++;
        else break;
    }
}

static Str parse_str(const char **p, const char *e) {
    Str r = {0, 0};
    skip_ws(p, e);
    if (*p >= e || **p != '"') return r;
    (*p)++;
    const char *st = *p;
    while (*p < e && **p != '"') { if (**p == '\\') (*p)++; (*p)++; }
    r.s = st; r.len = (int)(*p - st);
    if (*p < e) (*p)++;
    return r;
}

static double parse_num(const char **p, const char *e) {
    skip_ws(p, e);
    char *end;
    double v = strtod(*p, &end);
    if ((const char *)end > *p) *p = end;
    return v;
}

static void skip_value(const char **p, const char *e) {
    skip_ws(p, e);
    if (*p >= e) return;
    char c = **p;
    if (c == '"') { parse_str(p, e); }
    else if (c == '{') {
        (*p)++;
        for (;;) {
            skip_ws(p, e);
            if (*p >= e) return;
            if (**p == '}') { (*p)++; return; }
            parse_str(p, e);
            skip_ws(p, e);
            if (*p < e && **p == ':') (*p)++;
            skip_value(p, e);
            skip_ws(p, e);
            if (*p < e && **p == ',') (*p)++;
        }
    } else if (c == '[') {
        (*p)++;
        for (;;) {
            skip_ws(p, e);
            if (*p >= e) return;
            if (**p == ']') { (*p)++; return; }
            skip_value(p, e);
            skip_ws(p, e);
            if (*p < e && **p == ',') (*p)++;
        }
    } else {
        while (*p < e) {
            char x = **p;
            if (x == ',' || x == '}' || x == ']') break;
            (*p)++;
        }
    }
}

#define KEYEQ(k, lit) ((k).len == (int)(sizeof(lit) - 1) && \
                       memcmp((k).s, lit, sizeof(lit) - 1) == 0)

typedef struct {
    double amount, installments, requested_amount_dummy;
    Str    requested_at;
    double cust_avg_amount, tx_count_24h;
    Str    known[64]; int n_known;
    Str    merchant_id, mcc;
    double merch_avg_amount;
    int    is_online, card_present;
    double km_from_home;
    int    has_last;
    Str    last_ts;
    double last_km;
} Tx;

static void parse_object_into(const char **p, const char *e, Tx *tx, int ctx);
/* ctx: 0=top, 1=transaction, 2=customer, 3=merchant, 4=terminal, 5=last_tx */

static int parse_bool(const char **p, const char *e) {
    skip_ws(p, e);
    int v = (*p < e && **p == 't');
    skip_value(p, e);
    return v;
}

static void parse_object_into(const char **p, const char *e, Tx *tx, int ctx) {
    skip_ws(p, e);
    if (*p >= e || **p != '{') { skip_value(p, e); return; }
    (*p)++;
    for (;;) {
        skip_ws(p, e);
        if (*p >= e) return;
        if (**p == '}') { (*p)++; return; }
        Str key = parse_str(p, e);
        skip_ws(p, e);
        if (*p < e && **p == ':') (*p)++;
        skip_ws(p, e);

        if (ctx == 0) {
            if (KEYEQ(key, "transaction"))      parse_object_into(p, e, tx, 1);
            else if (KEYEQ(key, "customer"))    parse_object_into(p, e, tx, 2);
            else if (KEYEQ(key, "merchant"))    parse_object_into(p, e, tx, 3);
            else if (KEYEQ(key, "terminal"))    parse_object_into(p, e, tx, 4);
            else if (KEYEQ(key, "last_transaction")) {
                if (*p < e && **p == 'n') { tx->has_last = 0; skip_value(p, e); }
                else { tx->has_last = 1; parse_object_into(p, e, tx, 5); }
            } else skip_value(p, e);
        } else if (ctx == 1) {
            if (KEYEQ(key, "amount"))            tx->amount = parse_num(p, e);
            else if (KEYEQ(key, "installments")) tx->installments = parse_num(p, e);
            else if (KEYEQ(key, "requested_at")) tx->requested_at = parse_str(p, e);
            else skip_value(p, e);
        } else if (ctx == 2) {
            if (KEYEQ(key, "avg_amount"))        tx->cust_avg_amount = parse_num(p, e);
            else if (KEYEQ(key, "tx_count_24h")) tx->tx_count_24h = parse_num(p, e);
            else if (KEYEQ(key, "known_merchants")) {
                skip_ws(p, e);
                if (*p < e && **p == '[') {
                    (*p)++;
                    for (;;) {
                        skip_ws(p, e);
                        if (*p >= e || **p == ']') { if (*p < e) (*p)++; break; }
                        Str m = parse_str(p, e);
                        if (tx->n_known < 64) tx->known[tx->n_known++] = m;
                        skip_ws(p, e);
                        if (*p < e && **p == ',') (*p)++;
                    }
                } else skip_value(p, e);
            } else skip_value(p, e);
        } else if (ctx == 3) {
            if (KEYEQ(key, "id"))                tx->merchant_id = parse_str(p, e);
            else if (KEYEQ(key, "mcc"))          tx->mcc = parse_str(p, e);
            else if (KEYEQ(key, "avg_amount"))   tx->merch_avg_amount = parse_num(p, e);
            else skip_value(p, e);
        } else if (ctx == 4) {
            if (KEYEQ(key, "is_online"))         tx->is_online = parse_bool(p, e);
            else if (KEYEQ(key, "card_present")) tx->card_present = parse_bool(p, e);
            else if (KEYEQ(key, "km_from_home")) tx->km_from_home = parse_num(p, e);
            else skip_value(p, e);
        } else { /* ctx == 5 last_transaction */
            if (KEYEQ(key, "timestamp"))         tx->last_ts = parse_str(p, e);
            else if (KEYEQ(key, "km_from_current")) tx->last_km = parse_num(p, e);
            else skip_value(p, e);
        }
        skip_ws(p, e);
        if (*p < e && **p == ',') (*p)++;
    }
}

/* Build the int16 query vector from a parsed payload; returns frauds-in-5 vote. */
static int score_payload(const char *body, int len) {
    Tx tx;
    memset(&tx, 0, sizeof(tx));
    const char *p = body, *e = body + len;
    parse_object_into(&p, e, &tx, 0);

    int hour = 0, wday = 0;
    long req_epoch = parse_ts(tx.requested_at.s, tx.requested_at.len, &hour, &wday);

    float f[DIM];
    f[0]  = clampf((float)(tx.amount / MAX_AMOUNT));
    f[1]  = clampf((float)(tx.installments / MAX_INSTALLMENTS));
    f[2]  = clampf((float)((tx.cust_avg_amount > 0
              ? (tx.amount / tx.cust_avg_amount) : 0.0) / AMOUNT_VS_AVG_RATIO));
    f[3]  = (float)hour / 23.0f;
    f[4]  = (float)wday / 6.0f;
    if (tx.has_last) {
        long last_epoch = parse_ts(tx.last_ts.s, tx.last_ts.len, NULL, NULL);
        double minutes = (double)(req_epoch - last_epoch) / 60.0;
        f[5] = clampf((float)(minutes / MAX_MINUTES));
        f[6] = clampf((float)(tx.last_km / MAX_KM));
    } else {
        f[5] = SENTINEL_F;
        f[6] = SENTINEL_F;
    }
    f[7]  = clampf((float)(tx.km_from_home / MAX_KM));
    f[8]  = clampf((float)(tx.tx_count_24h / MAX_TX_COUNT_24H));
    f[9]  = tx.is_online ? 1.0f : 0.0f;
    f[10] = tx.card_present ? 1.0f : 0.0f;

    int unknown = 1;
    for (int i = 0; i < tx.n_known; i++) {
        if (tx.known[i].len == tx.merchant_id.len &&
            memcmp(tx.known[i].s, tx.merchant_id.s, tx.merchant_id.len) == 0) {
            unknown = 0; break;
        }
    }
    f[11] = unknown ? 1.0f : 0.0f;
    f[12] = mcc_risk(tx.mcc.s, tx.mcc.len);
    f[13] = clampf((float)(tx.merch_avg_amount / MAX_MERCHANT_AVG_AMOUNT));

    int16_t q[DIMP];
    memset(q, 0, sizeof(q));
    for (int d = 0; d < DIM; d++) {
        if ((d == 5 || d == 6) && f[d] == SENTINEL_F) { q[d] = SENTINEL_Q; continue; }
        long v = lround(f[d] * SCALE);
        if (v > 32767) v = 32767;
        if (v < -32768) v = -32768;
        q[d] = (int16_t)v;
    }

    /* ----- route: pick nprobe nearest centroids ----- */
    float qf[DIMP];
    for (int d = 0; d < DIMP; d++) qf[d] = (float)q[d];

    int np = g_nprobe;
    if ((uint32_t)np > g_K) np = (int)g_K;
    float cbest_d[256];
    uint32_t cbest_i[256];
    if (np > 256) np = 256;
    for (int i = 0; i < np; i++) { cbest_d[i] = 1e30f; cbest_i[i] = 0; }
    int worst = 0;
    for (uint32_t c = 0; c < g_K; c++) {
        const float *cc = g_centroids + (size_t)c * DIMP;
        float dist = 0.f;
        for (int d = 0; d < DIM; d++) { float df = qf[d] - cc[d]; dist += df * df; }
        if (dist < cbest_d[worst]) {
            cbest_d[worst] = dist; cbest_i[worst] = c;
            float wv = -1.f; int wi = 0;
            for (int i = 0; i < np; i++) if (cbest_d[i] > wv) { wv = cbest_d[i]; wi = i; }
            worst = wi;
        }
    }

    /* ----- scan candidate clusters, keep KNN nearest ----- */
    int64_t nd[KNN];
    uint8_t nl[KNN];
    for (int i = 0; i < KNN; i++) { nd[i] = INT64_MAX; nl[i] = 0; }
    int nworst = 0;

    for (int ci = 0; ci < np; ci++) {
        uint32_t c = cbest_i[ci];
        uint32_t s = g_offset[c], en = g_offset[c + 1];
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

    int frauds = 0;
    for (int i = 0; i < KNN; i++) if (nd[i] != INT64_MAX && nl[i]) frauds++;
    return frauds;
}

/* ---------------- HTTP responses --------------------------------------- */

static const char *g_resp[KNN + 1];      /* full HTTP responses by fraud count */
static int         g_resp_len[KNN + 1];
static const char *g_ready_resp;
static int         g_ready_len;
static const char *g_404;
static int         g_404_len;

static void build_responses(void) {
    static char bufs[KNN + 1][160];
    static const char *bodies[KNN + 1] = {
        "{\"approved\":true,\"fraud_score\":0.0}",
        "{\"approved\":true,\"fraud_score\":0.2}",
        "{\"approved\":true,\"fraud_score\":0.4}",
        "{\"approved\":false,\"fraud_score\":0.6}",
        "{\"approved\":false,\"fraud_score\":0.8}",
        "{\"approved\":false,\"fraud_score\":1.0}",
    };
    for (int i = 0; i <= KNN; i++) {
        int blen = (int)strlen(bodies[i]);
        int n = snprintf(bufs[i], sizeof(bufs[i]),
            "HTTP/1.1 200 OK\r\nContent-Type:application/json\r\n"
            "Content-Length:%d\r\nConnection:keep-alive\r\n\r\n%s", blen, bodies[i]);
        g_resp[i] = bufs[i];
        g_resp_len[i] = n;
    }
    static char ready[128];
    int rn = snprintf(ready, sizeof(ready),
        "HTTP/1.1 200 OK\r\nContent-Length:2\r\nConnection:keep-alive\r\n\r\nok");
    g_ready_resp = ready; g_ready_len = rn;
    static char nf[96];
    int nn = snprintf(nf, sizeof(nf),
        "HTTP/1.1 404 Not Found\r\nContent-Length:0\r\nConnection:keep-alive\r\n\r\n");
    g_404 = nf; g_404_len = nn;
}

/* ---------------- connection handling ---------------------------------- */

#define RBUF_CAP 16384

enum { K_TCP_LISTEN = 1, K_UDS_LISTEN, K_UDS_CTRL, K_CLIENT };

typedef struct Conn {
    int kind;
    int fd;
    int rlen;
    const char *wptr;
    int wlen, wsent;
    struct Conn *next; /* freelist link */
    char rbuf[RBUF_CAP];
} Conn;

static int g_epfd;
static int g_busy_poll_us = 0;

/* ---- connection pool (no malloc on the hot path) ---- */
static Conn *g_free_list = NULL;
static Conn *g_pool_block = NULL;

static void pool_init(int cap) {
    g_pool_block = calloc((size_t)cap, sizeof(Conn));
    if (!g_pool_block) return;
    for (int i = 0; i < cap; i++) {
        g_pool_block[i].next = g_free_list;
        g_free_list = &g_pool_block[i];
    }
}

static Conn *conn_alloc(void) {
    Conn *c = g_free_list;
    if (c) { g_free_list = c->next; }
    else   { c = calloc(1, sizeof(Conn)); }
    if (!c) return NULL;
    c->kind = K_CLIENT;
    c->rlen = 0; c->wptr = NULL; c->wlen = 0; c->wsent = 0; c->next = NULL;
    return c;
}

static void set_nonblock(int fd) {
    int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

static void close_conn(Conn *c) {
    epoll_ctl(g_epfd, EPOLL_CTL_DEL, c->fd, NULL);
    close(c->fd);
    /* return to pool if it came from the contiguous block, else free */
    c->next = g_free_list;
    g_free_list = c;
}

static void mod_events(Conn *c, uint32_t ev) {
    struct epoll_event e;
    e.events = ev;
    e.data.ptr = c;
    epoll_ctl(g_epfd, EPOLL_CTL_MOD, c->fd, &e);
}

/* Try to flush pending write. Returns 0 ok, -1 closed. */
static int conn_flush(Conn *c) {
    while (c->wsent < c->wlen) {
        ssize_t w = write(c->fd, c->wptr + c->wsent, c->wlen - c->wsent);
        if (w > 0) { c->wsent += (int)w; continue; }
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            mod_events(c, EPOLLIN | EPOLLOUT);
            return 0;
        }
        return -1;
    }
    c->wlen = c->wsent = 0;
    c->wptr = NULL;
    mod_events(c, EPOLLIN);
    return 0;
}

/* Locate Content-Length value in headers (case-insensitive). -1 if absent. */
static int find_content_length(const char *h, int hlen) {
    for (int i = 0; i + 14 < hlen; i++) {
        if ((h[i] == 'C' || h[i] == 'c') &&
            strncasecmp(h + i, "content-length:", 15) == 0) {
            int j = i + 15;
            while (j < hlen && (h[j] == ' ' || h[j] == '\t')) j++;
            int v = 0, any = 0;
            while (j < hlen && h[j] >= '0' && h[j] <= '9') { v = v * 10 + (h[j]-'0'); j++; any = 1; }
            return any ? v : 0;
        }
    }
    return -1;
}

/* Process as many complete requests as possible in the read buffer. */
static int process_buffer(Conn *c) {
    while (c->wlen == 0) {
        char *hdr_end = memmem(c->rbuf, c->rlen, "\r\n\r\n", 4);
        if (!hdr_end) {
            if (c->rlen >= RBUF_CAP) return -1; /* header too large */
            return 0; /* need more */
        }
        int header_len = (int)(hdr_end - c->rbuf) + 4;

        int is_post = (c->rlen >= 4 && memcmp(c->rbuf, "POST", 4) == 0);
        int total = header_len;
        int body_off = header_len, body_len = 0;

        if (is_post) {
            int cl = find_content_length(c->rbuf, header_len);
            if (cl < 0) cl = 0;
            if (c->rlen - header_len < cl) {
                if (c->rlen >= RBUF_CAP) return -1;
                return 0; /* wait for full body */
            }
            body_len = cl;
            total = header_len + cl;
        }

        /* dispatch */
        if (is_post) {
            /* assume the only POST route is /fraud-score */
            int frauds = score_payload(c->rbuf + body_off, body_len);
            if (frauds < 0) frauds = 0;
            if (frauds > KNN) frauds = KNN;
            c->wptr = g_resp[frauds];
            c->wlen = g_resp_len[frauds];
        } else if (memcmp(c->rbuf, "GET ", 4) == 0) {
            /* /ready (any GET treated as ready check) */
            c->wptr = g_ready_resp;
            c->wlen = g_ready_len;
        } else {
            c->wptr = g_404;
            c->wlen = g_404_len;
        }
        c->wsent = 0;

        /* consume request bytes */
        int remaining = c->rlen - total;
        if (remaining > 0) memmove(c->rbuf, c->rbuf + total, remaining);
        c->rlen = remaining;

        if (conn_flush(c) < 0) return -1;
    }
    return 0;
}

static void on_readable(Conn *c) {
    for (;;) {
        if (c->rlen >= RBUF_CAP) { close_conn(c); return; }
        ssize_t r = read(c->fd, c->rbuf + c->rlen, RBUF_CAP - c->rlen);
        if (r > 0) {
            c->rlen += (int)r;
            if (process_buffer(c) < 0) { close_conn(c); return; }
            if (c->wlen > 0) return; /* waiting to flush before reading more */
            continue;
        }
        if (r == 0) { close_conn(c); return; }
        if (errno == EAGAIN || errno == EWOULDBLOCK) return;
        close_conn(c);
        return;
    }
}

/* Configure a freshly obtained client socket and register it with epoll. */
static void setup_client(int cfd) {
    set_nonblock(cfd);
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
    setsockopt(cfd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    if (g_busy_poll_us > 0)
        setsockopt(cfd, SOL_SOCKET, SO_BUSY_POLL, &g_busy_poll_us, sizeof(g_busy_poll_us));
    Conn *c = conn_alloc();
    if (!c) { close(cfd); return; }
    c->kind = K_CLIENT;
    c->fd = cfd;
    struct epoll_event ce;
    ce.events = EPOLLIN;
    ce.data.ptr = c;
    epoll_ctl(g_epfd, EPOLL_CTL_ADD, cfd, &ce);
}

/* Receive one fd passed via SCM_RIGHTS. Returns fd, -1 on EAGAIN/error, -2 closed. */
static int recv_fd(int ctrl) {
    char dummy;
    struct iovec iov = { .iov_base = &dummy, .iov_len = 1 };
    union { struct cmsghdr cm; char buf[CMSG_SPACE(sizeof(int))]; } u;
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov; msg.msg_iovlen = 1;
    msg.msg_control = u.buf; msg.msg_controllen = sizeof(u.buf);
    ssize_t r = recvmsg(ctrl, &msg, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
    if (r == 0) return -2;
    if (r < 0) return -1;
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    if (!c || c->cmsg_type != SCM_RIGHTS) return -1;
    int fd;
    memcpy(&fd, CMSG_DATA(c), sizeof(fd));
    return fd;
}

static int make_tcp_listener(int port) {
    int lfd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    setsockopt(lfd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) { perror("bind"); exit(1); }
    if (listen(lfd, 4096) != 0) { perror("listen"); exit(1); }
    return lfd;
}

static int make_uds_listener(const char *path) {
    unlink(path);
    int lfd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    struct sockaddr_un a;
    memset(&a, 0, sizeof(a));
    a.sun_family = AF_UNIX;
    strncpy(a.sun_path, path, sizeof(a.sun_path) - 1);
    if (bind(lfd, (struct sockaddr *)&a, sizeof(a)) != 0) { perror("bind uds"); exit(1); }
    if (listen(lfd, 64) != 0) { perror("listen uds"); exit(1); }
    return lfd;
}

static void epoll_add(int fd, int kind) {
    Conn *c = calloc(1, sizeof(Conn)); /* listeners: one-time, lives forever */
    c->kind = kind;
    c->fd = fd;
    struct epoll_event ev;
    ev.events = EPOLLIN;
    ev.data.ptr = c;
    epoll_ctl(g_epfd, EPOLL_CTL_ADD, fd, &ev);
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);

    const char *index_path = getenv("INDEX_PATH");
    if (!index_path) index_path = (argc > 1) ? argv[1] : "/app/index.bin";
    const char *np = getenv("NPROBE");
    if (np) g_nprobe = atoi(np);
    const char *bp = getenv("EPOLL_BUSY_POLL_US");
    if (bp) g_busy_poll_us = atoi(bp);
    int pool_cap = getenv("CONN_POOL_CAP") ? atoi(getenv("CONN_POOL_CAP")) : 1024;

    load_index(index_path);
    build_responses();
    pool_init(pool_cap);

    g_epfd = epoll_create1(0);

    /* Transport: prefer Unix-socket FD handoff from the load balancer; fall
       back to a plain TCP listener (useful for local testing without the LB). */
    const char *uds = getenv("API_UDS_PATH");
    if (uds && *uds) {
        epoll_add(make_uds_listener(uds), K_UDS_LISTEN);
        fprintf(stderr, "[server] uds handoff at %s nprobe=%d\n", uds, g_nprobe);
    } else {
        int port = getenv("PORT") ? atoi(getenv("PORT")) : 8080;
        epoll_add(make_tcp_listener(port), K_TCP_LISTEN);
        fprintf(stderr, "[server] tcp listening on :%d nprobe=%d\n", port, g_nprobe);
    }

    struct epoll_event events[1024];
    int idle_spins = 0;
    for (;;) {
        int timeout = (g_busy_poll_us > 0 && idle_spins < 256) ? 0 : -1;
        int nfd = epoll_wait(g_epfd, events, 1024, timeout);
        if (nfd < 0) { if (errno == EINTR) continue; break; }
        if (nfd == 0) { idle_spins++; continue; }
        idle_spins = 0;

        for (int i = 0; i < nfd; i++) {
            Conn *c = (Conn *)events[i].data.ptr;
            switch (c->kind) {
            case K_TCP_LISTEN:
                for (;;) {
                    int cfd = accept4(c->fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
                    if (cfd < 0) break;
                    setup_client(cfd);
                }
                break;
            case K_UDS_LISTEN:
                for (;;) {
                    int afd = accept4(c->fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
                    if (afd < 0) break;
                    epoll_add(afd, K_UDS_CTRL);
                }
                break;
            case K_UDS_CTRL:
                for (;;) {
                    int cfd = recv_fd(c->fd);
                    if (cfd == -2) { close_conn(c); break; }
                    if (cfd < 0) break; /* EAGAIN */
                    setup_client(cfd);
                }
                break;
            default: /* K_CLIENT */
                if (events[i].events & (EPOLLHUP | EPOLLERR)) { close_conn(c); break; }
                if (events[i].events & EPOLLOUT) {
                    if (conn_flush(c) < 0) { close_conn(c); break; }
                    if (c->wlen == 0 && process_buffer(c) < 0) { close_conn(c); break; }
                }
                if (events[i].events & EPOLLIN) {
                    on_readable(c);
                }
                break;
            }
        }
    }
    return 0;
}
