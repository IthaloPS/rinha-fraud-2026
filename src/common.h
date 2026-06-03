#ifndef RINHA_COMMON_H
#define RINHA_COMMON_H

#include <stdint.h>

/*
 * Shared definitions between the preprocessor (build time) and the server
 * (runtime). The reference vectors are quantized to int16 using a fixed scale
 * so that distances can be computed in integer arithmetic with SIMD while
 * preserving the 4-decimal precision of the official dataset exactly.
 */

#define DIM 14               /* logical dimensions */
#define DIMP 16              /* physical stride (padded for clean AVX2 loads) */
#define SCALE 10000          /* value * 10000 -> int16 (range -10000..10000) */
#define SENTINEL_F (-1.0f)   /* used for indices 5 and 6 when no history */
#define SENTINEL_Q (-10000)  /* sentinel in quantized space */
#define KNN 5                /* k for the k-NN vote */
#define FRAUD_THRESHOLD 0.6f /* approved = score < 0.6 */

#define INDEX_MAGIC 0x52484E41u /* "RNHA" little-endian */
#define INDEX_VERSION 1u

/* Normalization constants (resources/normalization.json - fixed for edition). */
#define MAX_AMOUNT 10000.0
#define MAX_INSTALLMENTS 12.0
#define AMOUNT_VS_AVG_RATIO 10.0
#define MAX_MINUTES 1440.0
#define MAX_KM 1000.0
#define MAX_TX_COUNT_24H 20.0
#define MAX_MERCHANT_AVG_AMOUNT 10000.0

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n;            /* number of reference vectors */
    uint32_t dim;          /* == DIM */
    uint32_t num_clusters; /* K for the IVF index */
    int32_t  scale;        /* == SCALE */
    uint32_t reserved[10];
} IndexHeader;

/*
 * On-disk / mmap layout (all sections tightly packed, in this order):
 *   IndexHeader header;
 *   float    centroids[num_clusters * DIMP];     // routing, scaled space (padded)
 *   uint32_t cluster_offset[num_clusters + 1];   // prefix sums into vectors[]
 *   int16_t  vectors[n * DIMP];                   // reordered by cluster (padded)
 *   uint8_t  labels[n];                           // 1 = fraud, 0 = legit
 */

#endif /* RINHA_COMMON_H */
