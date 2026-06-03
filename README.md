# Rinha de Backend 2026 — Fraud Detection (C + nginx + IVF)

Fraud-detection API for the [Rinha de Backend 2026](https://github.com/zanfranceschi/rinha-de-backend-2026)
challenge. For each transaction it builds a 14-dimension vector, finds the 5
nearest neighbors among 3,000,000 labeled reference vectors and votes:
`approved = (frauds_among_5 / 5) < 0.6`.

## Approach

- **Language:** C, no framework. A single-threaded, non-blocking `epoll` HTTP
  server per instance — the request compute is CPU-bound, so one worker per
  container avoids lock/scheduling overhead under the 1-CPU budget.
- **Index (built once, at image build time):** the reference dataset is parsed,
  quantized to `int16` (`value * 10000`, which preserves the dataset's 4-decimal
  precision *exactly* and lets distances run in integer SIMD), and indexed with
  an **IVF** (inverted file via k-means, `K=4096`). At query time we route to the
  `NPROBE` nearest clusters and scan only those — ~100× fewer distance
  computations than brute force. Calibration over 4,000 perturbed queries shows
  **0 decision disagreements** vs exact brute-force k-NN from `nprobe=16` up
  (default is `32`, for margin), at ~0.1 ms/query vs ~10 ms/query for brute
  force.
- **Distance:** squared Euclidean over 14 dims, padded to 16 lanes for clean
  AVX2 (`_mm256_madd_epi16`), int64 accumulation. Scalar fallback included.
- **Memory:** the index (~99 MB) is `mmap`ed read-only and `MAP_SHARED`, so the
  page cache is shared across both API instances and is reclaimable — it never
  pins anonymous memory.
- **Load balancer:** nginx, plain round-robin, no business logic.

## Resource budget (sum ≤ 1 CPU / 350 MB)

| service | cpus | memory |
|---|---|---|
| api1 | 0.40 | 150 MB |
| api2 | 0.40 | 150 MB |
| lb (nginx) | 0.20 | 32 MB |
| **total** | **1.00** | **332 MB** |

## Layout

```
src/common.h       shared index format + constants
src/preprocess.c   build-time: decompress, quantize, k-means/IVF, write index.bin
src/server.c       runtime: epoll HTTP server, vectorization, IVF k-NN search
Dockerfile         multi-stage: compile + build index -> slim runtime
docker-compose.yml          submission topology (public image)
docker-compose.build.yml    local build + test topology
nginx.conf
```

## Build & run locally

```bash
docker compose -f docker-compose.build.yml up --build
# then:
curl localhost:9999/ready
curl -X POST localhost:9999/fraud-score -d @resources/example-payloads-single.json
```

## Tuning

- `NPROBE` (env): clusters probed per query. Higher = more accurate, slower.
  Default `32`. `K` and k-means iterations are `Dockerfile` build args
  (`NUM_CLUSTERS`, `KMEANS_ITERS`).

## License

MIT — see [LICENSE](./LICENSE).
