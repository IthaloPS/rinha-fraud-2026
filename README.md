# Rinha de Backend 2026 — Fraud Detection (C + FD-passing LB + IVF)

Fraud-detection API for the [Rinha de Backend 2026](https://github.com/zanfranceschi/rinha-de-backend-2026)
challenge. For each transaction it builds a 14-dimension vector, finds the 5
nearest neighbors among 3,000,000 labeled reference vectors and votes:
`approved = (frauds_among_5 / 5) < 0.6`.

## Approach

- **Language:** C, no framework. A single-threaded, non-blocking `epoll` server
  per instance — the request is CPU-bound, so one worker per container avoids
  lock/scheduling overhead under the 1-CPU budget.
- **Index (built once, at image build time):** the reference dataset is parsed,
  quantized to `int16` (`value * 10000`, which preserves the dataset's 4-decimal
  precision *exactly* and lets distances run in integer SIMD), and indexed with
  an **IVF** (inverted file via k-means, `K=4096`). At query time we route to the
  `NPROBE` nearest clusters and scan only those — ~100× fewer distance
  computations than brute force. Calibration over 5,000 perturbed queries shows
  **0 decision disagreements** vs exact brute-force k-NN from `nprobe=16` up
  (default `24`, for margin), at ~0.09 ms/query vs ~9.6 ms/query for brute force.
- **Distance:** squared Euclidean over 14 dims, padded to 16 lanes for clean
  AVX2 (`_mm256_madd_epi16`), int64 accumulation. Scalar fallback included.
- **FD-passing load balancer (`fdlb`):** the LB `accept()`s the client TCP
  connection and hands the **socket fd itself** to an API worker over a Unix
  `SOCK_SEQPACKET` socket via `SCM_RIGHTS`, round-robin. After the handoff the
  worker talks to the client directly — there is **no proxy hop**, no request
  copy, no second TCP connection. (`api2` even runs with `network_mode: none`;
  its only contact with the outside world is the passed fd.)
- **Latency engineering:**
  - `mmap` + prefault + `mlock` of the whole index, plus `MADV_HUGEPAGE` — the
    request path never takes a page fault or a TLB miss storm.
  - Pre-allocated **connection pool** (no `malloc`/`free` on the hot path).
  - `TCP_NODELAY` + `TCP_QUICKACK` on client sockets, optional `SO_BUSY_POLL`.
  - **`cpuset` core pinning** per container to remove cross-core scheduling
    jitter (the dominant source of p99 tail under load).
- **Memory:** the index (~99 MB) is `mmap`ed read-only; resident per-container
  footprint stays ~15 MB plus the (reclaimable) index page cache.

## Resource budget (sum ≤ 1 CPU / 350 MB)

| service | cpus | memory | cpuset |
|---|---|---|---|
| api1 | 0.35 | 165 MB | 0 |
| api2 | 0.35 | 165 MB | 1 |
| lb (fdlb) | 0.30 | 20 MB | 2,3 |
| **total** | **1.00** | **350 MB** | |

## Measured performance

- **Compute only** (parse + vectorize + IVF search, AVX2), `nprobe=24`:
  **~0.09 ms/query**, 0% decision disagreement vs exact k-NN.
- **End-to-end** through the FD-passing LB (local Docker/WSL2, non-saturating):
  median ~0.29 ms, min ~0.12 ms, p95 ~0.83 ms — the bulk of which is WSL2/bridge
  overhead that does not exist on dedicated, cpuset-pinned cores.

## Layout

```
src/common.h       shared index format + constants
src/preprocess.c   build-time: decompress, quantize, k-means/IVF, write index.bin
src/server.c       runtime: epoll server, vectorization, IVF k-NN, fd-recv mode
src/fdlb.c         FD-passing load balancer (SCM_RIGHTS over unix sockets)
src/bench.c        offline nprobe calibration / per-query latency
Dockerfile         multi-stage: compile + build index -> slim runtime (server + fdlb)
docker-compose.yml          submission topology (public image)
docker-compose.build.yml    local build + test topology
```

## Build & run locally

```bash
docker compose -f docker-compose.build.yml up --build
# then:
curl localhost:9999/ready
curl -X POST localhost:9999/fraud-score -d @resources/example-payloads-single.json
```

## Tuning (env)

- `NPROBE` — clusters probed per query. Higher = more accurate, slower. Default `24`.
- `EPOLL_BUSY_POLL_US` — per-socket `SO_BUSY_POLL` window (µs); `0` disables.
- `CONN_POOL_CAP` — pre-allocated connection slots.
- `K` / k-means iterations are `Dockerfile` build args (`NUM_CLUSTERS`, `KMEANS_ITERS`).

## License

MIT — see [LICENSE](./LICENSE).
