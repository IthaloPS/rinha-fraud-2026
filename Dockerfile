# syntax=docker/dockerfile:1

# ---------- build stage: compile + preprocess the dataset ----------
FROM debian:bookworm-slim AS builder

ARG NUM_CLUSTERS=4096
ARG KMEANS_ITERS=15
ARG REFS_URL=https://raw.githubusercontent.com/zanfranceschi/rinha-de-backend-2026/main/resources/references.json.gz

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libc6-dev zlib1g-dev libgomp1 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY src/ ./src/

# Compile (AVX2 targeted explicitly; the test machine is Haswell which has it).
RUN gcc -O3 -mavx2 -mtune=generic -fopenmp -o preprocess src/preprocess.c -lz -lm && \
    gcc -O3 -mavx2 -mtune=generic -o server src/server.c -lm

# Fetch the official reference dataset and build the IVF index.
RUN curl -fsSL "$REFS_URL" -o references.json.gz && \
    ./preprocess references.json.gz index.bin ${NUM_CLUSTERS} ${KMEANS_ITERS} && \
    rm -f references.json.gz && \
    ls -lh index.bin

# ---------- runtime stage ----------
FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /build/server  /app/server
COPY --from=builder /build/index.bin /app/index.bin

ENV PORT=8080
ENV NPROBE=32
EXPOSE 8080
ENTRYPOINT ["/app/server", "/app/index.bin"]
