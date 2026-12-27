# Optional multi-stage Dockerfile for standalone recalldb REST/MCP server (bundled SQLite)
# For Postgres mode, pass: --build-arg FEATURES="postgres,server"
FROM rust:1.85-bookworm AS builder
ARG FEATURES="sqlite,server"
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY migrations ./migrations
COPY src ./src
RUN cargo build --release --no-default-features --features "${FEATURES}" --bin recalldb

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/recalldb /usr/local/bin/recalldb
VOLUME ["/data"]
EXPOSE 8765
ENTRYPOINT ["recalldb", "serve", "--db", "/data/recalldb.sqlite", "--bind", "0.0.0.0:8765"]
