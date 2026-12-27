# recalldb

Embedded cross-session LLM memory engine for Rust chatbots—and standalone REST + MCP server.

Ships with **zero-setup bundled SQLite** (`FTS5` + pure-Rust cosine vector search + deterministic BFS graph traversal) by default so your app and memory graph run out of a single executable and one `.sqlite` file—no PostgreSQL, Docker, or external DLLs required.

Optionally enable `features = ["postgres"]` for multi-user PostgreSQL + `pgvector` server deployments, and `features = ["server"]` for the standalone `recalldb` CLI binary (`serve` REST API + `mcp` stdio server).

## Features

- **Zero-install embedded SQLite default** (`MemoryEngine::open_sqlite("./recalldb.sqlite", ...)`)
- **Optional PostgreSQL + `pgvector` backend** (`MemoryEngine::new_postgres(pool, ...)`)
- **Standalone REST API & MCP server binary** (`features = ["server"]`)
- **Append-only episodes & audit snapshots** (`episodes`, `context_snapshots` with SHA-256 `bundle_hash`, automatic local PII/secret tagging & redaction)
- **Bi-temporal memory graph** (`entities`, `facts` with `valid_at` / `invalid_at` / `created_at` / `expired_at` soft invalidation)
- **Agent-editable core memory** (`memory_blocks` with `char_limit` and `version`)
- **Hybrid retrieval** (cosine vector + FTS5/FTS + 1–2 hop graph traversal fused with deterministic RRF)
- **Background compiler worker** (local & cloud LLMs via OpenAI-compatible HTTP endpoints: Ollama, `llama-server`, LM Studio, vLLM, OpenAI, Groq, etc.)
- **Multi-user isolation & `local_only` cloud-routing guard**
- **5 LLM tool schemas & dispatcher** (`memory_search`, `graph_neighbors`, `memory_remember`, `memory_forget`, `profile_update`)

## 1. Use as an embedded Rust crate

Default (zero-setup embedded SQLite):

```toml
[dependencies]
recalldb = { path = "../recalldb" }
```

Multi-user PostgreSQL + `pgvector`:

```toml
[dependencies]
recalldb = { path = "../recalldb", default-features = false, features = ["postgres"] }
```

```powershell
cargo run --example chatbot_integration
cargo test --all-targets
```

## 2. Run as a standalone REST API or MCP server

Build the single self-contained binary:

```powershell
cargo build --release --features server
```

Start the local HTTP REST API:

```powershell
./target/release/recalldb serve --db ./recalldb.sqlite --bind 127.0.0.1:8765
```

Endpoints:
- `GET    /health`
- `POST   /v1/episodes`
- `POST   /v1/context`
- `GET    /v1/graph?tenant_id=...&user_id=...&entity=...&depth=2&include_history=false`
- `POST   /v1/facts`
- `DELETE /v1/facts/{id}?tenant_id=...&user_id=...`
- `GET    /v1/profile?tenant_id=...&user_id=...`
- `PUT    /v1/profile`
- `POST   /v1/chunks`
- `DELETE /v1/users/{tenant_id}/{user_id}`

Optional flags: `--api-key`, `--llm-url` / `--llm-model` (background graph compiler), `--embed-url` / `--embed-model`.

Run as a **stdio MCP server** (for Claude Desktop, Cursor, or any MCP client):

```json
{
  "mcpServers": {
    "recalldb": {
      "command": "D:/PROJECTS/LocalAI/recalldb/target/release/recalldb.exe",
      "args": ["mcp", "--db", "D:/PROJECTS/LocalAI/recalldb.sqlite", "--tenant", "local", "--user", "me"]
    }
  }
}
```

## 3. Publish / ship independently

- **crates.io**: update `repository` in `Cargo.toml`, then run `cargo publish --dry-run` → `cargo publish`.
- **GitHub Releases**: push a tag like `v0.2.0` to trigger `.github/workflows/release.yml`, which builds Windows, Linux, and macOS binaries automatically.
- **Docker**: `docker build -t recalldb .` (or `--build-arg FEATURES="postgres,server"` for Postgres mode).

## License

MIT — see [LICENSE](LICENSE).
