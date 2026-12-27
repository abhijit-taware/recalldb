# recalldb

Zero-setup cross-session LLM memory engine in Rust with a bi-temporal knowledge graph, hybrid retrieval, REST API, and MCP server.

Ships with **bundled SQLite** (`FTS5` + pure-Rust cosine vector search + deterministic BFS graph traversal) by default so your app and memory graph run out of a single executable and one `.sqlite` file—no PostgreSQL, Docker, or external DLLs required.

Optionally enable:
- `features = ["postgres"]` for multi-user PostgreSQL + `pgvector` deployments.
- `features = ["server"]` for the standalone `recalldb` CLI binary (`serve` REST API + `mcp` stdio server).

## Features

- **Zero-install embedded SQLite default** (`MemoryEngine::open_sqlite("./recalldb.sqlite", ...)`)
- **Optional PostgreSQL + `pgvector` backend** (`MemoryEngine::new_postgres(pool, ...)`)
- **Standalone REST API & MCP server binary** (`features = ["server"]`)
- **Append-only episodes & audit snapshots** (`episodes`, `context_snapshots` with SHA-256 `bundle_hash`, automatic local PII/secret tagging & redaction)
- **Bi-temporal memory graph** (`entities`, `facts` with `valid_at` / `invalid_at` / `created_at` / `expired_at` soft invalidation & `as_of` point-in-time queries)
- **Agent-editable core memory** (`memory_blocks` with `char_limit` and `version`)
- **Hybrid retrieval** (cosine vector + FTS5/FTS + 1–2 hop graph traversal fused with deterministic RRF)
- **Background compiler worker** (local & cloud LLMs via OpenAI-compatible HTTP endpoints: Ollama, `llama-server`, LM Studio, vLLM, OpenAI, Groq, etc.)
- **Multi-user isolation & `local_only` cloud-routing guard**
- **5 LLM tool schemas & dispatcher** (`memory_search`, `graph_neighbors`, `memory_remember`, `memory_forget`, `profile_update`)

---

## Integration Guide: Custom Chatbots

Every integration follows the same **3-call turn lifecycle**:

1. **Before calling the LLM:** call `log_episode` (user message) + `build_context` (returns a token-bounded `system_context` block, `citations`, and deterministic `bundle_hash`).
2. **Call your LLM:** inject `bundle.system_context` into your system prompt (and optionally pass `memory.tool_schemas()` if the model supports tool calling).
3. **After the reply completes:** call `log_episode` (assistant reply) + `enqueue_compile` so graph extraction and conflict resolution run asynchronously without adding chat latency.

### A. Embedded inside an async Rust chatbot (`tokio` / `axum` / `actix`)

Add to `Cargo.toml`:

```toml
[dependencies]
# Zero-setup embedded SQLite (default)
recalldb = { path = "../recalldb" }

# Or multi-user PostgreSQL + pgvector
# recalldb = { path = "../recalldb", default-features = false, features = ["postgres"] }
```

Initialize once at startup and wrap your chat handler:

```rust
use recalldb::{
    ContextRequest, EngineConfig, MemoryEngine, MemoryScope, NewEpisode, OpenAiCompatClient,
};
use std::sync::Arc;
use std::time::Duration;

// 1. Open database (migrations run automatically)
// Pass `embedder = None` for pure FTS5 + graph mode with zero embedding model needed.
let embedder = Some(Arc::new(OpenAiCompatClient::ollama("nomic-embed-text")) as Arc<_>);
let memory = MemoryEngine::open_sqlite("./data/recalldb.sqlite", EngineConfig::default(), embedder).await?;

// 2. Spawn background graph compiler (points at any OpenAI-compatible endpoint)
let llm = Arc::new(OpenAiCompatClient::new("http://127.0.0.1:8080/v1", None, "local-model", true));
let _worker = memory.spawn_compiler_worker(llm.clone(), Some(llm), Duration::from_secs(2));

// 3. Inside your chat turn handler
let scope = MemoryScope::new("default", "user_1");
let user_ep = memory
    .log_episode(NewEpisode::user(scope.clone(), session_id, user_message).with_local_only(!is_cloud))
    .await?;

let mut req = ContextRequest::new(scope.clone(), user_message, 1200);
req.session_id = Some(session_id.to_string());
req.target_is_cloud = is_cloud; // hides `local_only` facts/episodes from cloud LLMs
let bundle = memory.build_context(req).await?;

// Inject `bundle.system_context` into your system prompt and call your LLM...
// If the model returns a tool call:
// let result = memory.run_tool(&scope, is_cloud, !is_cloud, tool_name, tool_args).await?;

let bot_ep = memory
    .log_episode(NewEpisode::assistant(scope.clone(), session_id, assistant_reply).with_local_only(!is_cloud))
    .await?;
memory
    .enqueue_compile(&scope, session_id, &[user_ep.id, bot_ep.id], !is_cloud)
    .await?;
```

See the runnable example in [`examples/chatbot_integration.rs`](examples/chatbot_integration.rs) and the end-to-end test in [`tests/sqlite_e2e.rs`](tests/sqlite_e2e.rs).

### B. Embedded inside a sync / blocking Rust app (desktop GUI / CLI)

Keep one `Arc<tokio::runtime::Runtime>` on your app state so the UI thread never blocks on background compilation:

```rust
let rt = Arc::new(tokio::runtime::Runtime::new()?);
let memory = rt.block_on(MemoryEngine::open_sqlite("./recalldb.sqlite", EngineConfig::default(), None))?;

// Before sending a message
let bundle = rt.block_on(memory.build_context(req))?;

// After receiving the reply (non-blocking background write + enqueue)
let mem = memory.clone();
rt.spawn(async move {
    if let Ok(bot_ep) = mem.log_episode(NewEpisode::assistant(scope.clone(), &sid, &reply)).await {
        let _ = mem.enqueue_compile(&scope, &sid, &[user_ep_id, bot_ep.id], true).await;
    }
});
```

### C. Integrating from Python, TypeScript, or any other language

Run `recalldb` as a standalone sidecar server (see below) and call its REST API over `http://127.0.0.1:8765`—no Rust code required in your chatbot.

---

## Standalone Service

Build the single self-contained binary:

```powershell
cargo build --release --features server
```

*(Or download a prebuilt binary from GitHub Releases.)*

### 1. HTTP REST API (`recalldb serve`)

```powershell
./target/release/recalldb serve --db ./recalldb.sqlite --bind 127.0.0.1:8765
```

With optional background graph compiler, embedder, and Bearer auth:

```powershell
./target/release/recalldb serve `
  --db ./recalldb.sqlite `
  --bind 127.0.0.1:8765 `
  --api-key "your-secret-key" `
  --llm-url "http://127.0.0.1:8080/v1" `
  --llm-model "local-model" `
  --embed-url "http://127.0.0.1:11434/v1" `
  --embed-model "nomic-embed-text"
```

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check and version |
| `POST` | `/v1/episodes` | Log a message/event (`enqueue_compile: true` queues extraction) |
| `POST` | `/v1/context` | Build deterministic, token-bounded cross-session context + citations |
| `GET` | `/v1/graph?tenant_id=...&user_id=...&entity=...&depth=2&include_history=false` | Query connected graph edges around an entity |
| `POST` | `/v1/facts` | Explicitly store a fact in the memory graph |
| `DELETE` | `/v1/facts/{id}?tenant_id=...&user_id=...` | Soft-invalidate a fact (preserves bi-temporal history) |
| `GET` | `/v1/profile?tenant_id=...&user_id=...` | List pinned core memory blocks |
| `PUT` | `/v1/profile` | Upsert a core memory block |
| `POST` | `/v1/chunks` | Ingest a document or code chunk |
| `DELETE` | `/v1/users/{tenant_id}/{user_id}` | Permanently erase all user data (GDPR) |

Example `POST /v1/context` request:

```bash
curl -X POST http://127.0.0.1:8765/v1/context \
  -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "default",
    "user_id": "user_1",
    "session_id": "session_2",
    "query": "What database does my project use?",
    "token_budget": 1000,
    "target_is_cloud": false
  }'
```

*(When `--api-key` or `RECALLDB_API_KEY` is set, include `-H "Authorization: Bearer <key>"` on all `/v1/*` requests.)*

### 2. Stdio MCP Server (`recalldb mcp`)

Connect Claude Desktop, Cursor, or any MCP-compatible client directly to the same memory graph:

```json
{
  "mcpServers": {
    "recalldb": {
      "command": "/path/to/recalldb",
      "args": ["mcp", "--db", "/path/to/recalldb.sqlite", "--tenant", "local", "--user", "me"]
    }
  }
}
```

Exposed MCP tools: `memory_search`, `graph_neighbors`, `memory_remember`, `memory_forget`, and `profile_update`.

### 3. Docker & Multi-User PostgreSQL Mode

Default embedded SQLite container:

```bash
docker build -t recalldb .
docker run -p 8765:8765 -v recalldb_data:/data recalldb
```

PostgreSQL + `pgvector` mode (for hosted multi-user deployments):

```bash
docker build --build-arg FEATURES="postgres,server" -t recalldb-pg .
docker run -p 8765:8765 -e DATABASE_URL="postgres://user:pass@host:5432/recalldb" recalldb-pg
```

---

## Development & Release

```powershell
cargo test --all-targets
cargo check --features server --all-targets
cargo check --no-default-features --features postgres,server --all-targets
```

- **crates.io:** update `repository` in `Cargo.toml`, then run `cargo publish --dry-run` → `cargo publish`.
- **GitHub Releases:** push a `v*` tag (e.g. `git tag v0.2.0 && git push origin v0.2.0`). `.github/workflows/release.yml` runs the full test/check gate first, then builds and attaches Windows, Linux, and macOS release archives automatically.

## License

MIT — see [LICENSE](LICENSE).
