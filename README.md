<div align="center">

<h1>🧠 recalldb</h1>

<p>
  <strong><em>Zero-setup cross-session LLM memory engine in Rust</em></strong><br/>
  <sub>Bi-temporal knowledge graph · Hybrid vector + FTS5 search · Built-in Memory Explorer UI · REST API · MCP server</sub>
</p>

<p>
  <img src="https://img.shields.io/badge/Rust-2021_Edition-orange?style=for-the-badge&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/SQLite-Bundled_FTS5-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/PostgreSQL-pgvector_Optional-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/MCP-Stdio_2024--11--05-7C3AED?style=for-the-badge" alt="MCP" />
  <img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License" />
</p>

<p>
  <a href="#-why-recalldb"><strong>Why?</strong></a> ·
  <a href="#-architecture"><strong>Architecture</strong></a> ·
  <a href="#-setup--how-to-run"><strong>Setup &amp; Run</strong></a> ·
  <a href="#-memory-explorer-dashboard"><strong>Dashboard</strong></a> ·
  <a href="#-rest-api-reference"><strong>REST API</strong></a> ·
  <a href="#-integrate-into-your-chatbot"><strong>Chatbot Integration</strong></a> ·
  <a href="#-mcp-server"><strong>MCP</strong></a> ·
  <a href="#-configuration"><strong>Config</strong></a>
</p>

</div>

---

> ### **Every chat session shouldn't start from zero.**
> **`recalldb`** gives local and cloud LLM chatbots a **persistent, auditable memory backbone** — shipping either as an **embedded Rust crate** backed by bundled SQLite (`./recalldb.sqlite`), or as a **standalone binary** with a **REST API**, **built-in browser dashboard**, and **stdio MCP server**.
> No external database, no Docker, and no extra DLLs required for the default setup.

---

## ✨ Why recalldb?

<table>
  <tr>
    <td width="50%">
      <h3>⚡ Zero-Install Default</h3>
      Ships with <strong>bundled SQLite + FTS5</strong> (WAL mode), pure-Rust cosine vector search, and pure-Rust trigram fuzzy matching. One executable, one <code>.sqlite</code> file.
    </td>
    <td width="50%">
      <h3>🕸️ Bi-Temporal Knowledge Graph</h3>
      Facts are <strong>soft-invalidated, never overwritten</strong>. Tracks <code>valid_at</code>, <code>invalid_at</code>, <code>created_at</code>, and <code>expired_at</code> so both current and <code>as_of</code> historical queries work cleanly.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3>🔒 Local-First Privacy Routing</h3>
      Local regex detection tags <code>pii</code>, <code>financial</code>, and <code>secret</code> content automatically. Marking data <code>local_only</code> keeps it out of cloud LLM context bundles and cloud extraction.
    </td>
    <td width="50%">
      <h3>🖥️ Built-In Memory Explorer UI</h3>
      Open <code>http://127.0.0.1:8765/</code> to inspect your knowledge graph, filter/add/forget facts, browse episodes, edit profile blocks, and simulate context bundles — <strong>100% offline</strong>.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3>🧩 Dual-Mode LLM Access</h3>
      Passive <strong>token-bounded context injection</strong> (works even with small local models) <em>plus</em> <strong>5 active tools</strong> for tool-calling models and MCP clients.
    </td>
    <td width="50%">
      <h3>🛡️ Deterministic &amp; Auditable</h3>
      Every assembled context bundle is ranked with <strong>Reciprocal Rank Fusion (RRF)</strong>, hashed with <strong>SHA-256</strong>, and persisted to <code>context_snapshots</code> with citations.
    </td>
  </tr>
</table>

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A["💬 Chat Turn / Chunks"] --> B["📝 Append-Only Episodes\n(auto PII · financial · secret tags)"]
    B --> C["📋 compile_jobs Queue\n(async background worker)"]
    C --> D["⚙️ Memory Compiler\n(extract · entity resolve · ADD/CONFIRM/INVALIDATE)"]
    D --> E[("🗄️ Storage Backend (MemoryStore Trait)\nBundled SQLite + FTS5  OR  Postgres + pgvector")]
    B --> E
    E --> F["🔍 Hybrid Retriever\nVector Cosine + FTS5/FTS + 1–2 Hop Graph"]
    F --> G["⚖️ RRF Fusion + Privacy Filter\n(local_only exclusion · redaction · token budget)"]
    G --> H["📦 ContextBundle\nsystem_context · citations · SHA-256 hash"]
    H --> I["🤖 Local or Cloud LLM\n+ 5 Memory / MCP Tools"]
    H --> J["📜 context_snapshots\n(audit trail)"]
    I -->|"new reply / tool writes"| B
```

### Data Model (7 Tables)

| Table | Role |
| :--- | :--- |
| `episodes` | Immutable log of chat messages/events with `session_id`, `role`, `local_only`, `sensitivity` tags, optional embeddings, and FTS index. |
| `memory_blocks` | Pinned, agent-editable core memory blocks (e.g. `preferences`, `user_profile`) with `char_limit` and `version` tracking. |
| `entities` | Deduplicated graph nodes (`person`, `project`, `org`, `tech`, `file`, `concept`) matched via exact name, trigram similarity, and vector cosine similarity. |
| `facts` | Directed bi-temporal graph edges (`source_id` → `relation` → `target_id`) with `fact_text`, `confidence`, `source_trust`, `source_episodes` provenance, `valid_at`/`invalid_at`, and `created_at`/`expired_at`. |
| `chunks` | Stored document or code chunks (`source_uri`, `chunk_type`, `content`, `metadata`) indexed for hybrid vector + FTS retrieval. |
| `context_snapshots` | Audit log of assembled context bundles (`bundle_hash`, `token_count`, `system_context`, `citations`, `model_name`, `allow_cloud`). |
| `compile_jobs` | Background queue driving asynchronous extraction and conflict resolution (Postgres uses `FOR UPDATE SKIP LOCKED`; SQLite uses transactional claim). |

> [!TIP]
> **No embedding model?** Pass no embedder (`None` in Rust, or omit `--embed-url` / `--embed-model` in the CLI). `recalldb` works out of the box in pure **FTS5 + graph traversal** mode.

---

## 🎛️ Feature Modes

| Mode | Cargo Features | Best For | Storage |
| :--- | :--- | :--- | :--- |
| ![Embedded](https://img.shields.io/badge/Embedded-Default-10B981?style=flat-square) | `default` (`sqlite`) | Desktop apps, CLI tools, single-binary Rust chatbots | Single `.sqlite` file |
| ![Server](https://img.shields.io/badge/Standalone-Server_+_UI_+_MCP-7C3AED?style=flat-square) | `server` | Sidecar REST API, browser dashboard, MCP clients, non-Rust apps | Single `.sqlite` file |
| ![Postgres](https://img.shields.io/badge/Cloud-PostgreSQL-4169E1?style=flat-square) | `postgres` | Multi-user hosted Rust web backends | PostgreSQL + `pgvector` + `pg_trgm` |
| ![Full](https://img.shields.io/badge/Cloud_API-Postgres_+_Server-2563EB?style=flat-square) | `postgres,server` | Multi-user REST API + Explorer + MCP service | PostgreSQL + `pgvector` + `pg_trgm` |

---

## 🚀 Setup & How to Run

### Option 1 — Prebuilt Binary (Fastest, No Rust Needed)

Download the archive for your OS from **GitHub Releases**:
- Windows: `recalldb-windows-x86_64.zip` (`recalldb.exe`)
- Linux: `recalldb-linux-x86_64.tar.gz` (`recalldb`)
- macOS (Apple Silicon): `recalldb-macos-arm64.tar.gz` (`recalldb`)

Extract it and start the server:

```powershell
# Windows (PowerShell)
.\recalldb.exe serve --db .\recalldb.sqlite --bind 127.0.0.1:8765
```

```bash
# Linux / macOS
./recalldb serve --db ./recalldb.sqlite --bind 127.0.0.1:8765
```

This automatically creates `./recalldb.sqlite`, runs the embedded schema migrations, starts the REST API, and serves the Memory Explorer dashboard. Press `Ctrl+C` to stop cleanly.

### Option 2 — Build From Source

Requires Rust (`cargo` / `rustc` with `stable` toolchain):

```powershell
git clone <repo-url>
cd recalldb
cargo build --release --features server
.\target\release\recalldb.exe serve --db .\recalldb.sqlite --bind 127.0.0.1:8765
```

### Option 3 — Connect a Local LLM & Embedder (Automatic Graph Extraction)

Pass any OpenAI-compatible HTTP endpoint (Ollama, `llama-server`, LM Studio, vLLM, OpenAI, Groq, etc.):

```powershell
.\recalldb.exe serve `
  --db .\recalldb.sqlite `
  --bind 127.0.0.1:8765 `
  --api-key "my-secret" `
  --llm-url "http://127.0.0.1:8080/v1" `
  --llm-model "local-model" `
  --embed-url "http://127.0.0.1:11434/v1" `
  --embed-model "nomic-embed-text"
```

> [!NOTE]
> When `--llm-url` / `--llm-model` are on `localhost` or `127.0.0.1`, `recalldb` treats the provider as local so `local_only` compile jobs can run safely on-device.

### Option 4 — Docker

**Embedded SQLite container:**

```bash
docker build -t recalldb .
docker run -p 8765:8765 -v recalldb_data:/data recalldb
```

**PostgreSQL + `pgvector` container** *(requires a Postgres server with `pgvector` and `pg_trgm` enabled, e.g. `pgvector/pgvector:pg16`)*:

```bash
docker build --build-arg FEATURES="postgres,server" -t recalldb-pg .
docker run -p 8765:8765 -e DATABASE_URL="postgres://user:pass@host:5432/recalldb" recalldb-pg
```

---

## 🖥️ Memory Explorer Dashboard

While `recalldb serve` is running, open your browser to:

```text
http://127.0.0.1:8765/
```

The dashboard is bundled directly inside the `recalldb` binary with **zero external CDN dependencies** (works completely offline):

- **Top Scope Bar:** Switch `tenant_id`, `user_id`, optional Bearer `API key` (persisted in `localStorage`), toggle **History** (show superseded/expired facts), and click **Refresh**.
- **Live Stat Cards:** Counts for **Episodes**, **Entities**, **Active Facts**, **Expired Facts**, **Profile Blocks**, **Snapshots**, and **Pending Jobs**.
- **5 Interactive Tabs:**
  - **Graph** — interactive canvas knowledge graph (drag to pan, hover a node to inspect connected facts, color-coded by entity type, dashed edges for superseded facts).
  - **Facts** — search/filter facts, add new facts inline, or click **Forget** to soft-invalidate while keeping history.
  - **Episodes** — chronological session log with role pills, `local_only` and sensitivity tags, filter box, and inline **Log Episode** form (with optional **Compile** checkbox).
  - **Profile** — view, edit, and create pinned core memory blocks (`memory_blocks`).
  - **Test Context Search** — run a live `POST /v1/context` query and preview the exact `system_context`, token count, SHA-256 `bundle_hash`, and citation count.

---

## 📡 REST API Reference

When `--api-key` (or `RECALLDB_API_KEY`) is configured, include `Authorization: Bearer <key>` on all `/v1/*` requests.

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/` | Built-in **Memory Explorer** web UI |
| `GET` | `/health` | Health check & version |
| `GET` | `/v1/stats?tenant_id=...&user_id=...` | Memory counts (`episodes`, `entities`, `active_facts`, `expired_facts`, `memory_blocks`, `chunks`, `snapshots`, `pending_jobs`) |
| `GET` | `/v1/episodes?tenant_id=...&user_id=...&session_id=...&limit=200` | List episodes (optional `session_id` filter, max `limit` 500) |
| `POST` | `/v1/episodes` | Log a message/event (`enqueue_compile: true` queues background compilation) |
| `POST` | `/v1/context` | Build deterministic, privacy-filtered, token-bounded `ContextBundle` |
| `GET` | `/v1/graph?tenant_id=...&user_id=...&entity=...&depth=2&include_history=false` | Traverse connected graph edges around an entity (depth 1–4) |
| `GET` | `/v1/entities?tenant_id=...&user_id=...&limit=200` | List graph entities (max `limit` 500) |
| `GET` | `/v1/facts?tenant_id=...&user_id=...&include_history=false&limit=200` | List facts (max `limit` 500) |
| `POST` | `/v1/facts` | Explicitly store a fact in the memory graph |
| `DELETE` | `/v1/facts/{id}?tenant_id=...&user_id=...` | Soft-invalidate a fact (preserves bi-temporal history) |
| `GET` | `/v1/profile?tenant_id=...&user_id=...&allow_cloud=false` | List pinned core memory blocks |
| `PUT` | `/v1/profile` | Upsert a core memory block |
| `POST` | `/v1/chunks` | Store a pre-split document or code chunk |
| `DELETE` | `/v1/users/{tenant_id}/{user_id}` | Permanently delete all data for a user |

<details>
<summary><strong>🧪 Quick PowerShell &amp; <code>curl</code> examples</strong></summary>

<br/>

**PowerShell:**
```powershell
# Save a fact
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/v1/facts `
  -ContentType "application/json" `
  -Body '{"tenant_id":"local","user_id":"me","source":"User","relation":"prefers","target":"Rust","fact_text":"User prefers concise Rust examples."}'

# Query assembled context
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/v1/context `
  -ContentType "application/json" `
  -Body '{"tenant_id":"local","user_id":"me","query":"What language does the user prefer?","token_budget":800}'

# Check memory stats
Invoke-RestMethod "http://127.0.0.1:8765/v1/stats?tenant_id=local&user_id=me"
```

**curl:**
```bash
curl -X POST http://127.0.0.1:8765/v1/context \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer my-secret" \
  -d '{
    "tenant_id": "local",
    "user_id": "me",
    "session_id": "session_2",
    "query": "What language does the user prefer?",
    "token_budget": 1000,
    "target_is_cloud": false
  }'
```

</details>

---

## 🔌 Integrate Into Your Chatbot

Every integration follows the same **3-call turn lifecycle**:

| Step | When | Call | Effect |
| :---: | :--- | :--- | :--- |
| **1** | **Before LLM** | `log_episode` + `build_context` | Logs user turn and builds a token-bounded prompt block + citations |
| **2** | **LLM Call** | *(your model call)* | Injects `bundle.system_context` into system prompt (+ optional `memory.tool_schemas()`) |
| **3** | **After LLM** | `log_episode` + `enqueue_compile` | Saves reply & queues async extraction — zero added chat latency |

### 1️⃣ Async Rust Chatbot (`tokio` / `axum` / `actix`)

```toml
[dependencies]
# Zero-setup embedded SQLite (default)
recalldb = { path = "../recalldb" }

# Or multi-user PostgreSQL + pgvector
# recalldb = { path = "../recalldb", default-features = false, features = ["postgres"] }
```

```rust
use recalldb::{
    ContextRequest, EngineConfig, MemoryEngine, MemoryScope, NewEpisode, OpenAiCompatClient,
};
use std::sync::Arc;
use std::time::Duration;

// Open embedded SQLite (migrations run automatically)
let embedder = Some(Arc::new(OpenAiCompatClient::ollama("nomic-embed-text")) as Arc<_>);
let memory = MemoryEngine::open_sqlite("./data/recalldb.sqlite", EngineConfig::default(), embedder).await?;

// Spawn background graph compiler
let llm = Arc::new(OpenAiCompatClient::new("http://127.0.0.1:8080/v1", None, "local-model", true));
let _worker = memory.spawn_compiler_worker(llm.clone(), Some(llm), Duration::from_secs(2));

// Per-turn lifecycle
let scope = MemoryScope::new("default", "user_1");
let user_ep = memory
    .log_episode(NewEpisode::user(scope.clone(), session_id, user_message).with_local_only(!is_cloud))
    .await?;

let mut req = ContextRequest::new(scope.clone(), user_message, 1200);
req.session_id = Some(session_id.to_string());
req.target_is_cloud = is_cloud; // excludes `local_only` records from cloud LLMs
let bundle = memory.build_context(req).await?;

// Pass `bundle.system_context` in your system prompt and `memory.tool_schemas()` if tool-capable.
// Execute any returned tool call with:
// let out = memory.run_tool(&scope, is_cloud, !is_cloud, tool_name, tool_args).await?;

let bot_ep = memory
    .log_episode(NewEpisode::assistant(scope.clone(), session_id, assistant_reply).with_local_only(!is_cloud))
    .await?;
memory
    .enqueue_compile(&scope, session_id, &[user_ep.id, bot_ep.id], !is_cloud)
    .await?;
```

<details>
<summary><strong>2️⃣ Sync / Blocking Rust App (Desktop GUI / CLI)</strong></summary>

<br/>

Keep one `Arc<tokio::runtime::Runtime>` on your app state so the UI thread never blocks on background work:

```rust
let rt = Arc::new(tokio::runtime::Runtime::new()?);
let memory = rt.block_on(MemoryEngine::open_sqlite("./recalldb.sqlite", EngineConfig::default(), None))?;

// Before sending a message
let bundle = rt.block_on(memory.build_context(req))?;

// After receiving the reply (non-blocking)
let mem = memory.clone();
rt.spawn(async move {
    if let Ok(bot_ep) = mem.log_episode(NewEpisode::assistant(scope.clone(), &sid, &reply)).await {
        let _ = mem.enqueue_compile(&scope, &sid, &[user_ep_id, bot_ep.id], true).await;
    }
});
```

</details>

<details>
<summary><strong>3️⃣ Python, TypeScript, or Any Other Language</strong></summary>

<br/>

Run `recalldb serve` as a sidecar process and call `/v1/episodes`, `/v1/context`, `/v1/facts`, `/v1/graph`, and `/v1/profile` over HTTP.

</details>

---

## 🔌 MCP Server

`recalldb mcp` implements a **stdio JSON-RPC 2.0 MCP server** (protocol `2024-11-05`) exposing the exact 5 tools from `recalldb::tools`:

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

| Tool | Purpose |
| :--- | :--- |
| `memory_search` | Hybrid search over facts, past sessions, and ingested chunks (`include_history`, `token_budget`) |
| `graph_neighbors` | Traverse 1–3 hops around an entity name (`depth`, `include_history`) |
| `memory_remember` | Immediately store an explicit fact in the memory graph |
| `memory_forget` | Soft-invalidate a fact by UUID |
| `profile_update` | Replace text inside (or create) a pinned core memory block |

---

## ⚙️ Configuration

### CLI Flags & Environment Variables (`recalldb serve` / `recalldb mcp`)

| Flag | Env Var | Default | Description |
| :--- | :--- | :--- | :--- |
| `--db` | `RECALLDB_PATH` | `./recalldb.sqlite` | SQLite database file path |
| `--database-url` | `DATABASE_URL` | *(none)* | PostgreSQL connection URL (when built with `postgres` feature) |
| `--bind` | `RECALLDB_BIND` | `127.0.0.1:8765` | TCP bind address for `serve` |
| `--api-key` | `RECALLDB_API_KEY` | *(none)* | Optional Bearer token required on `/v1/*` routes |
| `--tenant` | `RECALLDB_TENANT` | `local` | Default `tenant_id` for `mcp` |
| `--user` | `RECALLDB_USER` | `default_user` | Default `user_id` for `mcp` |
| `--allow-cloud` | — | `false` | Use cloud-safe read scope in `mcp` (hides `local_only` records) |
| `--llm-url` | `RECALLDB_LLM_URL` | *(none)* | OpenAI-compatible chat base URL for background compiler |
| `--llm-model` | `RECALLDB_LLM_MODEL` | *(none)* | Compiler model name |
| `--llm-key` | `RECALLDB_LLM_KEY` | *(none)* | Compiler API key (optional) |
| `--embed-url` | `RECALLDB_EMBED_URL` | *(none)* | OpenAI-compatible embeddings base URL |
| `--embed-model` | `RECALLDB_EMBED_MODEL` | *(none)* | Pinned embedding model name |
| `--embed-key` | `RECALLDB_EMBED_KEY` | *(none)* | Embeddings API key (optional) |

### Embedded Library Defaults (`EngineConfig::default()`)

- `rrf_k = 60.0` · `candidate_limit = 20` · `graph_depth = 2`
- `max_facts_in_bundle = 20` · `max_episodes_in_bundle = 6` · `max_chunks_in_bundle = 6`
- `entity_trgm_threshold = 0.72` · `entity_vec_threshold = 0.88`
- `auto_tag_sensitivity = true` · `save_snapshots = true` · `max_compile_attempts = 3`
- `cloud_blocked_labels = ["secret", "financial"]`

---

## 🔒 Privacy & Security Notes

- Every read and write requires a `MemoryScope { tenant_id, user_id }`.
- Automatic local regex detection tags `pii` (emails, SSNs, phone numbers), `financial` (card numbers), and `secret` (common API key prefixes), and redacts denied labels inline when building cloud context bundles.
- `local_only` records are excluded from context bundles sent to cloud models and from cloud compiler/embedder providers.
- `DELETE /v1/users/{tenant_id}/{user_id}` permanently deletes all rows for that user across all 7 tables in a single transaction.

---

## 📌 Current Scope & Limitations

- **SQLite vector search** uses an exact pure-Rust cosine scan over packed `f32` blobs (fast for personal/small-team graphs; use the `postgres` + `pgvector` HNSW backend for very large datasets).
- **Document & code chunking** is caller-side — `ingest_chunk` / `POST /v1/chunks` store chunks you split beforehand.
- **Compiler & embedder client** (`OpenAiCompatClient`) expects OpenAI-compatible `/v1/chat/completions` and `/v1/embeddings` endpoints; custom providers can implement the `LlmProvider` / `EmbedProvider` traits in Rust.
- **MCP transport** currently implements `stdio` (JSON-RPC 2.0).
- **CORS** in `recalldb serve` defaults to permissive (intended for localhost use); place behind a reverse proxy or tighten CORS before public internet exposure.
- **PostgreSQL backend** compiles cleanly in CI; live database tests currently run against bundled SQLite (`tests/sqlite_e2e.rs`).

---

## 🧪 Development

```powershell
# Run default SQLite unit + live E2E tests
cargo test --all-targets

# Check standalone server + Memory Explorer UI (SQLite)
cargo check --features server --all-targets

# Check optional PostgreSQL + pgvector backend
cargo check --no-default-features --features postgres,server --all-targets

# Run runnable example
cargo run --example chatbot_integration
```

---

<div align="center">

<sub>MIT License — see <a href="LICENSE">LICENSE</a> · Built with 🦀 Rust</sub>

</div>
