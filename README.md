<div align="center">

<h1>🧠 recalldb</h1>

<p>
  <strong><em>Zero-setup cross-session LLM memory engine in Rust</em></strong><br/>
  <sub>Bi-temporal knowledge graph · Hybrid vector + FTS5 search · REST API · MCP server</sub>
</p>

<p>
  <img src="https://img.shields.io/badge/Rust-2021_Edition-orange?style=for-the-badge&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/SQLite-Bundled_FTS5-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/PostgreSQL-pgvector_Optional-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/MCP-Stdio_Server-7C3AED?style=for-the-badge" alt="MCP" />
  <img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License" />
</p>

<p>
  <a href="#-why-recalldb"><strong>Why?</strong></a> ·
  <a href="#-architecture"><strong>Architecture</strong></a> ·
  <a href="#-integrate-into-your-chatbot"><strong>Integration</strong></a> ·
  <a href="#-standalone-service"><strong>REST &amp; MCP</strong></a> ·
  <a href="#-docker--postgres"><strong>Docker</strong></a> ·
  <a href="#-release--development"><strong>Release</strong></a>
</p>

</div>

---

> ### **Every chat session shouldn't start from zero.**
> **`recalldb`** gives your local or cloud LLM chatbots a **persistent, auditable brain** — shipping as a **single embedded Rust crate** with bundled SQLite (`./recalldb.sqlite`), *or* as a **standalone REST + MCP server binary**.
> No Docker, no external database, and no extra DLLs required.

---

## ✨ Why recalldb?

<table>
  <tr>
    <td width="50%">
      <h3>⚡ Zero-Install Default</h3>
      Ships with <strong>bundled SQLite + FTS5</strong> and pure-Rust cosine vector search. One executable, one <code>.sqlite</code> file — ready to ship anywhere.
    </td>
    <td width="50%">
      <h3>🕸️ Bi-Temporal Knowledge Graph</h3>
      Facts are <strong>soft-invalidated, never overwritten</strong>. Track <code>valid_at</code>, <code>invalid_at</code>, <code>created_at</code>, and <code>expired_at</code> for full timeline &amp; <code>as_of</code> queries.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3>🔒 Local-First Privacy Routing</h3>
      Automatic local <strong>PII / financial / secret tagging</strong> and redaction. Flag turns as <code>local_only</code> so sensitive context never reaches cloud LLMs.
    </td>
    <td width="50%">
      <h3>🔌 Works With Any LLM</h3>
      Compatible with <strong>Ollama</strong>, <strong>llama-server</strong>, <strong>LM Studio</strong>, <strong>vLLM</strong>, <strong>OpenAI</strong>, <strong>Groq</strong>, and any OpenAI-compatible API.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3>🧩 Dual-Mode Access</h3>
      Passive <strong>token-bounded context injection</strong> (works even on small local models) <em>plus</em> <strong>5 active LLM tools</strong> ready for tool-calling &amp; MCP clients.
    </td>
    <td width="50%">
      <h3>🛡️ Deterministic &amp; Auditable</h3>
      Every assembled context bundle is hashed with <strong>SHA-256</strong> and saved to <code>context_snapshots</code> with full provenance citations.
    </td>
  </tr>
</table>

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A["💬 Chat Turn / Docs / Code"] --> B["📝 Append-Only Episodes\n(auto PII & secret tagging)"]
    B --> C["⚙️ Async Graph Compiler\n(extract · dedupe · invalidate)"]
    C --> D[("🗄️ SQLite FTS5 + Vectors\n(or Postgres + pgvector)")]
    D --> E["🔍 Hybrid Retriever\nVector + BM25 + 1–2 Hop Graph"]
    E --> F["⚖️ RRF Fusion + Privacy Filter\n(deterministic token budget)"]
    F --> G["📦 ContextBundle\nsystem_context · citations · SHA-256"]
    G --> H["🤖 Local or Cloud LLM\n+ 5 Memory / MCP Tools"]
    H -->|"new reply / tool writes"| B
```

> [!TIP]
> **No embedding model?** Pass `embedder = None` — `recalldb` runs cleanly in pure **FTS5 + graph traversal** mode with zero external model calls.

---

## 🚀 Feature Modes

| Mode | Cargo Features | Best For | Storage |
| :--- | :--- | :--- | :--- |
| ![Embedded](https://img.shields.io/badge/Embedded-Default-10B981?style=flat-square) | `default` (`sqlite`) | Desktop apps, CLI tools, single-binary Rust chatbots | Single `.sqlite` file |
| ![Server](https://img.shields.io/badge/Standalone-Server_+_MCP-7C3AED?style=flat-square) | `server` | Python/TS chatbots, Cursor, Claude Desktop, sidecar use | Single `.sqlite` file |
| ![Postgres](https://img.shields.io/badge/Cloud-PostgreSQL-4169E1?style=flat-square) | `postgres` | Multi-user hosted web apps & teams | PostgreSQL + `pgvector` |
| ![Full](https://img.shields.io/badge/Cloud_API-Postgres_+_Server-2563EB?style=flat-square) | `postgres,server` | Scalable REST/MCP microservice | PostgreSQL + `pgvector` |

---

## 🔌 Integrate Into Your Chatbot

Every integration uses the same **3-call turn lifecycle**:

| Step | When | Call | What Happens |
| :---: | :--- | :--- | :--- |
| **1** | **Before LLM** | `log_episode` + `build_context` | Logs user turn, retrieves cross-session memory, returns token-bounded prompt + citations |
| **2** | **LLM Call** | *(your model call)* | Injects `bundle.system_context` into system prompt + optional `memory.tool_schemas()` |
| **3** | **After LLM** | `log_episode` + `enqueue_compile` | Logs reply & queues async graph extraction — **zero added chat latency** |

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

// Open embedded SQLite DB (migrations run automatically!)
let embedder = Some(Arc::new(OpenAiCompatClient::ollama("nomic-embed-text")) as Arc<_>);
let memory = MemoryEngine::open_sqlite("./data/recalldb.sqlite", EngineConfig::default(), embedder).await?;

// Spawn background graph compiler (any OpenAI-compatible local or cloud LLM)
let llm = Arc::new(OpenAiCompatClient::new("http://127.0.0.1:8080/v1", None, "local-model", true));
let _worker = memory.spawn_compiler_worker(llm.clone(), Some(llm), Duration::from_secs(2));

// Per-turn lifecycle
let scope = MemoryScope::new("default", "user_1");
let user_ep = memory
    .log_episode(NewEpisode::user(scope.clone(), session_id, user_message).with_local_only(!is_cloud))
    .await?;

let mut req = ContextRequest::new(scope.clone(), user_message, 1200);
req.session_id = Some(session_id.to_string());
req.target_is_cloud = is_cloud; // auto-hides `local_only` context from cloud LLMs
let bundle = memory.build_context(req).await?;

// Inject `bundle.system_context` into your LLM system prompt...
// Execute tool calls with:
// memory.run_tool(&scope, is_cloud, !is_cloud, tool_name, tool_args).await?;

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

</details>

<details>
<summary><strong>3️⃣ Python, TypeScript, or Any Other Language</strong></summary>

<br/>

Run `recalldb serve` as a local sidecar and call the REST API over `http://127.0.0.1:8765` — zero Rust code required in your app.

</details>

---

## 🌐 Standalone Service

Build a single self-contained binary:

```powershell
cargo build --release --features server
```

> [!NOTE]
> Prebuilt **Windows**, **Linux**, and **macOS** binaries are generated automatically on every `v*` GitHub Release tag.

### 📡 HTTP REST API (`recalldb serve`)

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

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Health check & crate version |
| `POST` | `/v1/episodes` | Log message/event (`enqueue_compile: true` queues extraction) |
| `POST` | `/v1/context` | Deterministic token-bounded cross-session context + citations |
| `GET` | `/v1/graph?tenant_id=...&user_id=...&entity=...&depth=2` | Traverse connected graph edges (`include_history=true` for old facts) |
| `POST` | `/v1/facts` | Explicitly store a fact in the memory graph |
| `DELETE` | `/v1/facts/{id}?tenant_id=...&user_id=...` | Soft-invalidate a fact (preserves bi-temporal history) |
| `GET` | `/v1/profile?tenant_id=...&user_id=...` | List pinned core memory blocks |
| `PUT` | `/v1/profile` | Upsert a core memory block |
| `POST` | `/v1/chunks` | Ingest a document or code chunk |
| `DELETE` | `/v1/users/{tenant_id}/{user_id}` | Permanently erase all user data (**GDPR**) |

<details>
<summary><strong>🧪 Example <code>curl</code> request</strong></summary>

<br/>

```bash
curl -X POST http://127.0.0.1:8765/v1/context \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key" \
  -d '{
    "tenant_id": "default",
    "user_id": "user_1",
    "session_id": "session_2",
    "query": "What database does my project use?",
    "token_budget": 1000,
    "target_is_cloud": false
  }'
```

</details>

### 🔌 Stdio MCP Server (`recalldb mcp`)

Plug `recalldb` directly into **Claude Desktop**, **Cursor**, or any MCP-compatible client:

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

> **Exposed MCP Tools:** `memory_search` · `graph_neighbors` · `memory_remember` · `memory_forget` · `profile_update`

---

## 🐳 Docker & Postgres

**Embedded SQLite container:**

```bash
docker build -t recalldb .
docker run -p 8765:8765 -v recalldb_data:/data recalldb
```

**Multi-user PostgreSQL + `pgvector` container:**

```bash
docker build --build-arg FEATURES="postgres,server" -t recalldb-pg .
docker run -p 8765:8765 -e DATABASE_URL="postgres://user:pass@host:5432/recalldb" recalldb-pg
```

---

## 📦 Release & Development

```powershell
# Run default SQLite unit + live E2E tests
cargo test --all-targets

# Verify standalone server & PostgreSQL feature builds
cargo check --features server --all-targets
cargo check --no-default-features --features postgres,server --all-targets

# Run runnable example
cargo run --example chatbot_integration
```

> [!IMPORTANT]
> **Publishing checklist:** Replace `your-username` in `Cargo.toml` before publishing to `crates.io` (`cargo publish --dry-run` → `cargo publish`). Push a `v*` tag (e.g. `git tag v0.2.0 && git push origin v0.2.0`) to trigger `.github/workflows/release.yml`, which gates on tests before uploading Windows, Linux, and macOS binaries.

---

<div align="center">

<sub>MIT License — see <a href="LICENSE">LICENSE</a> · Built with 🦀 Rust</sub>

</div>
