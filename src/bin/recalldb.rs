//! Standalone `recalldb` binary providing:
//!   - `recalldb serve` — self-contained HTTP REST API server
//!   - `recalldb mcp`   — stdio JSON-RPC 2.0 MCP server for Cursor / Claude Desktop / agents
//!
//! Build with:
//!   cargo build --release --features server

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use recalldb::{
    ContextRequest, EmbedProvider, EngineConfig, MemError, MemoryEngine, MemoryScope, NewEpisode,
    OpenAiCompatClient,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tower_http::cors::CorsLayer;
use uuid::Uuid;

#[derive(Clone)]
struct AppState {
    engine: MemoryEngine,
    api_key: Option<String>,
}

struct ApiError(MemError);

impl From<MemError> for ApiError {
    fn from(e: MemError) -> Self {
        Self(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match &self.0 {
            MemError::InvalidInput(_) => StatusCode::BAD_REQUEST,
            MemError::NotFound(_) => StatusCode::NOT_FOUND,
            MemError::Policy(_) => StatusCode::FORBIDDEN,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (status, Json(json!({ "error": self.0.to_string() }))).into_response()
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");

    if matches!(cmd, "help" | "-h" | "--help") {
        print_help();
        return Ok(());
    }

    let flags = parse_flags(&args[2..]);

    let embedder = build_embedder(&flags);
    let engine = open_engine(&flags, embedder).await?;

    // Optional background compiler worker if LLM endpoint + model are provided.
    if let (Some(url), Some(model)) = (
        flag_or_env(&flags, "llm-url", "RECALLDB_LLM_URL"),
        flag_or_env(&flags, "llm-model", "RECALLDB_LLM_MODEL"),
    ) {
        let key = flag_or_env(&flags, "llm-key", "RECALLDB_LLM_KEY");
        let is_local = url.contains("localhost") || url.contains("127.0.0.1");
        let llm = Arc::new(OpenAiCompatClient::new(url, key, model, is_local));
        let local_llm = if is_local { Some(llm.clone() as Arc<_>) } else { None };
        let _worker = engine.spawn_compiler_worker(llm, local_llm, Duration::from_secs(2));
    }

    match cmd {
        "serve" => run_server(engine, &flags).await?,
        "mcp" => run_mcp_stdio(engine, &flags).await?,
        other => {
            eprintln!("Unknown subcommand: {other}\n");
            print_help();
            std::process::exit(1);
        }
    }

    Ok(())
}

fn print_help() {
    eprintln!(
        r#"recalldb v{} — standalone LLM memory server (REST + MCP)

USAGE:
  recalldb serve [OPTIONS]    Run HTTP REST API server
  recalldb mcp   [OPTIONS]    Run stdio JSON-RPC 2.0 MCP server

OPTIONS:
  --db PATH                   SQLite file path (default: ./recalldb.sqlite, env: RECALLDB_PATH)
  --database-url URL          PostgreSQL URL when built with `postgres` feature (env: DATABASE_URL)
  --bind ADDR                 Bind address for `serve` (default: 127.0.0.1:8765, env: RECALLDB_BIND)
  --api-key KEY               Require Bearer token for /v1/* routes (env: RECALLDB_API_KEY)
  --tenant ID                 Default tenant_id for `mcp` (default: local)
  --user ID                   Default user_id for `mcp` (default: default_user)
  --allow-cloud               Allow cloud-safe read scope in `mcp` (default: local scope)
  --llm-url URL               OpenAI-compatible chat URL for background graph compiler (env: RECALLDB_LLM_URL)
  --llm-model MODEL           Compiler model name (env: RECALLDB_LLM_MODEL)
  --llm-key KEY               Compiler API key (env: RECALLDB_LLM_KEY)
  --embed-url URL             OpenAI-compatible embeddings URL (env: RECALLDB_EMBED_URL)
  --embed-model MODEL         Embedding model name (env: RECALLDB_EMBED_MODEL)
  --embed-key KEY             Embedding API key (env: RECALLDB_EMBED_KEY)
"#,
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_flags(args: &[String]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(key) = args[i].strip_prefix("--") {
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                map.insert(key.to_string(), args[i + 1].clone());
                i += 2;
                continue;
            }
            map.insert(key.to_string(), "true".to_string());
        }
        i += 1;
    }
    map
}

fn flag_or_env(flags: &HashMap<String, String>, flag: &str, env_key: &str) -> Option<String> {
    flags
        .get(flag)
        .cloned()
        .or_else(|| std::env::var(env_key).ok())
        .filter(|s| !s.trim().is_empty())
}

fn build_embedder(flags: &HashMap<String, String>) -> Option<Arc<dyn EmbedProvider>> {
    let url = flag_or_env(flags, "embed-url", "RECALLDB_EMBED_URL")?;
    let model = flag_or_env(flags, "embed-model", "RECALLDB_EMBED_MODEL")?;
    let key = flag_or_env(flags, "embed-key", "RECALLDB_EMBED_KEY");
    let is_local = url.contains("localhost") || url.contains("127.0.0.1");
    Some(Arc::new(OpenAiCompatClient::new(url, key, model, is_local)))
}

async fn open_engine(
    flags: &HashMap<String, String>,
    embedder: Option<Arc<dyn EmbedProvider>>,
) -> Result<MemoryEngine, Box<dyn std::error::Error>> {
    #[cfg(feature = "postgres")]
    if let Some(db_url) = flag_or_env(flags, "database-url", "DATABASE_URL") {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .max_connections(10)
            .connect(&db_url)
            .await?;
        let engine = MemoryEngine::new_postgres(pool, EngineConfig::default(), embedder);
        engine.migrate().await?;
        return Ok(engine);
    }

    #[cfg(feature = "sqlite")]
    {
        let db_path = flag_or_env(flags, "db", "RECALLDB_PATH")
            .unwrap_or_else(|| "./recalldb.sqlite".to_string());
        let engine = MemoryEngine::open_sqlite(&db_path, EngineConfig::default(), embedder).await?;
        return Ok(engine);
    }

    #[cfg(not(feature = "sqlite"))]
    {
        let _ = (flags, embedder);
        Err("DATABASE_URL / --database-url is required when built without the `sqlite` feature".into())
    }
}

// ---------------------------------------------------------------------------
// REST API server (`recalldb serve`)
// ---------------------------------------------------------------------------

async fn run_server(
    engine: MemoryEngine,
    flags: &HashMap<String, String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let bind_str = flag_or_env(flags, "bind", "RECALLDB_BIND")
        .unwrap_or_else(|| "127.0.0.1:8765".to_string());
    let addr: SocketAddr = bind_str.parse()?;
    let api_key = flag_or_env(flags, "api-key", "RECALLDB_API_KEY");

    let state = AppState { engine, api_key };
    let app = Router::new()
        .route("/", get(explorer_ui))
        .route("/health", get(health))
        .route("/v1/stats", get(get_stats))
        .route("/v1/episodes", get(list_episodes).post(post_episode))
        .route("/v1/context", post(post_context))
        .route("/v1/graph", get(get_graph))
        .route("/v1/entities", get(list_entities))
        .route("/v1/facts", get(list_facts).post(post_fact))
        .route("/v1/facts/{id}", delete(delete_fact))
        .route("/v1/profile", get(get_profile).put(put_profile))
        .route("/v1/chunks", post(post_chunk))
        .route("/v1/users/{tenant_id}/{user_id}", delete(delete_user))
        .layer(CorsLayer::permissive())
        .with_state(state);

    eprintln!("recalldb REST server listening on http://{addr}");
    eprintln!("Memory Explorer UI: http://{addr}/");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(expected) = &state.api_key else {
        return Ok(());
    };
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));
    if auth == Some(expected.as_str()) {
        Ok(())
    } else {
        Err(ApiError(MemError::Policy("unauthorized".to_string())))
    }
}

async fn explorer_ui() -> Html<&'static str> {
    Html(include_str!("explorer.html"))
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok", "version": env!("CARGO_PKG_VERSION") }))
}

#[derive(Deserialize)]
struct ListQuery {
    tenant_id: String,
    user_id: String,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    include_history: bool,
    #[serde(default = "default_list_limit")]
    limit: i64,
}

fn default_list_limit() -> i64 {
    200
}

async fn get_stats(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ScopeQuery>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(q.tenant_id, q.user_id);
    let stats = state.engine.store().get_stats(&scope).await?;
    Ok(Json(serde_json::to_value(stats).map_err(MemError::from)?))
}

async fn list_episodes(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ListQuery>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(q.tenant_id, q.user_id);
    let episodes = state
        .engine
        .store()
        .list_episodes(&scope, q.session_id.as_deref(), q.limit)
        .await?;
    Ok(Json(json!({ "episodes": episodes })))
}

async fn list_facts(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ListQuery>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(q.tenant_id, q.user_id);
    let facts = state
        .engine
        .store()
        .list_facts(&scope, q.include_history, q.limit)
        .await?;
    Ok(Json(json!({ "facts": facts })))
}

async fn list_entities(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ListQuery>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(q.tenant_id, q.user_id);
    let entities = state.engine.store().list_entities(&scope, q.limit).await?;
    Ok(Json(json!({ "entities": entities })))
}

#[derive(Deserialize)]
struct EpisodeReq {
    tenant_id: String,
    user_id: String,
    session_id: String,
    role: String,
    content: String,
    #[serde(default)]
    agent_id: Option<String>,
    #[serde(default)]
    local_only: bool,
    #[serde(default)]
    metadata: Option<Value>,
    #[serde(default)]
    enqueue_compile: bool,
}

async fn post_episode(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<EpisodeReq>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(&req.tenant_id, &req.user_id);
    let ep = state
        .engine
        .log_episode(NewEpisode {
            scope: scope.clone(),
            session_id: req.session_id.clone(),
            agent_id: req.agent_id,
            role: req.role,
            content: req.content,
            local_only: req.local_only,
            sensitivity: Vec::new(),
            metadata: req.metadata.unwrap_or_else(|| json!({})),
        })
        .await?;

    let job_id = if req.enqueue_compile {
        Some(
            state
                .engine
                .enqueue_compile(&scope, &req.session_id, &[ep.id], req.local_only)
                .await?,
        )
    } else {
        None
    };

    Ok(Json(json!({ "episode": ep, "compile_job_id": job_id })))
}

#[derive(Deserialize)]
struct ContextApiReq {
    tenant_id: String,
    user_id: String,
    query: String,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    model_name: Option<String>,
    #[serde(default = "default_budget")]
    token_budget: usize,
    #[serde(default)]
    target_is_cloud: bool,
    #[serde(default)]
    include_history: bool,
}

fn default_budget() -> usize {
    1200
}

async fn post_context(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ContextApiReq>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let mut ctx = ContextRequest::new(
        MemoryScope::new(req.tenant_id, req.user_id),
        req.query,
        req.token_budget,
    );
    ctx.session_id = req.session_id;
    ctx.model_name = req.model_name;
    ctx.target_is_cloud = req.target_is_cloud;
    ctx.include_history = req.include_history;

    let bundle = state.engine.build_context(ctx).await?;
    Ok(Json(serde_json::to_value(bundle).map_err(MemError::from)?))
}

#[derive(Deserialize)]
struct GraphQuery {
    tenant_id: String,
    user_id: String,
    entity: String,
    #[serde(default = "default_depth")]
    depth: i32,
    #[serde(default)]
    include_history: bool,
    #[serde(default)]
    allow_cloud: bool,
}

fn default_depth() -> i32 {
    2
}

async fn get_graph(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<GraphQuery>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(q.tenant_id, q.user_id);
    let edges = state
        .engine
        .graph_for_entity(&scope, &q.entity, q.depth, q.allow_cloud, q.include_history)
        .await?;
    Ok(Json(json!({ "edges": edges })))
}

#[derive(Deserialize)]
struct FactReq {
    tenant_id: String,
    user_id: String,
    source: String,
    relation: String,
    target: String,
    fact_text: String,
    #[serde(default)]
    local_only: bool,
}

async fn post_fact(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<FactReq>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(req.tenant_id, req.user_id);
    let fact = state
        .engine
        .remember_fact(
            &scope,
            &req.source,
            &req.relation,
            &req.target,
            &req.fact_text,
            req.local_only,
        )
        .await?;
    Ok(Json(json!({ "fact": fact })))
}

#[derive(Deserialize)]
struct ScopeQuery {
    tenant_id: String,
    user_id: String,
    #[serde(default)]
    allow_cloud: bool,
}

async fn delete_fact(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Query(q): Query<ScopeQuery>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(q.tenant_id, q.user_id);
    let invalidated = state.engine.forget_fact(&scope, id).await?;
    Ok(Json(json!({ "invalidated": invalidated, "fact_id": id })))
}

async fn get_profile(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ScopeQuery>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(q.tenant_id, q.user_id);
    let blocks = state
        .engine
        .store()
        .list_memory_blocks(&scope, q.allow_cloud)
        .await?;
    Ok(Json(json!({ "blocks": blocks })))
}

#[derive(Deserialize)]
struct ProfileReq {
    tenant_id: String,
    user_id: String,
    label: String,
    value: String,
    #[serde(default = "default_char_limit")]
    char_limit: i32,
    #[serde(default)]
    local_only: bool,
}

fn default_char_limit() -> i32 {
    2000
}

async fn put_profile(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ProfileReq>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(req.tenant_id, req.user_id);
    let block = state
        .engine
        .upsert_profile(&scope, &req.label, &req.value, req.char_limit, req.local_only)
        .await?;
    Ok(Json(json!({ "block": block })))
}

#[derive(Deserialize)]
struct ChunkReq {
    tenant_id: String,
    user_id: String,
    source_uri: String,
    #[serde(default = "default_chunk_type")]
    chunk_type: String,
    content: String,
    #[serde(default)]
    local_only: bool,
    #[serde(default)]
    metadata: Option<Value>,
}

fn default_chunk_type() -> String {
    "doc".to_string()
}

async fn post_chunk(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChunkReq>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(req.tenant_id, req.user_id);
    let chunk = state
        .engine
        .ingest_chunk(
            &scope,
            &req.source_uri,
            &req.chunk_type,
            &req.content,
            req.local_only,
            req.metadata.unwrap_or_else(|| json!({})),
        )
        .await?;
    Ok(Json(json!({ "chunk": chunk })))
}

async fn delete_user(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((tenant_id, user_id)): Path<(String, String)>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let scope = MemoryScope::new(tenant_id, user_id);
    state.engine.delete_user_data(&scope).await?;
    Ok(Json(json!({ "deleted": true })))
}

// ---------------------------------------------------------------------------
// Stdio MCP server (`recalldb mcp`) — JSON-RPC 2.0
// ---------------------------------------------------------------------------

async fn run_mcp_stdio(
    engine: MemoryEngine,
    flags: &HashMap<String, String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let tenant = flag_or_env(flags, "tenant", "RECALLDB_TENANT")
        .unwrap_or_else(|| "local".to_string());
    let user = flag_or_env(flags, "user", "RECALLDB_USER")
        .unwrap_or_else(|| "default_user".to_string());
    let allow_cloud = flags.contains_key("allow-cloud");
    let scope = MemoryScope::new(tenant, user);

    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications have no id and expect no reply.
        let Some(req_id) = id else {
            continue;
        };

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "recalldb",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": req_id, "result": {} }),
            "tools/list" => {
                let tools: Vec<Value> = engine
                    .tool_schemas()
                    .into_iter()
                    .filter_map(|t| {
                        let f = t.get("function")?;
                        Some(json!({
                            "name": f.get("name")?,
                            "description": f.get("description").cloned().unwrap_or_else(|| json!("")),
                            "inputSchema": f.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object"}))
                        }))
                    })
                    .collect();
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": { "tools": tools }
                })
            }
            "tools/call" => {
                let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let tool_args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match engine
                    .run_tool(&scope, allow_cloud, !allow_cloud, tool_name, tool_args)
                    .await
                {
                    Ok(val) => json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": serde_json::to_string_pretty(&val).unwrap_or_default() }],
                            "isError": false
                        }
                    }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": e.to_string() }],
                            "isError": true
                        }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            }),
        };

        let mut encoded = serde_json::to_string(&response)?;
        encoded.push('\n');
        stdout.write_all(encoded.as_bytes()).await?;
        stdout.flush().await?;
    }

    Ok(())
}
