//! Zero-setup example embedding `recalldb` inside your Rust chatbot using bundled SQLite.
//! No PostgreSQL, no Docker, no external server required!
//!
//! Run:
//!   cargo run --example chatbot_integration

use recalldb::{
    ContextRequest, EngineConfig, MemoryEngine, MemoryScope, NewEpisode, OpenAiCompatClient,
};
use std::sync::Arc;
use std::time::Duration;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Open (or create) a single local `.sqlite` file—migrations run automatically!
    let db_path = std::env::var("RECALLDB_PATH").unwrap_or_else(|_| "./recalldb.sqlite".to_string());

    // Optional: pin one embedding model (local llama-server / Ollama).
    // Pass `None` if you want pure FTS5 + graph mode with zero embedding model needed.
    let embedder = Some(Arc::new(OpenAiCompatClient::ollama("nomic-embed-text")) as Arc<_>);
    let memory = MemoryEngine::open_sqlite(&db_path, EngineConfig::default(), embedder).await?;

    // Optional background graph compiler (points at local Ollama / llama-server).
    let local_llm = Arc::new(OpenAiCompatClient::ollama("qwen2.5:7b"));
    let _worker = memory.spawn_compiler_worker(
        local_llm.clone(),
        Some(local_llm),
        Duration::from_secs(2),
    );

    let scope = MemoryScope::new("local", "default_user");

    // Seed an example profile + graph fact directly (works immediately even without an LLM running).
    memory
        .upsert_profile(&scope, "preferences", "Concise Rust examples", 2000, true)
        .await?;
    memory
        .remember_fact(
            &scope,
            "Pulse",
            "uses",
            "SQLite",
            "Pulse switched from MongoDB to SQLite for zero-install shipping.",
            true,
        )
        .await?;

    // --- Chat turn lifecycle (3 calls) ---
    let session_id = "session_101";
    let user_message = "How should I handle offline sync in Pulse?";
    let target_is_cloud = false;

    // Call 1: append user episode + build deterministic cross-session context bundle
    let user_ep = memory
        .log_episode(
            NewEpisode::user(scope.clone(), session_id, user_message)
                .with_local_only(!target_is_cloud),
        )
        .await?;

    let mut ctx_req = ContextRequest::new(scope.clone(), user_message, 1200);
    ctx_req.session_id = Some(session_id.to_string());
    ctx_req.target_is_cloud = target_is_cloud;
    ctx_req.model_name = Some("qwen2.5:7b".to_string());

    let bundle = memory.build_context(ctx_req).await?;
    println!(
        "--- Injected context ({} tokens | hash {}) ---\n{}",
        bundle.token_count,
        &bundle.bundle_hash[..12],
        bundle.system_context
    );

    // Call 2: call your local or cloud LLM with `bundle.system_context` + `memory.tool_schemas()`
    let assistant_reply = "Use a SQLite WAL table with last-write-wins timestamps for offline sync.";

    // Call 3: append assistant reply + enqueue background graph extraction
    let bot_ep = memory
        .log_episode(
            NewEpisode::assistant(scope.clone(), session_id, assistant_reply)
                .with_local_only(!target_is_cloud),
        )
        .await?;
    memory
        .enqueue_compile(&scope, session_id, &[user_ep.id, bot_ep.id], !target_is_cloud)
        .await?;

    println!("\nSaved to {db_path}. Citations: {}", bundle.citations.len());
    Ok(())
}
