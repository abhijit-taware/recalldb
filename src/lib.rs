//! Embedded cross-session LLM memory engine for Rust chatbots.
//!
//! Ships **zero-setup embedded SQLite** (bundled SQLite + FTS5 + pure-Rust cosine vector search)
//! by default so your entire chatbot + memory graph fits in a single executable and one `.sqlite` file.
//! Enable `features = ["postgres"]` (with `default-features = false` or alongside `sqlite`) for
//! multi-user PostgreSQL + `pgvector` deployments.

pub mod bundle;
pub mod compiler;
pub mod config;
pub mod error;
pub mod privacy;
pub mod providers;
pub mod retriever;
pub mod store;
pub mod tools;
pub mod types;

pub use compiler::MemoryCompiler;
pub use config::{EngineConfig, PrivacyPolicy};
pub use error::{MemError, Result};
pub use providers::{EmbedProvider, LlmProvider, OpenAiCompatClient};
pub use store::MemoryStore;
#[cfg(feature = "postgres")]
pub use store::PgStore;
#[cfg(feature = "sqlite")]
pub use store::SqliteStore;
pub use types::*;

use chrono::Utc;
use serde_json::Value;
#[cfg(feature = "postgres")]
use sqlx::PgPool;
#[cfg(feature = "sqlite")]
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

/// High-level facade embedded directly inside your Rust chatbot.
#[derive(Clone)]
pub struct MemoryEngine {
    store: Arc<dyn MemoryStore>,
    cfg: EngineConfig,
    embedder: Option<Arc<dyn EmbedProvider>>,
}

impl MemoryEngine {
    /// Creates a `MemoryEngine` over any `MemoryStore` backend.
    pub fn from_store(
        store: Arc<dyn MemoryStore>,
        cfg: EngineConfig,
        embedder: Option<Arc<dyn EmbedProvider>>,
    ) -> Self {
        Self {
            store,
            cfg,
            embedder,
        }
    }

    /// Opens (or creates) a zero-setup embedded SQLite memory database file, runs migrations,
    /// and returns a ready-to-use `MemoryEngine`.
    #[cfg(feature = "sqlite")]
    pub async fn open_sqlite(
        path: impl AsRef<Path>,
        cfg: EngineConfig,
        embedder: Option<Arc<dyn EmbedProvider>>,
    ) -> Result<Self> {
        let store = Arc::new(SqliteStore::open(path).await?);
        store.migrate().await?;
        Ok(Self::from_store(store, cfg, embedder))
    }

    /// Opens an in-memory SQLite memory database (ideal for tests and ephemeral sessions).
    #[cfg(feature = "sqlite")]
    pub async fn open_in_memory(
        cfg: EngineConfig,
        embedder: Option<Arc<dyn EmbedProvider>>,
    ) -> Result<Self> {
        let store = Arc::new(SqliteStore::open_in_memory().await?);
        store.migrate().await?;
        Ok(Self::from_store(store, cfg, embedder))
    }

    /// Creates a PostgreSQL-backed `MemoryEngine` (`features = ["postgres"]`).
    #[cfg(feature = "postgres")]
    pub fn new_postgres(
        pool: PgPool,
        cfg: EngineConfig,
        embedder: Option<Arc<dyn EmbedProvider>>,
    ) -> Self {
        Self::from_store(Arc::new(PgStore::new(pool)), cfg, embedder)
    }

    pub fn store(&self) -> &dyn MemoryStore {
        self.store.as_ref()
    }

    pub fn store_arc(&self) -> Arc<dyn MemoryStore> {
        self.store.clone()
    }

    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    /// Runs embedded schema migrations idempotently for the active backend.
    pub async fn migrate(&self) -> Result<()> {
        self.store.migrate().await
    }

    /// 1. Append an immutable episode (chat message, tool output, or event).
    pub async fn log_episode(&self, mut ep: NewEpisode) -> Result<Episode> {
        if self.cfg.auto_tag_sensitivity {
            let mut tags = privacy::detect_sensitivity(&ep.content);
            for t in ep.sensitivity.drain(..) {
                if !tags.contains(&t) {
                    tags.push(t);
                }
            }
            tags.sort();
            tags.dedup();
            ep.sensitivity = tags;
        }

        let embed_model = self.embed_model_for(ep.local_only);
        let vec = self.maybe_embed(&ep.content, ep.local_only).await;
        self.store
            .insert_episode(&ep, vec.as_deref(), embed_model)
            .await
    }

    /// 2. Build a deterministic, privacy-filtered, token-bounded context bundle across all sessions.
    pub async fn build_context(&self, req: ContextRequest) -> Result<ContextBundle> {
        let policy = if req.target_is_cloud {
            PrivacyPolicy::cloud_default(&self.cfg.cloud_blocked_labels)
        } else {
            PrivacyPolicy::local()
        };

        let blocks = self
            .store
            .list_memory_blocks(&req.scope, policy.allow_cloud)
            .await?;

        let retrieved =
            retriever::hybrid_retrieve(self.store.as_ref(), self.embedder.as_deref(), &self.cfg, &req)
                .await?;

        let mut bundle = bundle::build_bundle(blocks, retrieved, &policy, req.token_budget);

        if self.cfg.save_snapshots {
            let sid = self
                .store
                .save_snapshot(
                    &req.scope,
                    req.session_id.as_deref(),
                    &req.query,
                    &bundle.bundle_hash,
                    bundle.token_count,
                    &bundle.system_context,
                    &bundle.citations,
                    req.model_name.as_deref(),
                    policy.allow_cloud,
                )
                .await?;
            bundle.snapshot_id = Some(sid);
        }

        Ok(bundle)
    }

    /// Fetch the most recent turns from the active chat session.
    pub async fn get_recent_turns(
        &self,
        scope: &MemoryScope,
        session_id: &str,
        limit: i64,
    ) -> Result<Vec<Episode>> {
        self.store.get_recent_turns(scope, session_id, limit).await
    }

    /// 3. Enqueue background graph compilation after streaming the assistant reply.
    pub async fn enqueue_compile(
        &self,
        scope: &MemoryScope,
        session_id: &str,
        episode_ids: &[Uuid],
        local_only: bool,
    ) -> Result<Uuid> {
        self.store
            .enqueue_compile_job(scope, session_id, episode_ids, local_only)
            .await
    }

    /// Immediately store an explicit fact in the memory graph (bypasses waiting for queue).
    pub async fn remember_fact(
        &self,
        scope: &MemoryScope,
        source_name: &str,
        relation: &str,
        target_name: &str,
        fact_text: &str,
        local_only: bool,
    ) -> Result<Fact> {
        let embed_model = self.embed_model_for(local_only);
        let src_vec = self.maybe_embed(source_name, local_only).await;
        let tgt_vec = self.maybe_embed(target_name, local_only).await;
        let fact_vec = self.maybe_embed(fact_text, local_only).await;

        let src = match self
            .store
            .find_similar_entity(
                scope,
                source_name,
                src_vec.as_deref(),
                embed_model,
                self.cfg.entity_trgm_threshold,
                self.cfg.entity_vec_threshold,
            )
            .await?
        {
            Some(existing) => existing,
            None => {
                self.store
                    .upsert_entity(
                        scope,
                        source_name,
                        "concept",
                        None,
                        local_only,
                        src_vec.as_deref(),
                        embed_model,
                    )
                    .await?
            }
        };
        let tgt = match self
            .store
            .find_similar_entity(
                scope,
                target_name,
                tgt_vec.as_deref(),
                embed_model,
                self.cfg.entity_trgm_threshold,
                self.cfg.entity_vec_threshold,
            )
            .await?
        {
            Some(existing) => existing,
            None => {
                self.store
                    .upsert_entity(
                        scope,
                        target_name,
                        "concept",
                        None,
                        local_only,
                        tgt_vec.as_deref(),
                        embed_model,
                    )
                    .await?
            }
        };

        let labels = if self.cfg.auto_tag_sensitivity {
            privacy::detect_sensitivity(fact_text)
        } else {
            Vec::new()
        };

        self.store
            .insert_fact(
                scope,
                src.id,
                tgt.id,
                relation,
                fact_text,
                0.95,
                1.0,
                local_only,
                &labels,
                &[],
                Some(Utc::now()),
                fact_vec.as_deref(),
                embed_model,
            )
            .await
    }

    /// Soft-invalidate a fact while preserving bi-temporal history.
    pub async fn forget_fact(&self, scope: &MemoryScope, fact_id: Uuid) -> Result<bool> {
        self.store
            .invalidate_fact(scope, fact_id, Some(Utc::now()))
            .await
    }

    /// Traverse connected graph facts around an entity name (for LLM tools or UI graph tab).
    pub async fn graph_for_entity(
        &self,
        scope: &MemoryScope,
        entity_name: &str,
        depth: i32,
        target_is_cloud: bool,
        include_history: bool,
    ) -> Result<Vec<GraphEdge>> {
        let entities = self
            .store
            .search_entities_by_name(scope, entity_name, target_is_cloud, 3)
            .await?;
        let seed_ids: Vec<Uuid> = entities.into_iter().map(|e| e.id).collect();
        self.store
            .graph_neighbors(
                scope,
                &seed_ids,
                depth,
                target_is_cloud,
                include_history,
                None,
                self.cfg.candidate_limit,
            )
            .await
    }

    /// Ingest a document or code chunk for hybrid RAG + graph grounding.
    pub async fn ingest_chunk(
        &self,
        scope: &MemoryScope,
        source_uri: &str,
        chunk_type: &str,
        content: &str,
        local_only: bool,
        metadata: Value,
    ) -> Result<Chunk> {
        let labels = if self.cfg.auto_tag_sensitivity {
            privacy::detect_sensitivity(content)
        } else {
            Vec::new()
        };
        let embed_model = self.embed_model_for(local_only);
        let vec = self.maybe_embed(content, local_only).await;

        self.store
            .insert_chunk(
                scope,
                source_uri,
                chunk_type,
                content,
                local_only,
                &labels,
                &metadata,
                vec.as_deref(),
                embed_model,
            )
            .await
    }

    /// Upsert a pinned core memory block (Letta / Supermemory profile).
    pub async fn upsert_profile(
        &self,
        scope: &MemoryScope,
        label: &str,
        value: &str,
        char_limit: i32,
        local_only: bool,
    ) -> Result<MemoryBlock> {
        self.store
            .upsert_memory_block(scope, label, value, char_limit, local_only)
            .await
    }

    /// Permanently delete all memory data for a user (GDPR erasure).
    pub async fn delete_user_data(&self, scope: &MemoryScope) -> Result<()> {
        self.store.delete_user_data(scope).await
    }

    /// Spawns the background compiler worker on your Tokio runtime.
    pub fn spawn_compiler_worker(
        &self,
        primary_llm: Arc<dyn LlmProvider>,
        local_llm: Option<Arc<dyn LlmProvider>>,
        poll_interval: Duration,
    ) -> tokio::task::JoinHandle<()> {
        let compiler = Arc::new(MemoryCompiler::new(
            self.store.clone(),
            self.cfg.clone(),
            primary_llm,
            local_llm,
            self.embedder.clone(),
        ));
        compiler.spawn_worker(poll_interval)
    }

    /// Tool schemas ready to pass directly to OpenAI/Ollama/Anthropic chat completions.
    pub fn tool_schemas(&self) -> Vec<Value> {
        tools::tool_schemas()
    }

    /// Execute an LLM tool call scoped strictly to `(tenant_id, user_id)`.
    pub async fn run_tool(
        &self,
        scope: &MemoryScope,
        target_is_cloud: bool,
        local_only_write: bool,
        tool_name: &str,
        args: Value,
    ) -> Result<Value> {
        tools::dispatch_tool(
            self,
            scope,
            target_is_cloud,
            local_only_write,
            tool_name,
            args,
        )
        .await
    }

    fn embed_model_for(&self, local_only: bool) -> Option<&str> {
        let emb = self.embedder.as_deref()?;
        if local_only && !emb.is_local() {
            return None;
        }
        Some(emb.model_name())
    }

    async fn maybe_embed(&self, text: &str, local_only: bool) -> Option<Vec<f32>> {
        let emb = self.embedder.as_deref()?;
        if local_only && !emb.is_local() {
            return None;
        }
        emb.embed(&[text.to_string()])
            .await
            .ok()
            .and_then(|mut v| v.pop())
    }
}
