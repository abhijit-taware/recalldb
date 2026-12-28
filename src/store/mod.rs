use crate::error::Result;
use crate::types::{
    Chunk, Citation, CompileJob, Entity, Episode, Fact, GraphEdge, MemoryBlock, MemoryScope,
    MemoryStats, NewEpisode,
};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::Value;
use uuid::Uuid;

#[cfg(feature = "postgres")]
pub mod postgres;
#[cfg(feature = "sqlite")]
pub mod sqlite;

#[cfg(feature = "postgres")]
pub use postgres::PgStore;
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteStore;

/// Storage backend trait allowing `recalldb` to run on embedded SQLite (zero setup, default)
/// or PostgreSQL + `pgvector` (multi-user web servers) with identical higher-level logic.
#[async_trait]
pub trait MemoryStore: Send + Sync {
    async fn migrate(&self) -> Result<()>;

    // Episodes
    async fn insert_episode(
        &self,
        ep: &NewEpisode,
        embedding: Option<&[f32]>,
        embedding_model: Option<&str>,
    ) -> Result<Episode>;

    async fn get_episodes_by_ids(
        &self,
        scope: &MemoryScope,
        ids: &[Uuid],
    ) -> Result<Vec<Episode>>;

    async fn get_recent_turns(
        &self,
        scope: &MemoryScope,
        session_id: &str,
        limit: i64,
    ) -> Result<Vec<Episode>>;

    async fn search_episodes_fts(
        &self,
        scope: &MemoryScope,
        query: &str,
        exclude_session: Option<&str>,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Episode, f32)>>;

    async fn search_episodes_vec(
        &self,
        scope: &MemoryScope,
        embedding: &[f32],
        embedding_model: &str,
        exclude_session: Option<&str>,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Episode, f32)>>;

    // Core memory blocks
    async fn list_memory_blocks(
        &self,
        scope: &MemoryScope,
        allow_cloud: bool,
    ) -> Result<Vec<MemoryBlock>>;

    async fn upsert_memory_block(
        &self,
        scope: &MemoryScope,
        label: &str,
        value: &str,
        char_limit: i32,
        local_only: bool,
    ) -> Result<MemoryBlock>;

    async fn replace_in_memory_block(
        &self,
        scope: &MemoryScope,
        label: &str,
        old_text: &str,
        new_text: &str,
    ) -> Result<MemoryBlock>;

    // Entities
    async fn find_similar_entity(
        &self,
        scope: &MemoryScope,
        name: &str,
        embedding: Option<&[f32]>,
        embedding_model: Option<&str>,
        trgm_threshold: f32,
        vec_threshold: f32,
    ) -> Result<Option<Entity>>;

    #[allow(clippy::too_many_arguments)]
    async fn upsert_entity(
        &self,
        scope: &MemoryScope,
        name: &str,
        entity_type: &str,
        summary: Option<&str>,
        local_only: bool,
        embedding: Option<&[f32]>,
        embedding_model: Option<&str>,
    ) -> Result<Entity>;

    async fn search_entities_by_name(
        &self,
        scope: &MemoryScope,
        query: &str,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<Entity>>;

    // Facts & graph
    #[allow(clippy::too_many_arguments)]
    async fn insert_fact(
        &self,
        scope: &MemoryScope,
        source_id: Uuid,
        target_id: Uuid,
        relation: &str,
        fact_text: &str,
        confidence: f32,
        source_trust: f32,
        local_only: bool,
        sensitivity: &[String],
        source_episodes: &[Uuid],
        valid_at: Option<DateTime<Utc>>,
        embedding: Option<&[f32]>,
        embedding_model: Option<&str>,
    ) -> Result<Fact>;

    async fn confirm_fact(
        &self,
        scope: &MemoryScope,
        fact_id: Uuid,
        new_episodes: &[Uuid],
    ) -> Result<()>;

    async fn invalidate_fact(
        &self,
        scope: &MemoryScope,
        fact_id: Uuid,
        invalid_at: Option<DateTime<Utc>>,
    ) -> Result<bool>;

    async fn active_facts_for_source(
        &self,
        scope: &MemoryScope,
        source_id: Uuid,
        relation: Option<&str>,
        limit: i64,
    ) -> Result<Vec<Fact>>;

    #[allow(clippy::too_many_arguments)]
    async fn search_facts_fts(
        &self,
        scope: &MemoryScope,
        query: &str,
        allow_cloud: bool,
        include_history: bool,
        as_of: Option<DateTime<Utc>>,
        limit: i64,
    ) -> Result<Vec<(Fact, f32)>>;

    #[allow(clippy::too_many_arguments)]
    async fn search_facts_vec(
        &self,
        scope: &MemoryScope,
        embedding: &[f32],
        embedding_model: &str,
        allow_cloud: bool,
        include_history: bool,
        as_of: Option<DateTime<Utc>>,
        limit: i64,
    ) -> Result<Vec<(Fact, f32)>>;

    #[allow(clippy::too_many_arguments)]
    async fn graph_neighbors(
        &self,
        scope: &MemoryScope,
        seed_entity_ids: &[Uuid],
        depth: i32,
        allow_cloud: bool,
        include_history: bool,
        as_of: Option<DateTime<Utc>>,
        limit: i64,
    ) -> Result<Vec<GraphEdge>>;

    // Chunks
    #[allow(clippy::too_many_arguments)]
    async fn insert_chunk(
        &self,
        scope: &MemoryScope,
        source_uri: &str,
        chunk_type: &str,
        content: &str,
        local_only: bool,
        sensitivity: &[String],
        metadata: &Value,
        embedding: Option<&[f32]>,
        embedding_model: Option<&str>,
    ) -> Result<Chunk>;

    async fn search_chunks_fts(
        &self,
        scope: &MemoryScope,
        query: &str,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Chunk, f32)>>;

    async fn search_chunks_vec(
        &self,
        scope: &MemoryScope,
        embedding: &[f32],
        embedding_model: &str,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Chunk, f32)>>;

    // Context snapshots
    #[allow(clippy::too_many_arguments)]
    async fn save_snapshot(
        &self,
        scope: &MemoryScope,
        session_id: Option<&str>,
        query: &str,
        bundle_hash: &str,
        token_count: usize,
        system_context: &str,
        citations: &[Citation],
        model_name: Option<&str>,
        allow_cloud: bool,
    ) -> Result<Uuid>;

    // Background compile queue
    async fn enqueue_compile_job(
        &self,
        scope: &MemoryScope,
        session_id: &str,
        episode_ids: &[Uuid],
        local_only: bool,
    ) -> Result<Uuid>;

    async fn claim_next_compile_job(&self) -> Result<Option<CompileJob>>;

    async fn mark_compile_job_done(&self, job_id: Uuid) -> Result<()>;

    async fn mark_compile_job_failed(&self, job_id: Uuid, err: &str, retry: bool) -> Result<()>;

    // Explorer / listing helpers
    async fn list_episodes(
        &self,
        scope: &MemoryScope,
        session_id: Option<&str>,
        limit: i64,
    ) -> Result<Vec<Episode>>;

    async fn list_facts(
        &self,
        scope: &MemoryScope,
        include_history: bool,
        limit: i64,
    ) -> Result<Vec<Fact>>;

    async fn list_entities(
        &self,
        scope: &MemoryScope,
        limit: i64,
    ) -> Result<Vec<Entity>>;

    async fn get_stats(&self, scope: &MemoryScope) -> Result<MemoryStats>;

    // Privacy / erasure
    async fn delete_user_data(&self, scope: &MemoryScope) -> Result<()>;
}
