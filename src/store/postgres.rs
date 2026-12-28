use crate::error::{MemError, Result};
use crate::store::MemoryStore;
use crate::types::{
    normalize_entity_name, Chunk, Citation, CompileJob, Entity, Episode, Fact, GraphEdge,
    MemoryBlock, MemoryScope, MemoryStats, NewEpisode,
};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pgvector::Vector;
use serde_json::Value;
use sqlx::postgres::PgRow;
use sqlx::{PgPool, Row};
use uuid::Uuid;

#[derive(Clone)]
pub struct PgStore {
    pool: PgPool,
}

impl PgStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }
}

#[async_trait]
impl MemoryStore for PgStore {
    /// Runs the embedded PostgreSQL `0001_init.sql` migration idempotently.
    async fn migrate(&self) -> Result<()> {
        sqlx::migrate!("./migrations/postgres").run(&self.pool).await?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Episodes (append-only log)
    // -----------------------------------------------------------------------

    async fn insert_episode(
        &self,
        ep: &NewEpisode,
        embedding: Option<&[f32]>,
        embedding_model: Option<&str>,
    ) -> Result<Episode> {
        let vec = embedding.map(|v| Vector::from(v.to_vec()));
        let row = sqlx::query(
            r#"
            INSERT INTO episodes
                (tenant_id, user_id, session_id, agent_id, role, content, local_only, sensitivity, metadata, embedding, embedding_model)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            RETURNING id, tenant_id, user_id, session_id, agent_id, role, content, local_only, sensitivity, metadata, created_at
            "#,
        )
        .bind(&ep.scope.tenant_id)
        .bind(&ep.scope.user_id)
        .bind(&ep.session_id)
        .bind(&ep.agent_id)
        .bind(&ep.role)
        .bind(&ep.content)
        .bind(ep.local_only)
        .bind(&ep.sensitivity)
        .bind(&ep.metadata)
        .bind(vec)
        .bind(embedding_model)
        .fetch_one(&self.pool)
        .await?;

        Ok(map_episode(&row))
    }

    async fn get_episodes_by_ids(
        &self,
        scope: &MemoryScope,
        ids: &[Uuid],
    ) -> Result<Vec<Episode>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, session_id, agent_id, role, content, local_only, sensitivity, metadata, created_at
            FROM episodes
            WHERE tenant_id = $1 AND user_id = $2 AND id = ANY($3)
            ORDER BY created_at ASC, id ASC
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.iter().map(map_episode).collect())
    }

    async fn get_recent_turns(
        &self,
        scope: &MemoryScope,
        session_id: &str,
        limit: i64,
    ) -> Result<Vec<Episode>> {
        let mut rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, session_id, agent_id, role, content, local_only, sensitivity, metadata, created_at
            FROM episodes
            WHERE tenant_id = $1 AND user_id = $2 AND session_id = $3
            ORDER BY created_at DESC, id DESC
            LIMIT $4
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(session_id)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        rows.reverse();
        Ok(rows.iter().map(map_episode).collect())
    }

    async fn search_episodes_fts(
        &self,
        scope: &MemoryScope,
        query: &str,
        exclude_session: Option<&str>,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Episode, f32)>> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, session_id, agent_id, role, content, local_only, sensitivity, metadata, created_at,
                   ts_rank_cd(tsv, plainto_tsquery('english', $3))::real AS score
            FROM episodes
            WHERE tenant_id = $1
              AND user_id = $2
              AND ($4::text IS NULL OR session_id <> $4)
              AND ($5::boolean = FALSE OR local_only = FALSE)
              AND tsv @@ plainto_tsquery('english', $3)
            ORDER BY score DESC, created_at DESC, id ASC
            LIMIT $6
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(query)
        .bind(exclude_session)
        .bind(allow_cloud)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .iter()
            .map(|r| (map_episode(r), r.get::<f32, _>("score")))
            .collect())
    }

    async fn search_episodes_vec(
        &self,
        scope: &MemoryScope,
        embedding: &[f32],
        embedding_model: &str,
        exclude_session: Option<&str>,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Episode, f32)>> {
        let vec = Vector::from(embedding.to_vec());
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, session_id, agent_id, role, content, local_only, sensitivity, metadata, created_at,
                   (1.0 - (embedding <=> $3))::real AS score
            FROM episodes
            WHERE tenant_id = $1
              AND user_id = $2
              AND embedding IS NOT NULL
              AND embedding_model = $4
              AND ($5::text IS NULL OR session_id <> $5)
              AND ($6::boolean = FALSE OR local_only = FALSE)
            ORDER BY embedding <=> $3 ASC, created_at DESC, id ASC
            LIMIT $7
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(vec)
        .bind(embedding_model)
        .bind(exclude_session)
        .bind(allow_cloud)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .iter()
            .map(|r| (map_episode(r), r.get::<f32, _>("score")))
            .collect())
    }

    // -----------------------------------------------------------------------
    // Core memory blocks (Letta / Supermemory profile pattern)
    // -----------------------------------------------------------------------

    async fn list_memory_blocks(
        &self,
        scope: &MemoryScope,
        allow_cloud: bool,
    ) -> Result<Vec<MemoryBlock>> {
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, label, value, char_limit, version, local_only, updated_at
            FROM memory_blocks
            WHERE tenant_id = $1 AND user_id = $2
              AND ($3::boolean = FALSE OR local_only = FALSE)
            ORDER BY label ASC
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(allow_cloud)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.iter().map(map_block).collect())
    }

    async fn upsert_memory_block(
        &self,
        scope: &MemoryScope,
        label: &str,
        value: &str,
        char_limit: i32,
        local_only: bool,
    ) -> Result<MemoryBlock> {
        let truncated: String = value.chars().take(char_limit.max(64) as usize).collect();
        let row = sqlx::query(
            r#"
            INSERT INTO memory_blocks (tenant_id, user_id, label, value, char_limit, local_only)
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (tenant_id, user_id, label)
            DO UPDATE SET
                value = EXCLUDED.value,
                char_limit = EXCLUDED.char_limit,
                local_only = memory_blocks.local_only OR EXCLUDED.local_only,
                version = memory_blocks.version + 1,
                updated_at = now()
            RETURNING id, tenant_id, user_id, label, value, char_limit, version, local_only, updated_at
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(label)
        .bind(&truncated)
        .bind(char_limit)
        .bind(local_only)
        .fetch_one(&self.pool)
        .await?;

        Ok(map_block(&row))
    }

    async fn replace_in_memory_block(
        &self,
        scope: &MemoryScope,
        label: &str,
        old_text: &str,
        new_text: &str,
    ) -> Result<MemoryBlock> {
        let existing = sqlx::query(
            r#"
            SELECT value, char_limit, local_only
            FROM memory_blocks
            WHERE tenant_id = $1 AND user_id = $2 AND label = $3
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(label)
        .fetch_optional(&self.pool)
        .await?;

        let Some(row) = existing else {
            return Err(MemError::NotFound(format!("memory block '{label}' not found")));
        };

        let value: String = row.get("value");
        let char_limit: i32 = row.get("char_limit");
        let local_only: bool = row.get("local_only");

        if !value.contains(old_text) {
            return Err(MemError::InvalidInput(format!(
                "old_text not found in memory block '{label}'"
            )));
        }
        let updated = value.replacen(old_text, new_text, 1);
        if updated.chars().count() > char_limit as usize {
            return Err(MemError::InvalidInput(format!(
                "updated block exceeds char_limit ({char_limit})"
            )));
        }

        self.upsert_memory_block(scope, label, &updated, char_limit, local_only)
            .await
    }

    // -----------------------------------------------------------------------
    // Entities (graph nodes)
    // -----------------------------------------------------------------------

    async fn find_similar_entity(
        &self,
        scope: &MemoryScope,
        name: &str,
        embedding: Option<&[f32]>,
        embedding_model: Option<&str>,
        trgm_threshold: f32,
        vec_threshold: f32,
    ) -> Result<Option<Entity>> {
        let norm = normalize_entity_name(name);

        // 1. Exact normalized match
        if let Some(row) = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, name, normalized_name, entity_type, summary, local_only, created_at, updated_at
            FROM entities
            WHERE tenant_id = $1 AND user_id = $2 AND normalized_name = $3
            ORDER BY updated_at DESC
            LIMIT 1
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(&norm)
        .fetch_optional(&self.pool)
        .await?
        {
            return Ok(Some(map_entity(&row)));
        }

        // 2. Fuzzy trigram match
        if let Some(row) = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, name, normalized_name, entity_type, summary, local_only, created_at, updated_at,
                   similarity(normalized_name, $3)::real AS sim
            FROM entities
            WHERE tenant_id = $1 AND user_id = $2
              AND similarity(normalized_name, $3) >= $4
            ORDER BY sim DESC, updated_at DESC
            LIMIT 1
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(&norm)
        .bind(trgm_threshold)
        .fetch_optional(&self.pool)
        .await?
        {
            return Ok(Some(map_entity(&row)));
        }

        // 3. Semantic vector match (scoped to same embedding_model)
        if let (Some(emb), Some(model)) = (embedding, embedding_model) {
            let vec = Vector::from(emb.to_vec());
            if let Some(row) = sqlx::query(
                r#"
                SELECT id, tenant_id, user_id, name, normalized_name, entity_type, summary, local_only, created_at, updated_at,
                       (1.0 - (embedding <=> $3))::real AS sim
                FROM entities
                WHERE tenant_id = $1 AND user_id = $2
                  AND embedding IS NOT NULL
                  AND embedding_model = $4
                  AND (1.0 - (embedding <=> $3)) >= $5
                ORDER BY embedding <=> $3 ASC
                LIMIT 1
                "#,
            )
            .bind(&scope.tenant_id)
            .bind(&scope.user_id)
            .bind(vec)
            .bind(model)
            .bind(vec_threshold)
            .fetch_optional(&self.pool)
            .await?
            {
                return Ok(Some(map_entity(&row)));
            }
        }

        Ok(None)
    }

    async fn upsert_entity(
        &self,
        scope: &MemoryScope,
        name: &str,
        entity_type: &str,
        summary: Option<&str>,
        local_only: bool,
        embedding: Option<&[f32]>,
        embedding_model: Option<&str>,
    ) -> Result<Entity> {
        let norm = normalize_entity_name(name);
        let etype = normalize_entity_name(entity_type);
        let vec = embedding.map(|v| Vector::from(v.to_vec()));

        let row = sqlx::query(
            r#"
            INSERT INTO entities
                (tenant_id, user_id, name, normalized_name, entity_type, summary, local_only, embedding, embedding_model)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            ON CONFLICT (tenant_id, user_id, normalized_name, entity_type)
            DO UPDATE SET
                summary = COALESCE(EXCLUDED.summary, entities.summary),
                local_only = entities.local_only OR EXCLUDED.local_only,
                embedding = COALESCE(EXCLUDED.embedding, entities.embedding),
                embedding_model = COALESCE(EXCLUDED.embedding_model, entities.embedding_model),
                updated_at = now()
            RETURNING id, tenant_id, user_id, name, normalized_name, entity_type, summary, local_only, created_at, updated_at
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(name.trim())
        .bind(&norm)
        .bind(&etype)
        .bind(summary)
        .bind(local_only)
        .bind(vec)
        .bind(embedding_model)
        .fetch_one(&self.pool)
        .await?;

        Ok(map_entity(&row))
    }

    async fn search_entities_by_name(
        &self,
        scope: &MemoryScope,
        query: &str,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<Entity>> {
        let norm = normalize_entity_name(query);
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, name, normalized_name, entity_type, summary, local_only, created_at, updated_at
            FROM entities
            WHERE tenant_id = $1 AND user_id = $2
              AND ($4::boolean = FALSE OR local_only = FALSE)
              AND (normalized_name ILIKE '%' || $3 || '%' OR similarity(normalized_name, $3) > 0.25)
            ORDER BY (normalized_name = $3) DESC, similarity(normalized_name, $3) DESC, updated_at DESC
            LIMIT $5
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(&norm)
        .bind(allow_cloud)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.iter().map(map_entity).collect())
    }

    // -----------------------------------------------------------------------
    // Bi-temporal Facts (graph edges)
    // -----------------------------------------------------------------------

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
    ) -> Result<Fact> {
        let vec = embedding.map(|v| Vector::from(v.to_vec()));
        let rel = normalize_entity_name(relation).replace(' ', "_");

        let row = sqlx::query(
            r#"
            WITH ins AS (
                INSERT INTO facts (
                    tenant_id, user_id, source_id, target_id, relation, fact_text,
                    confidence, source_trust, local_only, sensitivity, source_episodes,
                    valid_at, embedding, embedding_model
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                RETURNING *
            )
            SELECT ins.id, ins.tenant_id, ins.user_id, ins.source_id, ins.target_id,
                   se.name AS source_name, te.name AS target_name,
                   ins.relation, ins.fact_text, ins.confidence, ins.source_trust,
                   ins.local_only, ins.sensitivity, ins.source_episodes,
                   ins.valid_at, ins.invalid_at, ins.created_at, ins.expired_at
            FROM ins
            JOIN entities se ON se.id = ins.source_id
            JOIN entities te ON te.id = ins.target_id
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(source_id)
        .bind(target_id)
        .bind(&rel)
        .bind(fact_text.trim())
        .bind(confidence.clamp(0.0, 1.0))
        .bind(source_trust.clamp(0.0, 1.0))
        .bind(local_only)
        .bind(sensitivity)
        .bind(source_episodes)
        .bind(valid_at.or_else(|| Some(Utc::now())))
        .bind(vec)
        .bind(embedding_model)
        .fetch_one(&self.pool)
        .await?;

        Ok(map_fact(&row))
    }

    /// Confirms an existing fact by merging provenance episode IDs and bumping confidence slightly.
    async fn confirm_fact(
        &self,
        scope: &MemoryScope,
        fact_id: Uuid,
        new_episodes: &[Uuid],
    ) -> Result<()> {
        sqlx::query(
            r#"
            UPDATE facts
            SET confidence = LEAST(1.0, confidence + 0.05),
                source_episodes = (
                    SELECT ARRAY(SELECT DISTINCT unnest(source_episodes || $3))
                )
            WHERE tenant_id = $1 AND user_id = $2 AND id = $4
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(new_episodes)
        .bind(fact_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Soft-invalidates a fact (bi-temporal: never overwrites history).
    async fn invalidate_fact(
        &self,
        scope: &MemoryScope,
        fact_id: Uuid,
        invalid_at: Option<DateTime<Utc>>,
    ) -> Result<bool> {
        let res = sqlx::query(
            r#"
            UPDATE facts
            SET invalid_at = COALESCE(invalid_at, $3),
                expired_at = COALESCE(expired_at, now())
            WHERE tenant_id = $1 AND user_id = $2 AND id = $4 AND expired_at IS NULL
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(invalid_at.unwrap_or_else(Utc::now))
        .bind(fact_id)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() > 0)
    }

    async fn active_facts_for_source(
        &self,
        scope: &MemoryScope,
        source_id: Uuid,
        relation: Option<&str>,
        limit: i64,
    ) -> Result<Vec<Fact>> {
        let rel = relation.map(|r| normalize_entity_name(r).replace(' ', "_"));
        let rows = sqlx::query(
            r#"
            SELECT f.id, f.tenant_id, f.user_id, f.source_id, f.target_id,
                   se.name AS source_name, te.name AS target_name,
                   f.relation, f.fact_text, f.confidence, f.source_trust,
                   f.local_only, f.sensitivity, f.source_episodes,
                   f.valid_at, f.invalid_at, f.created_at, f.expired_at
            FROM facts f
            JOIN entities se ON se.id = f.source_id
            JOIN entities te ON te.id = f.target_id
            WHERE f.tenant_id = $1 AND f.user_id = $2
              AND f.source_id = $3
              AND f.expired_at IS NULL
              AND ($4::text IS NULL OR f.relation = $4)
            ORDER BY f.created_at DESC, f.id ASC
            LIMIT $5
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(source_id)
        .bind(rel)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.iter().map(map_fact).collect())
    }

    async fn search_facts_fts(
        &self,
        scope: &MemoryScope,
        query: &str,
        allow_cloud: bool,
        include_history: bool,
        as_of: Option<DateTime<Utc>>,
        limit: i64,
    ) -> Result<Vec<(Fact, f32)>> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let rows = sqlx::query(
            r#"
            SELECT f.id, f.tenant_id, f.user_id, f.source_id, f.target_id,
                   se.name AS source_name, te.name AS target_name,
                   f.relation, f.fact_text, f.confidence, f.source_trust,
                   f.local_only, f.sensitivity, f.source_episodes,
                   f.valid_at, f.invalid_at, f.created_at, f.expired_at,
                   ts_rank_cd(f.tsv, plainto_tsquery('english', $3))::real AS score
            FROM facts f
            JOIN entities se ON se.id = f.source_id
            JOIN entities te ON te.id = f.target_id
            WHERE f.tenant_id = $1 AND f.user_id = $2
              AND ($4::boolean = FALSE OR f.local_only = FALSE)
              AND (
                    ($5::boolean = TRUE)
                 OR ($6::timestamptz IS NULL AND f.expired_at IS NULL)
                 OR ($6::timestamptz IS NOT NULL AND f.created_at <= $6 AND (f.expired_at IS NULL OR f.expired_at > $6))
              )
              AND f.tsv @@ plainto_tsquery('english', $3)
            ORDER BY score DESC, f.created_at DESC, f.id ASC
            LIMIT $7
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(query)
        .bind(allow_cloud)
        .bind(include_history)
        .bind(as_of)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .iter()
            .map(|r| (map_fact(r), r.get::<f32, _>("score")))
            .collect())
    }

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
    ) -> Result<Vec<(Fact, f32)>> {
        let vec = Vector::from(embedding.to_vec());
        let rows = sqlx::query(
            r#"
            SELECT f.id, f.tenant_id, f.user_id, f.source_id, f.target_id,
                   se.name AS source_name, te.name AS target_name,
                   f.relation, f.fact_text, f.confidence, f.source_trust,
                   f.local_only, f.sensitivity, f.source_episodes,
                   f.valid_at, f.invalid_at, f.created_at, f.expired_at,
                   (1.0 - (f.embedding <=> $3))::real AS score
            FROM facts f
            JOIN entities se ON se.id = f.source_id
            JOIN entities te ON te.id = f.target_id
            WHERE f.tenant_id = $1 AND f.user_id = $2
              AND f.embedding IS NOT NULL
              AND f.embedding_model = $4
              AND ($5::boolean = FALSE OR f.local_only = FALSE)
              AND (
                    ($6::boolean = TRUE)
                 OR ($7::timestamptz IS NULL AND f.expired_at IS NULL)
                 OR ($7::timestamptz IS NOT NULL AND f.created_at <= $7 AND (f.expired_at IS NULL OR f.expired_at > $7))
              )
            ORDER BY f.embedding <=> $3 ASC, f.created_at DESC, f.id ASC
            LIMIT $8
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(vec)
        .bind(embedding_model)
        .bind(allow_cloud)
        .bind(include_history)
        .bind(as_of)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .iter()
            .map(|r| (map_fact(r), r.get::<f32, _>("score")))
            .collect())
    }

    /// Recursive-CTE bidirectional 1..=depth hop traversal over the memory graph.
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
    ) -> Result<Vec<GraphEdge>> {
        if seed_entity_ids.is_empty() || depth <= 0 {
            return Ok(Vec::new());
        }
        let rows = sqlx::query(
            r#"
            WITH RECURSIVE walk AS (
                SELECT
                    f.id AS fact_id,
                    f.source_id,
                    f.target_id,
                    f.relation,
                    f.fact_text,
                    f.confidence,
                    f.valid_at,
                    f.invalid_at,
                    f.expired_at,
                    1 AS depth,
                    ARRAY[f.source_id, f.target_id] AS visited_nodes,
                    ARRAY[f.id] AS visited_edges
                FROM facts f
                WHERE f.tenant_id = $1 AND f.user_id = $2
                  AND (f.source_id = ANY($3) OR f.target_id = ANY($3))
                  AND ($5::boolean = FALSE OR f.local_only = FALSE)
                  AND (
                        ($6::boolean = TRUE)
                     OR ($7::timestamptz IS NULL AND f.expired_at IS NULL)
                     OR ($7::timestamptz IS NOT NULL AND f.created_at <= $7 AND (f.expired_at IS NULL OR f.expired_at > $7))
                  )

                UNION ALL

                SELECT
                    f.id AS fact_id,
                    f.source_id,
                    f.target_id,
                    f.relation,
                    f.fact_text,
                    f.confidence,
                    f.valid_at,
                    f.invalid_at,
                    f.expired_at,
                    w.depth + 1 AS depth,
                    w.visited_nodes || ARRAY[
                        CASE WHEN f.source_id = ANY(w.visited_nodes) THEN f.target_id ELSE f.source_id END
                    ],
                    w.visited_edges || f.id
                FROM walk w
                JOIN facts f
                  ON f.tenant_id = $1 AND f.user_id = $2
                 AND (f.source_id = ANY(w.visited_nodes) OR f.target_id = ANY(w.visited_nodes))
                WHERE w.depth < $4
                  AND NOT (f.id = ANY(w.visited_edges))
                  AND ($5::boolean = FALSE OR f.local_only = FALSE)
                  AND (
                        ($6::boolean = TRUE)
                     OR ($7::timestamptz IS NULL AND f.expired_at IS NULL)
                     OR ($7::timestamptz IS NOT NULL AND f.created_at <= $7 AND (f.expired_at IS NULL OR f.expired_at > $7))
                  )
            )
            SELECT DISTINCT ON (w.fact_id)
                w.fact_id, w.source_id, se.name AS source_name,
                w.relation, w.target_id, te.name AS target_name,
                w.fact_text, w.confidence, w.valid_at, w.invalid_at, w.expired_at, w.depth
            FROM walk w
            JOIN entities se ON se.id = w.source_id
            JOIN entities te ON te.id = w.target_id
            ORDER BY w.fact_id, w.depth ASC
            LIMIT $8
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(seed_entity_ids)
        .bind(depth.clamp(1, 4))
        .bind(allow_cloud)
        .bind(include_history)
        .bind(as_of)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .iter()
            .map(|r| GraphEdge {
                fact_id: r.get("fact_id"),
                source_id: r.get("source_id"),
                source_name: r.get("source_name"),
                relation: r.get("relation"),
                target_id: r.get("target_id"),
                target_name: r.get("target_name"),
                fact_text: r.get("fact_text"),
                confidence: r.get("confidence"),
                valid_at: r.get("valid_at"),
                invalid_at: r.get("invalid_at"),
                expired_at: r.get("expired_at"),
                depth: r.get("depth"),
            })
            .collect())
    }

    // -----------------------------------------------------------------------
    // Chunks (documents & code)
    // -----------------------------------------------------------------------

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
    ) -> Result<Chunk> {
        let vec = embedding.map(|v| Vector::from(v.to_vec()));
        let row = sqlx::query(
            r#"
            INSERT INTO chunks
                (tenant_id, user_id, source_uri, chunk_type, content, local_only, sensitivity, metadata, embedding, embedding_model)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            RETURNING id, tenant_id, user_id, source_uri, chunk_type, content, local_only, sensitivity, metadata, created_at
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(source_uri)
        .bind(chunk_type)
        .bind(content)
        .bind(local_only)
        .bind(sensitivity)
        .bind(metadata)
        .bind(vec)
        .bind(embedding_model)
        .fetch_one(&self.pool)
        .await?;

        Ok(map_chunk(&row))
    }

    async fn search_chunks_fts(
        &self,
        scope: &MemoryScope,
        query: &str,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Chunk, f32)>> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, source_uri, chunk_type, content, local_only, sensitivity, metadata, created_at,
                   ts_rank_cd(tsv, plainto_tsquery('english', $3))::real AS score
            FROM chunks
            WHERE tenant_id = $1 AND user_id = $2
              AND ($4::boolean = FALSE OR local_only = FALSE)
              AND tsv @@ plainto_tsquery('english', $3)
            ORDER BY score DESC, created_at DESC, id ASC
            LIMIT $5
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(query)
        .bind(allow_cloud)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .iter()
            .map(|r| (map_chunk(r), r.get::<f32, _>("score")))
            .collect())
    }

    async fn search_chunks_vec(
        &self,
        scope: &MemoryScope,
        embedding: &[f32],
        embedding_model: &str,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Chunk, f32)>> {
        let vec = Vector::from(embedding.to_vec());
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, source_uri, chunk_type, content, local_only, sensitivity, metadata, created_at,
                   (1.0 - (embedding <=> $3))::real AS score
            FROM chunks
            WHERE tenant_id = $1 AND user_id = $2
              AND embedding IS NOT NULL
              AND embedding_model = $4
              AND ($5::boolean = FALSE OR local_only = FALSE)
            ORDER BY embedding <=> $3 ASC, created_at DESC, id ASC
            LIMIT $6
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(vec)
        .bind(embedding_model)
        .bind(allow_cloud)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .iter()
            .map(|r| (map_chunk(r), r.get::<f32, _>("score")))
            .collect())
    }

    // -----------------------------------------------------------------------
    // Context snapshots (audit log)
    // -----------------------------------------------------------------------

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
    ) -> Result<Uuid> {
        let cit_json = serde_json::to_value(citations)?;
        let row = sqlx::query(
            r#"
            INSERT INTO context_snapshots
                (tenant_id, user_id, session_id, query, bundle_hash, token_count, system_context, citations, model_name, allow_cloud)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            RETURNING id
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(session_id)
        .bind(query)
        .bind(bundle_hash)
        .bind(token_count as i32)
        .bind(system_context)
        .bind(cit_json)
        .bind(model_name)
        .bind(allow_cloud)
        .fetch_one(&self.pool)
        .await?;

        Ok(row.get("id"))
    }

    // -----------------------------------------------------------------------
    // Background compile queue (SKIP LOCKED)
    // -----------------------------------------------------------------------

    async fn enqueue_compile_job(
        &self,
        scope: &MemoryScope,
        session_id: &str,
        episode_ids: &[Uuid],
        local_only: bool,
    ) -> Result<Uuid> {
        let row = sqlx::query(
            r#"
            INSERT INTO compile_jobs (tenant_id, user_id, session_id, episode_ids, local_only)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING id
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(session_id)
        .bind(episode_ids)
        .bind(local_only)
        .fetch_one(&self.pool)
        .await?;

        Ok(row.get("id"))
    }

    async fn claim_next_compile_job(&self) -> Result<Option<CompileJob>> {
        let row = sqlx::query(
            r#"
            UPDATE compile_jobs
            SET status = 'processing', attempts = attempts + 1, updated_at = now()
            WHERE id = (
                SELECT id FROM compile_jobs
                WHERE status = 'pending' AND run_after <= now()
                ORDER BY created_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            RETURNING id, tenant_id, user_id, session_id, episode_ids, local_only, attempts
            "#,
        )
        .fetch_optional(&self.pool)
        .await?;

        Ok(row.map(|r| CompileJob {
            id: r.get("id"),
            tenant_id: r.get("tenant_id"),
            user_id: r.get("user_id"),
            session_id: r.get("session_id"),
            episode_ids: r.get("episode_ids"),
            local_only: r.get("local_only"),
            attempts: r.get("attempts"),
        }))
    }

    async fn mark_compile_job_done(&self, job_id: Uuid) -> Result<()> {
        sqlx::query(
            "UPDATE compile_jobs SET status = 'done', last_error = NULL, updated_at = now() WHERE id = $1",
        )
        .bind(job_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn mark_compile_job_failed(
        &self,
        job_id: Uuid,
        err: &str,
        retry: bool,
    ) -> Result<()> {
        let status = if retry { "pending" } else { "failed" };
        sqlx::query(
            r#"
            UPDATE compile_jobs
            SET status = $2,
                last_error = $3,
                run_after = CASE WHEN $2 = 'pending' THEN now() + interval '15 seconds' ELSE run_after END,
                updated_at = now()
            WHERE id = $1
            "#,
        )
        .bind(job_id)
        .bind(status)
        .bind(err)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Explorer / listing helpers
    // -----------------------------------------------------------------------

    async fn list_episodes(
        &self,
        scope: &MemoryScope,
        session_id: Option<&str>,
        limit: i64,
    ) -> Result<Vec<Episode>> {
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, session_id, agent_id, role, content, local_only,
                   sensitivity, metadata, created_at
            FROM episodes
            WHERE tenant_id = $1 AND user_id = $2
              AND ($3::text IS NULL OR session_id = $3)
            ORDER BY created_at DESC, id ASC
            LIMIT $4
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(session_id)
        .bind(limit.clamp(1, 500))
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.iter().map(map_episode).collect())
    }

    async fn list_facts(
        &self,
        scope: &MemoryScope,
        include_history: bool,
        limit: i64,
    ) -> Result<Vec<Fact>> {
        let rows = sqlx::query(
            r#"
            SELECT f.id, f.tenant_id, f.user_id, f.source_id, f.target_id,
                   se.name AS source_name, te.name AS target_name,
                   f.relation, f.fact_text, f.confidence, f.source_trust,
                   f.local_only, f.sensitivity, f.source_episodes,
                   f.valid_at, f.invalid_at, f.created_at, f.expired_at
            FROM facts f
            JOIN entities se ON se.id = f.source_id
            JOIN entities te ON te.id = f.target_id
            WHERE f.tenant_id = $1 AND f.user_id = $2
              AND ($3::boolean = TRUE OR f.expired_at IS NULL)
            ORDER BY f.created_at DESC, f.id ASC
            LIMIT $4
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(include_history)
        .bind(limit.clamp(1, 500))
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.iter().map(map_fact).collect())
    }

    async fn list_entities(&self, scope: &MemoryScope, limit: i64) -> Result<Vec<Entity>> {
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, name, normalized_name, entity_type, summary,
                   local_only, created_at, updated_at
            FROM entities
            WHERE tenant_id = $1 AND user_id = $2
            ORDER BY updated_at DESC, name ASC
            LIMIT $3
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(limit.clamp(1, 500))
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.iter().map(map_entity).collect())
    }

    async fn get_stats(&self, scope: &MemoryScope) -> Result<MemoryStats> {
        let row = sqlx::query(
            r#"
            SELECT
                (SELECT COUNT(*) FROM episodes WHERE tenant_id = $1 AND user_id = $2) AS episodes,
                (SELECT COUNT(*) FROM entities WHERE tenant_id = $1 AND user_id = $2) AS entities,
                (SELECT COUNT(*) FROM facts WHERE tenant_id = $1 AND user_id = $2 AND expired_at IS NULL) AS active_facts,
                (SELECT COUNT(*) FROM facts WHERE tenant_id = $1 AND user_id = $2 AND expired_at IS NOT NULL) AS expired_facts,
                (SELECT COUNT(*) FROM memory_blocks WHERE tenant_id = $1 AND user_id = $2) AS memory_blocks,
                (SELECT COUNT(*) FROM chunks WHERE tenant_id = $1 AND user_id = $2) AS chunks,
                (SELECT COUNT(*) FROM context_snapshots WHERE tenant_id = $1 AND user_id = $2) AS snapshots,
                (SELECT COUNT(*) FROM compile_jobs WHERE tenant_id = $1 AND user_id = $2 AND status = 'pending') AS pending_jobs
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .fetch_one(&self.pool)
        .await?;

        Ok(MemoryStats {
            episodes: row.get("episodes"),
            entities: row.get("entities"),
            active_facts: row.get("active_facts"),
            expired_facts: row.get("expired_facts"),
            memory_blocks: row.get("memory_blocks"),
            chunks: row.get("chunks"),
            snapshots: row.get("snapshots"),
            pending_jobs: row.get("pending_jobs"),
        })
    }

    // -----------------------------------------------------------------------
    // Privacy / GDPR erasure
    // -----------------------------------------------------------------------

    /// Permanently erases all memory data for a single `(tenant_id, user_id)`.
    async fn delete_user_data(&self, scope: &MemoryScope) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        let queries: [&'static str; 7] = [
            "DELETE FROM compile_jobs WHERE tenant_id = $1 AND user_id = $2",
            "DELETE FROM context_snapshots WHERE tenant_id = $1 AND user_id = $2",
            "DELETE FROM chunks WHERE tenant_id = $1 AND user_id = $2",
            "DELETE FROM facts WHERE tenant_id = $1 AND user_id = $2",
            "DELETE FROM entities WHERE tenant_id = $1 AND user_id = $2",
            "DELETE FROM memory_blocks WHERE tenant_id = $1 AND user_id = $2",
            "DELETE FROM episodes WHERE tenant_id = $1 AND user_id = $2",
        ];
        for sql in queries {
            sqlx::query(sql)
                .bind(&scope.tenant_id)
                .bind(&scope.user_id)
                .execute(&mut *tx)
                .await?;
        }
        tx.commit().await?;
        Ok(())
    }
}

fn map_episode(row: &PgRow) -> Episode {
    Episode {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        session_id: row.get("session_id"),
        agent_id: row.get("agent_id"),
        role: row.get("role"),
        content: row.get("content"),
        local_only: row.get("local_only"),
        sensitivity: row.get("sensitivity"),
        metadata: row.get("metadata"),
        created_at: row.get("created_at"),
    }
}

fn map_block(row: &PgRow) -> MemoryBlock {
    MemoryBlock {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        label: row.get("label"),
        value: row.get("value"),
        char_limit: row.get("char_limit"),
        version: row.get("version"),
        local_only: row.get("local_only"),
        updated_at: row.get("updated_at"),
    }
}

fn map_entity(row: &PgRow) -> Entity {
    Entity {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        name: row.get("name"),
        normalized_name: row.get("normalized_name"),
        entity_type: row.get("entity_type"),
        summary: row.get("summary"),
        local_only: row.get("local_only"),
        created_at: row.get("created_at"),
        updated_at: row.get("updated_at"),
    }
}

fn map_fact(row: &PgRow) -> Fact {
    Fact {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        source_id: row.get("source_id"),
        target_id: row.get("target_id"),
        source_name: row.try_get("source_name").ok(),
        target_name: row.try_get("target_name").ok(),
        relation: row.get("relation"),
        fact_text: row.get("fact_text"),
        confidence: row.get("confidence"),
        source_trust: row.get("source_trust"),
        local_only: row.get("local_only"),
        sensitivity: row.get("sensitivity"),
        source_episodes: row.get("source_episodes"),
        valid_at: row.get("valid_at"),
        invalid_at: row.get("invalid_at"),
        created_at: row.get("created_at"),
        expired_at: row.get("expired_at"),
    }
}

fn map_chunk(row: &PgRow) -> Chunk {
    Chunk {
        id: row.get("id"),
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        source_uri: row.get("source_uri"),
        chunk_type: row.get("chunk_type"),
        content: row.get("content"),
        local_only: row.get("local_only"),
        sensitivity: row.get("sensitivity"),
        metadata: row.get("metadata"),
        created_at: row.get("created_at"),
    }
}
