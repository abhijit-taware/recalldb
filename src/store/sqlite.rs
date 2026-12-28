use crate::error::{MemError, Result};
use crate::store::MemoryStore;
use crate::types::{
    normalize_entity_name, Chunk, Citation, CompileJob, Entity, Episode, Fact, GraphEdge,
    MemoryBlock, MemoryScope, MemoryStats, NewEpisode,
};
use async_trait::async_trait;
use chrono::{DateTime, SecondsFormat, Utc};
use serde_json::Value;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteRow};
use sqlx::{Row, SqlitePool};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::str::FromStr;
use std::time::Duration;
use uuid::Uuid;

/// Embedded, zero-setup SQLite storage backend (bundled SQLite + FTS5 + pure-Rust cosine search).
/// Ships directly inside your Rust binary—no external database server or DLLs required.
#[derive(Clone)]
pub struct SqliteStore {
    pool: SqlitePool,
}

impl SqliteStore {
    pub fn new(pool: SqlitePool) -> Self {
        Self { pool }
    }

    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    /// Opens (or creates) an embedded SQLite database file with WAL mode and foreign keys enabled.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let opts = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .foreign_keys(true)
            .busy_timeout(Duration::from_secs(5));

        let pool = SqlitePoolOptions::new()
            .max_connections(5)
            .connect_with(opts)
            .await?;

        Ok(Self { pool })
    }

    /// Opens an in-memory SQLite database (great for tests and ephemeral runs).
    pub async fn open_in_memory() -> Result<Self> {
        let opts = SqliteConnectOptions::from_str("sqlite::memory:")?
            .foreign_keys(true)
            .busy_timeout(Duration::from_secs(5));

        // Single connection keeps the in-memory DB alive across queries.
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(opts)
            .await?;

        Ok(Self { pool })
    }

    async fn load_entity_names(
        &self,
        scope: &MemoryScope,
        ids: &[Uuid],
    ) -> Result<HashMap<Uuid, String>> {
        let mut map = HashMap::new();
        if ids.is_empty() {
            return Ok(map);
        }
        let rows = sqlx::query(
            "SELECT id, name FROM entities WHERE tenant_id = ? AND user_id = ?",
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .fetch_all(&self.pool)
        .await?;

        let needed: HashSet<Uuid> = ids.iter().copied().collect();
        for row in rows {
            let id = parse_uuid(&row.get::<String, _>("id"))?;
            if needed.contains(&id) {
                map.insert(id, row.get("name"));
            }
        }
        Ok(map)
    }
}

#[async_trait]
impl MemoryStore for SqliteStore {
    async fn migrate(&self) -> Result<()> {
        sqlx::migrate!("./migrations/sqlite").run(&self.pool).await?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Episodes
    // -----------------------------------------------------------------------

    async fn insert_episode(
        &self,
        ep: &NewEpisode,
        embedding: Option<&[f32]>,
        embedding_model: Option<&str>,
    ) -> Result<Episode> {
        let id = Uuid::new_v4();
        let now = Utc::now();
        let now_s = fmt_ts(now);
        let sens_json = serde_json::to_string(&ep.sensitivity)?;
        let meta_json = serde_json::to_string(&ep.metadata)?;
        let blob = embedding.map(pack_f32);

        sqlx::query(
            r#"
            INSERT INTO episodes
                (id, tenant_id, user_id, session_id, agent_id, role, content, local_only,
                 sensitivity, metadata, embedding, embedding_model, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(id.to_string())
        .bind(&ep.scope.tenant_id)
        .bind(&ep.scope.user_id)
        .bind(&ep.session_id)
        .bind(&ep.agent_id)
        .bind(&ep.role)
        .bind(&ep.content)
        .bind(if ep.local_only { 1i64 } else { 0i64 })
        .bind(sens_json)
        .bind(meta_json)
        .bind(blob)
        .bind(embedding_model)
        .bind(&now_s)
        .execute(&self.pool)
        .await?;

        Ok(Episode {
            id,
            tenant_id: ep.scope.tenant_id.clone(),
            user_id: ep.scope.user_id.clone(),
            session_id: ep.session_id.clone(),
            agent_id: ep.agent_id.clone(),
            role: ep.role.clone(),
            content: ep.content.clone(),
            local_only: ep.local_only,
            sensitivity: ep.sensitivity.clone(),
            metadata: ep.metadata.clone(),
            created_at: now,
        })
    }

    async fn get_episodes_by_ids(
        &self,
        scope: &MemoryScope,
        ids: &[Uuid],
    ) -> Result<Vec<Episode>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let wanted: HashSet<String> = ids.iter().map(Uuid::to_string).collect();
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, session_id, agent_id, role, content, local_only,
                   sensitivity, metadata, created_at
            FROM episodes
            WHERE tenant_id = ? AND user_id = ?
            ORDER BY created_at ASC, id ASC
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::new();
        for row in rows {
            let id_s: String = row.get("id");
            if wanted.contains(&id_s) {
                out.push(map_episode(&row)?);
            }
        }
        Ok(out)
    }

    async fn get_recent_turns(
        &self,
        scope: &MemoryScope,
        session_id: &str,
        limit: i64,
    ) -> Result<Vec<Episode>> {
        let mut rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, session_id, agent_id, role, content, local_only,
                   sensitivity, metadata, created_at
            FROM episodes
            WHERE tenant_id = ? AND user_id = ? AND session_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(session_id)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        rows.reverse();
        rows.iter().map(map_episode).collect()
    }

    async fn search_episodes_fts(
        &self,
        scope: &MemoryScope,
        query: &str,
        exclude_session: Option<&str>,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Episode, f32)>> {
        let Some(fts_q) = sanitize_fts_query(query) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query(
            r#"
            SELECT e.id, e.tenant_id, e.user_id, e.session_id, e.agent_id, e.role, e.content,
                   e.local_only, e.sensitivity, e.metadata, e.created_at,
                   (-bm25(episodes_fts)) AS score
            FROM episodes_fts
            JOIN episodes e ON e.rowid = episodes_fts.rowid
            WHERE episodes_fts MATCH ?
              AND e.tenant_id = ?
              AND e.user_id = ?
              AND (? IS NULL OR e.session_id <> ?)
              AND (? = 0 OR e.local_only = 0)
            ORDER BY score DESC, e.created_at DESC, e.id ASC
            LIMIT ?
            "#,
        )
        .bind(&fts_q)
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(exclude_session)
        .bind(exclude_session)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        rows.iter()
            .map(|r| Ok((map_episode(r)?, r.get::<f64, _>("score") as f32)))
            .collect()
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
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, session_id, agent_id, role, content, local_only,
                   sensitivity, metadata, created_at, embedding
            FROM episodes
            WHERE tenant_id = ? AND user_id = ?
              AND embedding IS NOT NULL
              AND embedding_model = ?
              AND (? IS NULL OR session_id <> ?)
              AND (? = 0 OR local_only = 0)
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(embedding_model)
        .bind(exclude_session)
        .bind(exclude_session)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .fetch_all(&self.pool)
        .await?;

        let mut scored = Vec::new();
        for row in rows {
            let blob: Vec<u8> = row.get("embedding");
            let vec = unpack_f32(&blob);
            if vec.len() == embedding.len() {
                let score = cosine_similarity(embedding, &vec);
                scored.push((map_episode(&row)?, score));
            }
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.0.created_at.cmp(&a.0.created_at))
                .then_with(|| a.0.id.cmp(&b.0.id))
        });
        scored.truncate(limit.max(0) as usize);
        Ok(scored)
    }

    // -----------------------------------------------------------------------
    // Core memory blocks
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
            WHERE tenant_id = ? AND user_id = ?
              AND (? = 0 OR local_only = 0)
            ORDER BY label ASC
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(map_block).collect()
    }

    async fn upsert_memory_block(
        &self,
        scope: &MemoryScope,
        label: &str,
        value: &str,
        char_limit: i32,
        local_only: bool,
    ) -> Result<MemoryBlock> {
        let id = Uuid::new_v4();
        let now_s = fmt_ts(Utc::now());
        let truncated: String = value.chars().take(char_limit.max(64) as usize).collect();

        sqlx::query(
            r#"
            INSERT INTO memory_blocks (id, tenant_id, user_id, label, value, char_limit, version, local_only, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT (tenant_id, user_id, label)
            DO UPDATE SET
                value = excluded.value,
                char_limit = excluded.char_limit,
                local_only = CASE WHEN memory_blocks.local_only = 1 OR excluded.local_only = 1 THEN 1 ELSE 0 END,
                version = memory_blocks.version + 1,
                updated_at = excluded.updated_at
            "#,
        )
        .bind(id.to_string())
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(label)
        .bind(&truncated)
        .bind(char_limit)
        .bind(if local_only { 1i64 } else { 0i64 })
        .bind(&now_s)
        .execute(&self.pool)
        .await?;

        let row = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, label, value, char_limit, version, local_only, updated_at
            FROM memory_blocks
            WHERE tenant_id = ? AND user_id = ? AND label = ?
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(label)
        .fetch_one(&self.pool)
        .await?;

        map_block(&row)
    }

    async fn replace_in_memory_block(
        &self,
        scope: &MemoryScope,
        label: &str,
        old_text: &str,
        new_text: &str,
    ) -> Result<MemoryBlock> {
        let existing = sqlx::query(
            "SELECT value, char_limit, local_only FROM memory_blocks WHERE tenant_id = ? AND user_id = ? AND label = ?",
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
        let local_only: bool = row.get::<i64, _>("local_only") != 0;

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
    // Entities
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

        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, name, normalized_name, entity_type, summary,
                   local_only, embedding, embedding_model, created_at, updated_at
            FROM entities
            WHERE tenant_id = ? AND user_id = ?
            ORDER BY updated_at DESC
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .fetch_all(&self.pool)
        .await?;

        // 1. Exact normalized match
        for row in &rows {
            let rn: String = row.get("normalized_name");
            if rn == norm {
                return Ok(Some(map_entity(row)?));
            }
        }

        // 2. Fuzzy trigram Jaccard similarity
        let mut best_trgm: Option<(f32, &SqliteRow)> = None;
        for row in &rows {
            let rn: String = row.get("normalized_name");
            let sim = trigram_similarity(&norm, &rn);
            if sim >= trgm_threshold
                && best_trgm.as_ref().map(|(s, _)| sim > *s).unwrap_or(true)
            {
                best_trgm = Some((sim, row));
            }
        }
        if let Some((_, row)) = best_trgm {
            return Ok(Some(map_entity(row)?));
        }

        // 3. Semantic cosine similarity (same embedding model)
        if let (Some(emb), Some(model)) = (embedding, embedding_model) {
            let mut best_vec: Option<(f32, &SqliteRow)> = None;
            for row in &rows {
                let row_model: Option<String> = row.get("embedding_model");
                let blob: Option<Vec<u8>> = row.get("embedding");
                if row_model.as_deref() == Some(model) {
                    if let Some(b) = blob {
                        let v = unpack_f32(&b);
                        if v.len() == emb.len() {
                            let sim = cosine_similarity(emb, &v);
                            if sim >= vec_threshold
                                && best_vec.as_ref().map(|(s, _)| sim > *s).unwrap_or(true)
                            {
                                best_vec = Some((sim, row));
                            }
                        }
                    }
                }
            }
            if let Some((_, row)) = best_vec {
                return Ok(Some(map_entity(row)?));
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
        let id = Uuid::new_v4();
        let norm = normalize_entity_name(name);
        let etype = normalize_entity_name(entity_type);
        let now_s = fmt_ts(Utc::now());
        let blob = embedding.map(pack_f32);

        sqlx::query(
            r#"
            INSERT INTO entities
                (id, tenant_id, user_id, name, normalized_name, entity_type, summary,
                 local_only, embedding, embedding_model, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (tenant_id, user_id, normalized_name, entity_type)
            DO UPDATE SET
                summary = COALESCE(excluded.summary, entities.summary),
                local_only = CASE WHEN entities.local_only = 1 OR excluded.local_only = 1 THEN 1 ELSE 0 END,
                embedding = COALESCE(excluded.embedding, entities.embedding),
                embedding_model = COALESCE(excluded.embedding_model, entities.embedding_model),
                updated_at = excluded.updated_at
            "#,
        )
        .bind(id.to_string())
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(name.trim())
        .bind(&norm)
        .bind(&etype)
        .bind(summary)
        .bind(if local_only { 1i64 } else { 0i64 })
        .bind(blob)
        .bind(embedding_model)
        .bind(&now_s)
        .bind(&now_s)
        .execute(&self.pool)
        .await?;

        let row = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, name, normalized_name, entity_type, summary,
                   local_only, created_at, updated_at
            FROM entities
            WHERE tenant_id = ? AND user_id = ? AND normalized_name = ? AND entity_type = ?
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(&norm)
        .bind(&etype)
        .fetch_one(&self.pool)
        .await?;

        map_entity(&row)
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
            SELECT id, tenant_id, user_id, name, normalized_name, entity_type, summary,
                   local_only, created_at, updated_at
            FROM entities
            WHERE tenant_id = ? AND user_id = ?
              AND (? = 0 OR local_only = 0)
            ORDER BY updated_at DESC
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .fetch_all(&self.pool)
        .await?;

        let mut scored = Vec::new();
        for row in rows {
            let ent = map_entity(&row)?;
            let exact = ent.normalized_name == norm;
            let contains = !norm.is_empty()
                && (ent.normalized_name.contains(&norm) || norm.contains(&ent.normalized_name));
            let sim = trigram_similarity(&ent.normalized_name, &norm);
            if exact || contains || sim > 0.25 {
                let rank = if exact {
                    2.0
                } else if contains {
                    1.0 + sim
                } else {
                    sim
                };
                scored.push((ent, rank));
            }
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.0.updated_at.cmp(&a.0.updated_at))
        });
        scored.truncate(limit.max(0) as usize);
        Ok(scored.into_iter().map(|(e, _)| e).collect())
    }

    // -----------------------------------------------------------------------
    // Bi-temporal facts & graph traversal
    // -----------------------------------------------------------------------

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
        let id = Uuid::new_v4();
        let now = Utc::now();
        let valid = valid_at.unwrap_or(now);
        let rel = normalize_entity_name(relation).replace(' ', "_");
        let sens_json = serde_json::to_string(sensitivity)?;
        let ep_ids: Vec<String> = source_episodes.iter().map(Uuid::to_string).collect();
        let eps_json = serde_json::to_string(&ep_ids)?;
        let blob = embedding.map(pack_f32);

        sqlx::query(
            r#"
            INSERT INTO facts (
                id, tenant_id, user_id, source_id, target_id, relation, fact_text,
                confidence, source_trust, local_only, sensitivity, source_episodes,
                valid_at, invalid_at, created_at, expired_at, embedding, embedding_model
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, ?)
            "#,
        )
        .bind(id.to_string())
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(source_id.to_string())
        .bind(target_id.to_string())
        .bind(&rel)
        .bind(fact_text.trim())
        .bind(confidence.clamp(0.0, 1.0) as f64)
        .bind(source_trust.clamp(0.0, 1.0) as f64)
        .bind(if local_only { 1i64 } else { 0i64 })
        .bind(sens_json)
        .bind(eps_json)
        .bind(fmt_ts(valid))
        .bind(fmt_ts(now))
        .bind(blob)
        .bind(embedding_model)
        .execute(&self.pool)
        .await?;

        let names = self.load_entity_names(scope, &[source_id, target_id]).await?;

        Ok(Fact {
            id,
            tenant_id: scope.tenant_id.clone(),
            user_id: scope.user_id.clone(),
            source_id,
            target_id,
            source_name: names.get(&source_id).cloned(),
            target_name: names.get(&target_id).cloned(),
            relation: rel,
            fact_text: fact_text.trim().to_string(),
            confidence: confidence.clamp(0.0, 1.0),
            source_trust: source_trust.clamp(0.0, 1.0),
            local_only,
            sensitivity: sensitivity.to_vec(),
            source_episodes: source_episodes.to_vec(),
            valid_at: Some(valid),
            invalid_at: None,
            created_at: now,
            expired_at: None,
        })
    }

    async fn confirm_fact(
        &self,
        scope: &MemoryScope,
        fact_id: Uuid,
        new_episodes: &[Uuid],
    ) -> Result<()> {
        let existing = sqlx::query(
            "SELECT confidence, source_episodes FROM facts WHERE tenant_id = ? AND user_id = ? AND id = ?",
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(fact_id.to_string())
        .fetch_optional(&self.pool)
        .await?;

        let Some(row) = existing else {
            return Ok(());
        };
        let conf = (row.get::<f64, _>("confidence") as f32 + 0.05).min(1.0);
        let mut ep_list: Vec<String> =
            serde_json::from_str(&row.get::<String, _>("source_episodes")).unwrap_or_default();
        for eid in new_episodes {
            let s = eid.to_string();
            if !ep_list.contains(&s) {
                ep_list.push(s);
            }
        }
        let eps_json = serde_json::to_string(&ep_list)?;

        sqlx::query(
            "UPDATE facts SET confidence = ?, source_episodes = ? WHERE tenant_id = ? AND user_id = ? AND id = ?",
        )
        .bind(conf as f64)
        .bind(eps_json)
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(fact_id.to_string())
        .execute(&self.pool)
        .await?;

        Ok(())
    }

    async fn invalidate_fact(
        &self,
        scope: &MemoryScope,
        fact_id: Uuid,
        invalid_at: Option<DateTime<Utc>>,
    ) -> Result<bool> {
        let now_s = fmt_ts(Utc::now());
        let inv_s = fmt_ts(invalid_at.unwrap_or_else(Utc::now));
        let res = sqlx::query(
            r#"
            UPDATE facts
            SET invalid_at = COALESCE(invalid_at, ?),
                expired_at = COALESCE(expired_at, ?)
            WHERE tenant_id = ? AND user_id = ? AND id = ? AND expired_at IS NULL
            "#,
        )
        .bind(&inv_s)
        .bind(&now_s)
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(fact_id.to_string())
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
            WHERE f.tenant_id = ? AND f.user_id = ?
              AND f.source_id = ?
              AND f.expired_at IS NULL
              AND (? IS NULL OR f.relation = ?)
            ORDER BY f.created_at DESC, f.id ASC
            LIMIT ?
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(source_id.to_string())
        .bind(rel.as_deref())
        .bind(rel.as_deref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(map_fact).collect()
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
        let Some(fts_q) = sanitize_fts_query(query) else {
            return Ok(Vec::new());
        };
        let as_of_s = as_of.map(fmt_ts);
        let rows = sqlx::query(
            r#"
            SELECT f.id, f.tenant_id, f.user_id, f.source_id, f.target_id,
                   se.name AS source_name, te.name AS target_name,
                   f.relation, f.fact_text, f.confidence, f.source_trust,
                   f.local_only, f.sensitivity, f.source_episodes,
                   f.valid_at, f.invalid_at, f.created_at, f.expired_at,
                   (-bm25(facts_fts)) AS score
            FROM facts_fts
            JOIN facts f ON f.rowid = facts_fts.rowid
            JOIN entities se ON se.id = f.source_id
            JOIN entities te ON te.id = f.target_id
            WHERE facts_fts MATCH ?
              AND f.tenant_id = ? AND f.user_id = ?
              AND (? = 0 OR f.local_only = 0)
              AND (
                    ? = 1
                 OR (? IS NULL AND f.expired_at IS NULL)
                 OR (? IS NOT NULL AND f.created_at <= ? AND (f.expired_at IS NULL OR f.expired_at > ?))
              )
            ORDER BY score DESC, f.created_at DESC, f.id ASC
            LIMIT ?
            "#,
        )
        .bind(&fts_q)
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .bind(if include_history { 1i64 } else { 0i64 })
        .bind(as_of_s.as_deref())
        .bind(as_of_s.as_deref())
        .bind(as_of_s.as_deref())
        .bind(as_of_s.as_deref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        rows.iter()
            .map(|r| Ok((map_fact(r)?, r.get::<f64, _>("score") as f32)))
            .collect()
    }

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
        let as_of_s = as_of.map(fmt_ts);
        let rows = sqlx::query(
            r#"
            SELECT f.id, f.tenant_id, f.user_id, f.source_id, f.target_id,
                   se.name AS source_name, te.name AS target_name,
                   f.relation, f.fact_text, f.confidence, f.source_trust,
                   f.local_only, f.sensitivity, f.source_episodes,
                   f.valid_at, f.invalid_at, f.created_at, f.expired_at,
                   f.embedding
            FROM facts f
            JOIN entities se ON se.id = f.source_id
            JOIN entities te ON te.id = f.target_id
            WHERE f.tenant_id = ? AND f.user_id = ?
              AND f.embedding IS NOT NULL
              AND f.embedding_model = ?
              AND (? = 0 OR f.local_only = 0)
              AND (
                    ? = 1
                 OR (? IS NULL AND f.expired_at IS NULL)
                 OR (? IS NOT NULL AND f.created_at <= ? AND (f.expired_at IS NULL OR f.expired_at > ?))
              )
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(embedding_model)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .bind(if include_history { 1i64 } else { 0i64 })
        .bind(as_of_s.as_deref())
        .bind(as_of_s.as_deref())
        .bind(as_of_s.as_deref())
        .bind(as_of_s.as_deref())
        .fetch_all(&self.pool)
        .await?;

        let mut scored = Vec::new();
        for row in rows {
            let blob: Vec<u8> = row.get("embedding");
            let vec = unpack_f32(&blob);
            if vec.len() == embedding.len() {
                scored.push((map_fact(&row)?, cosine_similarity(embedding, &vec)));
            }
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.0.created_at.cmp(&a.0.created_at))
                .then_with(|| a.0.id.cmp(&b.0.id))
        });
        scored.truncate(limit.max(0) as usize);
        Ok(scored)
    }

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

        // Load eligible facts for the user once and perform deterministic BFS in Rust.
        // Fast for embedded single-user/team graphs, avoids dynamic SQL IN lists, and guarantees
        // exact shortest-path depths and cycle freedom.
        let as_of_s = as_of.map(fmt_ts);
        let rows = sqlx::query(
            r#"
            SELECT f.id, f.source_id, se.name AS source_name,
                   f.relation, f.target_id, te.name AS target_name,
                   f.fact_text, f.confidence, f.valid_at, f.invalid_at, f.expired_at
            FROM facts f
            JOIN entities se ON se.id = f.source_id
            JOIN entities te ON te.id = f.target_id
            WHERE f.tenant_id = ? AND f.user_id = ?
              AND (? = 0 OR f.local_only = 0)
              AND (
                    ? = 1
                 OR (? IS NULL AND f.expired_at IS NULL)
                 OR (? IS NOT NULL AND f.created_at <= ? AND (f.expired_at IS NULL OR f.expired_at > ?))
              )
            ORDER BY f.created_at DESC, f.id ASC
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .bind(if include_history { 1i64 } else { 0i64 })
        .bind(as_of_s.as_deref())
        .bind(as_of_s.as_deref())
        .bind(as_of_s.as_deref())
        .bind(as_of_s.as_deref())
        .fetch_all(&self.pool)
        .await?;

        let mut all_edges = Vec::with_capacity(rows.len());
        let mut adj: HashMap<Uuid, Vec<usize>> = HashMap::new();
        for row in rows {
            let src = parse_uuid(&row.get::<String, _>("source_id"))?;
            let tgt = parse_uuid(&row.get::<String, _>("target_id"))?;
            let idx = all_edges.len();
            all_edges.push(GraphEdge {
                fact_id: parse_uuid(&row.get::<String, _>("id"))?,
                source_id: src,
                source_name: row.get("source_name"),
                relation: row.get("relation"),
                target_id: tgt,
                target_name: row.get("target_name"),
                fact_text: row.get("fact_text"),
                confidence: row.get::<f64, _>("confidence") as f32,
                valid_at: parse_opt_ts(row.get("valid_at"))?,
                invalid_at: parse_opt_ts(row.get("invalid_at"))?,
                expired_at: parse_opt_ts(row.get("expired_at"))?,
                depth: 0,
            });
            adj.entry(src).or_default().push(idx);
            adj.entry(tgt).or_default().push(idx);
        }

        let max_depth = depth.clamp(1, 4);
        let mut frontier: HashSet<Uuid> = seed_entity_ids.iter().copied().collect();
        let mut visited_nodes: HashSet<Uuid> = frontier.clone();
        let mut visited_edges: HashSet<Uuid> = HashSet::new();
        let mut result = Vec::new();

        for d in 1..=max_depth {
            let mut next_frontier = HashSet::new();
            for node in &frontier {
                if let Some(edge_indices) = adj.get(node) {
                    for &idx in edge_indices {
                        let edge = &all_edges[idx];
                        if visited_edges.insert(edge.fact_id) {
                            let mut cloned = edge.clone();
                            cloned.depth = d;
                            result.push(cloned);
                            if result.len() >= limit.max(0) as usize {
                                return Ok(result);
                            }
                            if visited_nodes.insert(edge.source_id) {
                                next_frontier.insert(edge.source_id);
                            }
                            if visited_nodes.insert(edge.target_id) {
                                next_frontier.insert(edge.target_id);
                            }
                        }
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }

        Ok(result)
    }

    // -----------------------------------------------------------------------
    // Chunks
    // -----------------------------------------------------------------------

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
        let id = Uuid::new_v4();
        let now = Utc::now();
        let sens_json = serde_json::to_string(sensitivity)?;
        let meta_json = serde_json::to_string(metadata)?;
        let blob = embedding.map(pack_f32);

        sqlx::query(
            r#"
            INSERT INTO chunks
                (id, tenant_id, user_id, source_uri, chunk_type, content, local_only,
                 sensitivity, metadata, embedding, embedding_model, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(id.to_string())
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(source_uri)
        .bind(chunk_type)
        .bind(content)
        .bind(if local_only { 1i64 } else { 0i64 })
        .bind(sens_json)
        .bind(meta_json)
        .bind(blob)
        .bind(embedding_model)
        .bind(fmt_ts(now))
        .execute(&self.pool)
        .await?;

        Ok(Chunk {
            id,
            tenant_id: scope.tenant_id.clone(),
            user_id: scope.user_id.clone(),
            source_uri: source_uri.to_string(),
            chunk_type: chunk_type.to_string(),
            content: content.to_string(),
            local_only,
            sensitivity: sensitivity.to_vec(),
            metadata: metadata.clone(),
            created_at: now,
        })
    }

    async fn search_chunks_fts(
        &self,
        scope: &MemoryScope,
        query: &str,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Chunk, f32)>> {
        let Some(fts_q) = sanitize_fts_query(query) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query(
            r#"
            SELECT c.id, c.tenant_id, c.user_id, c.source_uri, c.chunk_type, c.content,
                   c.local_only, c.sensitivity, c.metadata, c.created_at,
                   (-bm25(chunks_fts)) AS score
            FROM chunks_fts
            JOIN chunks c ON c.rowid = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
              AND c.tenant_id = ? AND c.user_id = ?
              AND (? = 0 OR c.local_only = 0)
            ORDER BY score DESC, c.created_at DESC, c.id ASC
            LIMIT ?
            "#,
        )
        .bind(&fts_q)
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        rows.iter()
            .map(|r| Ok((map_chunk(r)?, r.get::<f64, _>("score") as f32)))
            .collect()
    }

    async fn search_chunks_vec(
        &self,
        scope: &MemoryScope,
        embedding: &[f32],
        embedding_model: &str,
        allow_cloud: bool,
        limit: i64,
    ) -> Result<Vec<(Chunk, f32)>> {
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, source_uri, chunk_type, content, local_only,
                   sensitivity, metadata, created_at, embedding
            FROM chunks
            WHERE tenant_id = ? AND user_id = ?
              AND embedding IS NOT NULL
              AND embedding_model = ?
              AND (? = 0 OR local_only = 0)
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(embedding_model)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .fetch_all(&self.pool)
        .await?;

        let mut scored = Vec::new();
        for row in rows {
            let blob: Vec<u8> = row.get("embedding");
            let vec = unpack_f32(&blob);
            if vec.len() == embedding.len() {
                scored.push((map_chunk(&row)?, cosine_similarity(embedding, &vec)));
            }
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.0.created_at.cmp(&a.0.created_at))
                .then_with(|| a.0.id.cmp(&b.0.id))
        });
        scored.truncate(limit.max(0) as usize);
        Ok(scored)
    }

    // -----------------------------------------------------------------------
    // Context snapshots
    // -----------------------------------------------------------------------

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
        let id = Uuid::new_v4();
        let cit_json = serde_json::to_string(citations)?;
        sqlx::query(
            r#"
            INSERT INTO context_snapshots
                (id, tenant_id, user_id, session_id, query, bundle_hash, token_count,
                 system_context, citations, model_name, allow_cloud, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(id.to_string())
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(session_id)
        .bind(query)
        .bind(bundle_hash)
        .bind(token_count as i64)
        .bind(system_context)
        .bind(cit_json)
        .bind(model_name)
        .bind(if allow_cloud { 1i64 } else { 0i64 })
        .bind(fmt_ts(Utc::now()))
        .execute(&self.pool)
        .await?;

        Ok(id)
    }

    // -----------------------------------------------------------------------
    // Background compile queue
    // -----------------------------------------------------------------------

    async fn enqueue_compile_job(
        &self,
        scope: &MemoryScope,
        session_id: &str,
        episode_ids: &[Uuid],
        local_only: bool,
    ) -> Result<Uuid> {
        let id = Uuid::new_v4();
        let now_s = fmt_ts(Utc::now());
        let eps: Vec<String> = episode_ids.iter().map(Uuid::to_string).collect();
        let eps_json = serde_json::to_string(&eps)?;

        sqlx::query(
            r#"
            INSERT INTO compile_jobs
                (id, tenant_id, user_id, session_id, episode_ids, local_only, status,
                 attempts, run_after, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?, ?)
            "#,
        )
        .bind(id.to_string())
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(session_id)
        .bind(eps_json)
        .bind(if local_only { 1i64 } else { 0i64 })
        .bind(&now_s)
        .bind(&now_s)
        .bind(&now_s)
        .execute(&self.pool)
        .await?;

        Ok(id)
    }

    async fn claim_next_compile_job(&self) -> Result<Option<CompileJob>> {
        let now_s = fmt_ts(Utc::now());
        let mut tx = self.pool.begin().await?;

        let candidate = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, session_id, episode_ids, local_only, attempts
            FROM compile_jobs
            WHERE status = 'pending' AND run_after <= ?
            ORDER BY created_at ASC
            LIMIT 1
            "#,
        )
        .bind(&now_s)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(row) = candidate else {
            tx.commit().await?;
            return Ok(None);
        };

        let id_s: String = row.get("id");
        let new_attempts = row.get::<i32, _>("attempts") + 1;
        sqlx::query(
            "UPDATE compile_jobs SET status = 'processing', attempts = ?, updated_at = ? WHERE id = ?",
        )
        .bind(new_attempts)
        .bind(&now_s)
        .bind(&id_s)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;

        let ep_strs: Vec<String> =
            serde_json::from_str(&row.get::<String, _>("episode_ids")).unwrap_or_default();
        let episode_ids: Vec<Uuid> = ep_strs
            .iter()
            .filter_map(|s| Uuid::parse_str(s).ok())
            .collect();

        Ok(Some(CompileJob {
            id: parse_uuid(&id_s)?,
            tenant_id: row.get("tenant_id"),
            user_id: row.get("user_id"),
            session_id: row.get("session_id"),
            episode_ids,
            local_only: row.get::<i64, _>("local_only") != 0,
            attempts: new_attempts,
        }))
    }

    async fn mark_compile_job_done(&self, job_id: Uuid) -> Result<()> {
        sqlx::query(
            "UPDATE compile_jobs SET status = 'done', last_error = NULL, updated_at = ? WHERE id = ?",
        )
        .bind(fmt_ts(Utc::now()))
        .bind(job_id.to_string())
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn mark_compile_job_failed(&self, job_id: Uuid, err: &str, retry: bool) -> Result<()> {
        let now = Utc::now();
        let status = if retry { "pending" } else { "failed" };
        let run_after = fmt_ts(if retry {
            now + chrono::Duration::seconds(15)
        } else {
            now
        });
        sqlx::query(
            "UPDATE compile_jobs SET status = ?, last_error = ?, run_after = ?, updated_at = ? WHERE id = ?",
        )
        .bind(status)
        .bind(err)
        .bind(run_after)
        .bind(fmt_ts(now))
        .bind(job_id.to_string())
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
            WHERE tenant_id = ? AND user_id = ?
              AND (? IS NULL OR session_id = ?)
            ORDER BY created_at DESC, id ASC
            LIMIT ?
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(session_id)
        .bind(session_id)
        .bind(limit.clamp(1, 500))
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(map_episode).collect()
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
            WHERE f.tenant_id = ? AND f.user_id = ?
              AND (? = 1 OR f.expired_at IS NULL)
            ORDER BY f.created_at DESC, f.id ASC
            LIMIT ?
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(if include_history { 1i64 } else { 0i64 })
        .bind(limit.clamp(1, 500))
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(map_fact).collect()
    }

    async fn list_entities(&self, scope: &MemoryScope, limit: i64) -> Result<Vec<Entity>> {
        let rows = sqlx::query(
            r#"
            SELECT id, tenant_id, user_id, name, normalized_name, entity_type, summary,
                   local_only, created_at, updated_at
            FROM entities
            WHERE tenant_id = ? AND user_id = ?
            ORDER BY updated_at DESC, name ASC
            LIMIT ?
            "#,
        )
        .bind(&scope.tenant_id)
        .bind(&scope.user_id)
        .bind(limit.clamp(1, 500))
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(map_entity).collect()
    }

    async fn get_stats(&self, scope: &MemoryScope) -> Result<MemoryStats> {
        let count_i64 = |sql: &'static str| async move {
            let row = sqlx::query(sql)
                .bind(&scope.tenant_id)
                .bind(&scope.user_id)
                .fetch_one(&self.pool)
                .await?;
            Ok::<i64, MemError>(row.get::<i64, _>(0))
        };

        Ok(MemoryStats {
            episodes: count_i64(
                "SELECT COUNT(*) FROM episodes WHERE tenant_id = ? AND user_id = ?",
            )
            .await?,
            entities: count_i64(
                "SELECT COUNT(*) FROM entities WHERE tenant_id = ? AND user_id = ?",
            )
            .await?,
            active_facts: count_i64(
                "SELECT COUNT(*) FROM facts WHERE tenant_id = ? AND user_id = ? AND expired_at IS NULL",
            )
            .await?,
            expired_facts: count_i64(
                "SELECT COUNT(*) FROM facts WHERE tenant_id = ? AND user_id = ? AND expired_at IS NOT NULL",
            )
            .await?,
            memory_blocks: count_i64(
                "SELECT COUNT(*) FROM memory_blocks WHERE tenant_id = ? AND user_id = ?",
            )
            .await?,
            chunks: count_i64("SELECT COUNT(*) FROM chunks WHERE tenant_id = ? AND user_id = ?")
                .await?,
            snapshots: count_i64(
                "SELECT COUNT(*) FROM context_snapshots WHERE tenant_id = ? AND user_id = ?",
            )
            .await?,
            pending_jobs: count_i64(
                "SELECT COUNT(*) FROM compile_jobs WHERE tenant_id = ? AND user_id = ? AND status = 'pending'",
            )
            .await?,
        })
    }

    // -----------------------------------------------------------------------
    // Privacy / GDPR erasure
    // -----------------------------------------------------------------------

    async fn delete_user_data(&self, scope: &MemoryScope) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        let queries: [&'static str; 7] = [
            "DELETE FROM compile_jobs WHERE tenant_id = ? AND user_id = ?",
            "DELETE FROM context_snapshots WHERE tenant_id = ? AND user_id = ?",
            "DELETE FROM chunks WHERE tenant_id = ? AND user_id = ?",
            "DELETE FROM facts WHERE tenant_id = ? AND user_id = ?",
            "DELETE FROM entities WHERE tenant_id = ? AND user_id = ?",
            "DELETE FROM memory_blocks WHERE tenant_id = ? AND user_id = ?",
            "DELETE FROM episodes WHERE tenant_id = ? AND user_id = ?",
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

// ---------------------------------------------------------------------------
// Helpers: row mappers, timestamps, FTS5 sanitization, vectors, trigrams
// ---------------------------------------------------------------------------

fn fmt_ts(ts: DateTime<Utc>) -> String {
    ts.to_rfc3339_opts(SecondsFormat::Micros, true)
}

fn parse_ts(s: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| MemError::InvalidInput(format!("invalid timestamp '{s}': {e}")))
}

fn parse_opt_ts(s: Option<String>) -> Result<Option<DateTime<Utc>>> {
    match s {
        Some(v) => Ok(Some(parse_ts(&v)?)),
        None => Ok(None),
    }
}

fn parse_uuid(s: &str) -> Result<Uuid> {
    Uuid::parse_str(s).map_err(|e| MemError::InvalidInput(format!("invalid uuid '{s}': {e}")))
}

pub fn pack_f32(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &x in vec {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    bytes
}

pub fn unpack_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

/// Pure-Rust trigram Jaccard similarity (mirrors PostgreSQL `pg_trgm`).
pub fn trigram_similarity(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let ga = trigrams(a);
    let gb = trigrams(b);
    if ga.is_empty() || gb.is_empty() {
        return 0.0;
    }
    let inter = ga.intersection(&gb).count() as f32;
    let union = ga.union(&gb).count() as f32;
    inter / union
}

fn trigrams(s: &str) -> HashSet<String> {
    let padded = format!("  {s} ");
    let chars: Vec<char> = padded.chars().collect();
    if chars.len() < 3 {
        return HashSet::new();
    }
    chars
        .windows(3)
        .map(|w| w.iter().collect::<String>())
        .collect()
}

/// Converts arbitrary user chat text into a safe FTS5 MATCH expression.
pub fn sanitize_fts_query(raw: &str) -> Option<String> {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 2)
        .map(|t| format!("\"{}\"", t.to_lowercase()))
        .take(24)
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" OR "))
    }
}

fn map_episode(row: &SqliteRow) -> Result<Episode> {
    let sens: Vec<String> =
        serde_json::from_str(&row.get::<String, _>("sensitivity")).unwrap_or_default();
    let meta: Value = serde_json::from_str(&row.get::<String, _>("metadata"))
        .unwrap_or_else(|_| serde_json::json!({}));
    Ok(Episode {
        id: parse_uuid(&row.get::<String, _>("id"))?,
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        session_id: row.get("session_id"),
        agent_id: row.get("agent_id"),
        role: row.get("role"),
        content: row.get("content"),
        local_only: row.get::<i64, _>("local_only") != 0,
        sensitivity: sens,
        metadata: meta,
        created_at: parse_ts(&row.get::<String, _>("created_at"))?,
    })
}

fn map_block(row: &SqliteRow) -> Result<MemoryBlock> {
    Ok(MemoryBlock {
        id: parse_uuid(&row.get::<String, _>("id"))?,
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        label: row.get("label"),
        value: row.get("value"),
        char_limit: row.get("char_limit"),
        version: row.get("version"),
        local_only: row.get::<i64, _>("local_only") != 0,
        updated_at: parse_ts(&row.get::<String, _>("updated_at"))?,
    })
}

fn map_entity(row: &SqliteRow) -> Result<Entity> {
    Ok(Entity {
        id: parse_uuid(&row.get::<String, _>("id"))?,
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        name: row.get("name"),
        normalized_name: row.get("normalized_name"),
        entity_type: row.get("entity_type"),
        summary: row.get("summary"),
        local_only: row.get::<i64, _>("local_only") != 0,
        created_at: parse_ts(&row.get::<String, _>("created_at"))?,
        updated_at: parse_ts(&row.get::<String, _>("updated_at"))?,
    })
}

fn map_fact(row: &SqliteRow) -> Result<Fact> {
    let sens: Vec<String> =
        serde_json::from_str(&row.get::<String, _>("sensitivity")).unwrap_or_default();
    let ep_strs: Vec<String> =
        serde_json::from_str(&row.get::<String, _>("source_episodes")).unwrap_or_default();
    let source_episodes: Vec<Uuid> = ep_strs
        .iter()
        .filter_map(|s| Uuid::parse_str(s).ok())
        .collect();

    Ok(Fact {
        id: parse_uuid(&row.get::<String, _>("id"))?,
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        source_id: parse_uuid(&row.get::<String, _>("source_id"))?,
        target_id: parse_uuid(&row.get::<String, _>("target_id"))?,
        source_name: row.try_get("source_name").ok(),
        target_name: row.try_get("target_name").ok(),
        relation: row.get("relation"),
        fact_text: row.get("fact_text"),
        confidence: row.get::<f64, _>("confidence") as f32,
        source_trust: row.get::<f64, _>("source_trust") as f32,
        local_only: row.get::<i64, _>("local_only") != 0,
        sensitivity: sens,
        source_episodes,
        valid_at: parse_opt_ts(row.get("valid_at"))?,
        invalid_at: parse_opt_ts(row.get("invalid_at"))?,
        created_at: parse_ts(&row.get::<String, _>("created_at"))?,
        expired_at: parse_opt_ts(row.get("expired_at"))?,
    })
}

fn map_chunk(row: &SqliteRow) -> Result<Chunk> {
    let sens: Vec<String> =
        serde_json::from_str(&row.get::<String, _>("sensitivity")).unwrap_or_default();
    let meta: Value = serde_json::from_str(&row.get::<String, _>("metadata"))
        .unwrap_or_else(|_| serde_json::json!({}));
    Ok(Chunk {
        id: parse_uuid(&row.get::<String, _>("id"))?,
        tenant_id: row.get("tenant_id"),
        user_id: row.get("user_id"),
        source_uri: row.get("source_uri"),
        chunk_type: row.get("chunk_type"),
        content: row.get("content"),
        local_only: row.get::<i64, _>("local_only") != 0,
        sensitivity: sens,
        metadata: meta,
        created_at: parse_ts(&row.get::<String, _>("created_at"))?,
    })
}
