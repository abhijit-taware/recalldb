-- recalldb unified embedded schema for SQLite (bundled, zero external DB)
-- Mirrors PostgreSQL schema:
--   1. Append-only episodes log + FTS5
--   2. Pinned core memory blocks (Letta / Supermemory profile pattern)
--   3. Entities (graph nodes)
--   4. Bi-temporal facts (directed graph edges with provenance) + FTS5
--   5. Document & code chunks + FTS5
--   6. Deterministic context bundle snapshots (Statewave audit log)
--   7. Background compile jobs queue

-- ---------------------------------------------------------------------------
-- 1. Immutable episodes log
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS episodes (
    id              TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    agent_id        TEXT,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    local_only      INTEGER NOT NULL DEFAULT 0,
    sensitivity     TEXT NOT NULL DEFAULT '[]',   -- JSON array of strings
    metadata        TEXT NOT NULL DEFAULT '{}',   -- JSON object
    embedding       BLOB,                         -- packed little-endian f32[]
    embedding_model TEXT,
    created_at      TEXT NOT NULL                 -- RFC3339 UTC timestamp
);

CREATE INDEX IF NOT EXISTS idx_episodes_scope_time
    ON episodes (tenant_id, user_id, session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_episodes_user_time
    ON episodes (tenant_id, user_id, created_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    content,
    content='episodes',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
    INSERT INTO episodes_fts(rowid, content) VALUES (new.rowid, new.content);
END;
CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, content) VALUES('delete', old.rowid, old.content);
END;
CREATE TRIGGER IF NOT EXISTS episodes_au AFTER UPDATE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, content) VALUES('delete', old.rowid, old.content);
    INSERT INTO episodes_fts(rowid, content) VALUES (new.rowid, new.content);
END;

-- ---------------------------------------------------------------------------
-- 2. Agent-editable core memory blocks ("RAM")
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS memory_blocks (
    id              TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    label           TEXT NOT NULL,
    value           TEXT NOT NULL,
    char_limit      INTEGER NOT NULL DEFAULT 2000,
    version         INTEGER NOT NULL DEFAULT 1,
    local_only      INTEGER NOT NULL DEFAULT 0,
    updated_at      TEXT NOT NULL,
    UNIQUE (tenant_id, user_id, label)
);

CREATE INDEX IF NOT EXISTS idx_memory_blocks_scope
    ON memory_blocks (tenant_id, user_id);

-- ---------------------------------------------------------------------------
-- 3. Graph entities (nodes)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS entities (
    id              TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    name            TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    entity_type     TEXT NOT NULL,
    summary         TEXT,
    local_only      INTEGER NOT NULL DEFAULT 0,
    embedding       BLOB,
    embedding_model TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    UNIQUE (tenant_id, user_id, normalized_name, entity_type)
);

CREATE INDEX IF NOT EXISTS idx_entities_scope
    ON entities (tenant_id, user_id);
CREATE INDEX IF NOT EXISTS idx_entities_norm
    ON entities (tenant_id, user_id, normalized_name);

-- ---------------------------------------------------------------------------
-- 4. Bi-temporal facts (directed graph edges with provenance)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS facts (
    id              TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    source_id       TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    target_id       TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    relation        TEXT NOT NULL,
    fact_text       TEXT NOT NULL,
    confidence      REAL NOT NULL DEFAULT 0.8,
    source_trust    REAL NOT NULL DEFAULT 0.8,
    local_only      INTEGER NOT NULL DEFAULT 0,
    sensitivity     TEXT NOT NULL DEFAULT '[]',   -- JSON array of strings
    source_episodes TEXT NOT NULL DEFAULT '[]',   -- JSON array of UUID strings
    valid_at        TEXT,
    invalid_at      TEXT,
    created_at      TEXT NOT NULL,
    expired_at      TEXT,
    embedding       BLOB,
    embedding_model TEXT
);

CREATE INDEX IF NOT EXISTS idx_facts_active_scope
    ON facts (tenant_id, user_id, created_at DESC)
    WHERE expired_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_facts_source_active
    ON facts (tenant_id, user_id, source_id, relation)
    WHERE expired_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_facts_target_active
    ON facts (tenant_id, user_id, target_id)
    WHERE expired_at IS NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    fact_text,
    content='facts',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, fact_text) VALUES (new.rowid, new.fact_text);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, fact_text) VALUES('delete', old.rowid, old.fact_text);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, fact_text) VALUES('delete', old.rowid, old.fact_text);
    INSERT INTO facts_fts(rowid, fact_text) VALUES (new.rowid, new.fact_text);
END;

-- ---------------------------------------------------------------------------
-- 5. Document & code chunks
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunks (
    id              TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    source_uri      TEXT NOT NULL,
    chunk_type      TEXT NOT NULL DEFAULT 'doc',
    content         TEXT NOT NULL,
    local_only      INTEGER NOT NULL DEFAULT 0,
    sensitivity     TEXT NOT NULL DEFAULT '[]',
    metadata        TEXT NOT NULL DEFAULT '{}',
    embedding       BLOB,
    embedding_model TEXT,
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_scope
    ON chunks (tenant_id, user_id, created_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    content='chunks',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content) VALUES (new.rowid, new.content);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES('delete', old.rowid, old.content);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES('delete', old.rowid, old.content);
    INSERT INTO chunks_fts(rowid, content) VALUES (new.rowid, new.content);
END;

-- ---------------------------------------------------------------------------
-- 6. Deterministic context snapshots (audit log)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS context_snapshots (
    id              TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    session_id      TEXT,
    query           TEXT NOT NULL,
    bundle_hash     TEXT NOT NULL,
    token_count     INTEGER NOT NULL,
    system_context  TEXT NOT NULL,
    citations       TEXT NOT NULL DEFAULT '[]',
    model_name      TEXT,
    allow_cloud     INTEGER NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_snapshots_scope_time
    ON context_snapshots (tenant_id, user_id, created_at DESC);

-- ---------------------------------------------------------------------------
-- 7. Background compilation queue
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS compile_jobs (
    id              TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    episode_ids     TEXT NOT NULL DEFAULT '[]',   -- JSON array of UUID strings
    local_only      INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'pending',
    attempts        INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT,
    run_after       TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_compile_jobs_pending
    ON compile_jobs (run_after, created_at)
    WHERE status = 'pending';
