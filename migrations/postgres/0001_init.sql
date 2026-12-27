-- recalldb unified schema: PostgreSQL + pgvector + pg_trgm
-- Covers:
--   1. Append-only episodes log + sensitivity labels (Statewave pattern)
--   2. Pinned core memory blocks (Letta / Supermemory profile pattern)
--   3. Entities + bi-temporal facts graph (Graphiti / Cognee pattern)
--   4. Document / code chunks (Cognee / Supermemory pattern)
--   5. Deterministic context bundle snapshots (Statewave audit trail)
--   6. Background compile jobs queue (LangMem pattern)

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ---------------------------------------------------------------------------
-- 1. Immutable episodes log ("what each agent/user saw and said")
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS episodes (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    agent_id        TEXT,
    role            TEXT NOT NULL,          -- user | assistant | tool | system | doc
    content         TEXT NOT NULL,
    local_only      BOOLEAN NOT NULL DEFAULT FALSE,
    sensitivity     TEXT[] NOT NULL DEFAULT '{}',
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding       vector,                 -- unfixed dim so you control dim via config
    embedding_model TEXT,
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_episodes_scope_time
    ON episodes (tenant_id, user_id, session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_episodes_user_time
    ON episodes (tenant_id, user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_episodes_tsv
    ON episodes USING gin (tsv);

-- ---------------------------------------------------------------------------
-- 2. Agent-editable core memory blocks ("RAM")
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS memory_blocks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    label           TEXT NOT NULL,          -- e.g. user_profile | active_projects | preferences
    value           TEXT NOT NULL,
    char_limit      INT NOT NULL DEFAULT 2000,
    version         INT NOT NULL DEFAULT 1,
    local_only      BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, user_id, label)
);

CREATE INDEX IF NOT EXISTS idx_memory_blocks_scope
    ON memory_blocks (tenant_id, user_id);

-- ---------------------------------------------------------------------------
-- 3. Graph entities (nodes)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS entities (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    name            TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    entity_type     TEXT NOT NULL,          -- person | project | org | tech | file | concept
    summary         TEXT,
    local_only      BOOLEAN NOT NULL DEFAULT FALSE,
    embedding       vector,
    embedding_model TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, user_id, normalized_name, entity_type)
);

CREATE INDEX IF NOT EXISTS idx_entities_scope
    ON entities (tenant_id, user_id);
CREATE INDEX IF NOT EXISTS idx_entities_name_trgm
    ON entities USING gin (normalized_name gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- 4. Bi-temporal facts (directed graph edges with provenance)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS facts (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    source_id       UUID NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    target_id       UUID NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    relation        TEXT NOT NULL,          -- snake_case relation, e.g. uses | prefers | works_at
    fact_text       TEXT NOT NULL,          -- standalone atomic statement
    confidence      REAL NOT NULL DEFAULT 0.8,
    source_trust    REAL NOT NULL DEFAULT 0.8,
    local_only      BOOLEAN NOT NULL DEFAULT FALSE,
    sensitivity     TEXT[] NOT NULL DEFAULT '{}',
    source_episodes UUID[] NOT NULL DEFAULT '{}',
    valid_at        TIMESTAMPTZ,            -- when fact became true in the real world
    invalid_at      TIMESTAMPTZ,            -- NULL = still true in the real world
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),  -- when system learned it
    expired_at      TIMESTAMPTZ,            -- NULL = active system belief
    embedding       vector,
    embedding_model TEXT,
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('english', fact_text)) STORED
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
CREATE INDEX IF NOT EXISTS idx_facts_tsv
    ON facts USING gin (tsv);

-- ---------------------------------------------------------------------------
-- 5. Document & code chunks (RAG + graph anchor)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    source_uri      TEXT NOT NULL,
    chunk_type      TEXT NOT NULL DEFAULT 'doc',  -- doc | code | transcript
    content         TEXT NOT NULL,
    local_only      BOOLEAN NOT NULL DEFAULT FALSE,
    sensitivity     TEXT[] NOT NULL DEFAULT '{}',
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding       vector,
    embedding_model TEXT,
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_scope
    ON chunks (tenant_id, user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv
    ON chunks USING gin (tsv);

-- ---------------------------------------------------------------------------
-- 6. Deterministic context snapshots (audit trail of what each LLM call saw)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS context_snapshots (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    session_id      TEXT,
    query           TEXT NOT NULL,
    bundle_hash     TEXT NOT NULL,
    token_count     INT NOT NULL,
    system_context  TEXT NOT NULL,
    citations       JSONB NOT NULL DEFAULT '[]'::jsonb,
    model_name      TEXT,
    allow_cloud     BOOLEAN NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_snapshots_scope_time
    ON context_snapshots (tenant_id, user_id, created_at DESC);

-- ---------------------------------------------------------------------------
-- 7. Background compilation queue (Postgres-native SKIP LOCKED worker queue)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS compile_jobs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    episode_ids     UUID[] NOT NULL,
    local_only      BOOLEAN NOT NULL DEFAULT FALSE,
    status          TEXT NOT NULL DEFAULT 'pending', -- pending | processing | done | failed
    attempts        INT NOT NULL DEFAULT 0,
    last_error      TEXT,
    run_after       TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_compile_jobs_pending
    ON compile_jobs (run_after, created_at)
    WHERE status = 'pending';

-- ---------------------------------------------------------------------------
-- Optional HNSW vector index template:
-- Once you pick a fixed embedding dimension (e.g. 768 for nomic-embed-text or
-- 1536 for text-embedding-3-small), alter the columns and create HNSW indexes:
--
--   ALTER TABLE facts    ALTER COLUMN embedding TYPE vector(1536);
--   ALTER TABLE entities ALTER COLUMN embedding TYPE vector(1536);
--   ALTER TABLE chunks   ALTER COLUMN embedding TYPE vector(1536);
--   ALTER TABLE episodes ALTER COLUMN embedding TYPE vector(1536);
--
--   CREATE INDEX idx_facts_hnsw    ON facts    USING hnsw (embedding vector_cosine_ops);
--   CREATE INDEX idx_entities_hnsw ON entities USING hnsw (embedding vector_cosine_ops);
--   CREATE INDEX idx_chunks_hnsw   ON chunks   USING hnsw (embedding vector_cosine_ops);
--   CREATE INDEX idx_episodes_hnsw ON episodes USING hnsw (embedding vector_cosine_ops);
-- ---------------------------------------------------------------------------
