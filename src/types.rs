use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

/// Multi-tenant + user isolation scope passed on every memory call.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MemoryScope {
    pub tenant_id: String,
    pub user_id: String,
}

impl MemoryScope {
    pub fn new(tenant_id: impl Into<String>, user_id: impl Into<String>) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            user_id: user_id.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewEpisode {
    pub scope: MemoryScope,
    pub session_id: String,
    pub agent_id: Option<String>,
    pub role: String,
    pub content: String,
    pub local_only: bool,
    pub sensitivity: Vec<String>,
    pub metadata: Value,
}

impl NewEpisode {
    pub fn user(scope: MemoryScope, session_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            scope,
            session_id: session_id.into(),
            agent_id: None,
            role: "user".to_string(),
            content: content.into(),
            local_only: false,
            sensitivity: Vec::new(),
            metadata: serde_json::json!({}),
        }
    }

    pub fn assistant(scope: MemoryScope, session_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            scope,
            session_id: session_id.into(),
            agent_id: None,
            role: "assistant".to_string(),
            content: content.into(),
            local_only: false,
            sensitivity: Vec::new(),
            metadata: serde_json::json!({}),
        }
    }

    pub fn with_local_only(mut self, local_only: bool) -> Self {
        self.local_only = local_only;
        self
    }

    pub fn with_agent(mut self, agent_id: impl Into<String>) -> Self {
        self.agent_id = Some(agent_id.into());
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    pub id: Uuid,
    pub tenant_id: String,
    pub user_id: String,
    pub session_id: String,
    pub agent_id: Option<String>,
    pub role: String,
    pub content: String,
    pub local_only: bool,
    pub sensitivity: Vec<String>,
    pub metadata: Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryBlock {
    pub id: Uuid,
    pub tenant_id: String,
    pub user_id: String,
    pub label: String,
    pub value: String,
    pub char_limit: i32,
    pub version: i32,
    pub local_only: bool,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    pub id: Uuid,
    pub tenant_id: String,
    pub user_id: String,
    pub name: String,
    pub normalized_name: String,
    pub entity_type: String,
    pub summary: Option<String>,
    pub local_only: bool,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fact {
    pub id: Uuid,
    pub tenant_id: String,
    pub user_id: String,
    pub source_id: Uuid,
    pub target_id: Uuid,
    pub source_name: Option<String>,
    pub target_name: Option<String>,
    pub relation: String,
    pub fact_text: String,
    pub confidence: f32,
    pub source_trust: f32,
    pub local_only: bool,
    pub sensitivity: Vec<String>,
    pub source_episodes: Vec<Uuid>,
    pub valid_at: Option<DateTime<Utc>>,
    pub invalid_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub expired_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdge {
    pub fact_id: Uuid,
    pub source_id: Uuid,
    pub source_name: String,
    pub relation: String,
    pub target_id: Uuid,
    pub target_name: String,
    pub fact_text: String,
    pub confidence: f32,
    pub valid_at: Option<DateTime<Utc>>,
    pub invalid_at: Option<DateTime<Utc>>,
    pub expired_at: Option<DateTime<Utc>>,
    pub depth: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub id: Uuid,
    pub tenant_id: String,
    pub user_id: String,
    pub source_uri: String,
    pub chunk_type: String,
    pub content: String,
    pub local_only: bool,
    pub sensitivity: Vec<String>,
    pub metadata: Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    pub kind: String, // "fact" | "episode" | "chunk" | "block"
    pub id: Uuid,
    pub label: String,
    pub session_id: Option<String>,
    pub source_uri: Option<String>,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextRequest {
    pub scope: MemoryScope,
    pub query: String,
    pub session_id: Option<String>,
    pub model_name: Option<String>,
    pub token_budget: usize,
    /// True when the target LLM is a cloud provider (triggers local_only exclusion & redaction).
    pub target_is_cloud: bool,
    /// Include superseded/invalidated facts for historical reasoning.
    pub include_history: bool,
    /// Optional point-in-time query: view memories as the system believed them at `as_of`.
    pub as_of: Option<DateTime<Utc>>,
}

impl ContextRequest {
    pub fn new(scope: MemoryScope, query: impl Into<String>, token_budget: usize) -> Self {
        Self {
            scope,
            query: query.into(),
            session_id: None,
            model_name: None,
            token_budget,
            target_is_cloud: false,
            include_history: false,
            as_of: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextBundle {
    pub snapshot_id: Option<Uuid>,
    pub bundle_hash: String,
    pub token_count: usize,
    pub system_context: String,
    pub citations: Vec<Citation>,
    pub blocks: Vec<MemoryBlock>,
    pub facts: Vec<Fact>,
    pub episodes: Vec<Episode>,
    pub chunks: Vec<Chunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileJob {
    pub id: Uuid,
    pub tenant_id: String,
    pub user_id: String,
    pub session_id: String,
    pub episode_ids: Vec<Uuid>,
    pub local_only: bool,
    pub attempts: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryStats {
    pub episodes: i64,
    pub entities: i64,
    pub active_facts: i64,
    pub expired_facts: i64,
    pub memory_blocks: i64,
    pub chunks: i64,
    pub snapshots: i64,
    pub pending_jobs: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileReport {
    pub job_id: Uuid,
    pub entities_upserted: usize,
    pub facts_added: usize,
    pub facts_confirmed: usize,
    pub facts_invalidated: usize,
    pub blocks_updated: usize,
}

pub fn normalize_entity_name(name: &str) -> String {
    name.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Fast heuristic token count (~4 chars/token) used for deterministic token budgeting.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    (text.chars().count() + 3) / 4
}
