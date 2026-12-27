use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    /// Reciprocal Rank Fusion constant (standard value is 60.0).
    pub rrf_k: f32,
    /// Candidate limit fetched from each individual retriever (vector, FTS).
    pub candidate_limit: i64,
    /// Default graph traversal depth for neighbor expansion.
    pub graph_depth: i32,
    /// Maximum facts returned in a single context bundle before token trimming.
    pub max_facts_in_bundle: usize,
    /// Maximum past episode excerpts included in a single context bundle.
    pub max_episodes_in_bundle: usize,
    /// Maximum document/code chunks included in a single context bundle.
    pub max_chunks_in_bundle: usize,
    /// Whether to persist deterministic context_snapshots for auditing.
    pub save_snapshots: bool,
    /// Sensitivity labels that should be denied or redacted by default for cloud LLMs.
    pub cloud_blocked_labels: HashSet<String>,
    /// Minimum trigram similarity for fuzzy entity matching during compilation.
    pub entity_trgm_threshold: f32,
    /// Minimum cosine similarity for semantic entity matching during compilation.
    pub entity_vec_threshold: f32,
    /// Maximum compile job retries before marking a job as failed.
    pub max_compile_attempts: i32,
    /// If true, run automatic regex PII/secret detection on episode ingestion.
    pub auto_tag_sensitivity: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let mut cloud_blocked_labels = HashSet::new();
        cloud_blocked_labels.insert("secret".to_string());
        cloud_blocked_labels.insert("financial".to_string());

        Self {
            rrf_k: 60.0,
            candidate_limit: 20,
            graph_depth: 2,
            max_facts_in_bundle: 20,
            max_episodes_in_bundle: 6,
            max_chunks_in_bundle: 6,
            save_snapshots: true,
            cloud_blocked_labels,
            entity_trgm_threshold: 0.72,
            entity_vec_threshold: 0.88,
            max_compile_attempts: 3,
            auto_tag_sensitivity: true,
        }
    }
}

/// Controls how sensitive or local-only memories are handled when building context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrivacyPolicy {
    /// If false (e.g. target LLM is a cloud provider), `local_only` records are excluded
    /// and blocked sensitivity labels are stripped/redacted.
    pub allow_cloud: bool,
    /// Optional explicit deny list of sensitivity labels (e.g. `["pii", "secret"]`).
    pub deny_labels: HashSet<String>,
    /// If true, matching denied labels are redacted inline instead of dropping the whole record.
    pub redact_instead_of_drop: bool,
}

impl PrivacyPolicy {
    pub fn local() -> Self {
        Self {
            allow_cloud: false,
            deny_labels: HashSet::new(),
            redact_instead_of_drop: false,
        }
    }

    pub fn cloud_default(blocked: &HashSet<String>) -> Self {
        Self {
            allow_cloud: true,
            deny_labels: blocked.clone(),
            redact_instead_of_drop: true,
        }
    }
}
