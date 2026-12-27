use crate::config::EngineConfig;
use crate::error::Result;
use crate::privacy::detect_sensitivity;
use crate::providers::{extract_json_object, EmbedProvider, LlmProvider};
use crate::store::MemoryStore;
use crate::types::{CompileJob, CompileReport, Fact, MemoryScope};
use chrono::Utc;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tracing::{error, info, warn};
use uuid::Uuid;

const EXTRACT_SYSTEM_PROMPT: &str = r#"You extract structured long-term memory from chat messages.
Return strictly valid JSON with this schema:
{
  "entities": [{"name": "string", "type": "person|project|org|tech|file|concept", "summary": "optional short string"}],
  "facts": [{"source": "entity name", "relation": "snake_case_verb", "target": "entity name", "fact_text": "standalone atomic sentence", "confidence": 0.85}],
  "profile_updates": [{"label": "user_profile|preferences|active_projects", "value": "short concise summary"}]
}
Rules:
- Keep facts atomic and self-contained (resolve pronouns like 'it'/'he' to real entity names).
- Always represent the user as entity name "User" with type "person".
- Skip greetings, filler, or temporary chatter with no lasting value.
- If nothing lasting was said, return empty arrays."#;

const RESOLVE_SYSTEM_PROMPT: &str = r#"You compare a NEW fact against EXISTING active facts for the same entity.
Decide whether the new fact adds new knowledge, confirms an existing fact, or supersedes/invalidates old facts.
Return strictly valid JSON:
{
  "action": "ADD|CONFIRM|INVALIDATE",
  "target_fact_ids": ["uuid of existing fact(s) confirmed or invalidated"]
}
Rules:
- Use "CONFIRM" if the new fact states the same truth as an existing fact.
- Use "INVALIDATE" if the new fact contradicts or replaces an existing fact (e.g. switched databases, moved cities, changed preference).
- Use "ADD" if it is compatible new information."#;

#[derive(Debug, Default, Deserialize)]
struct ExtractionOutput {
    #[serde(default)]
    entities: Vec<ExtractedEntity>,
    #[serde(default)]
    facts: Vec<ExtractedFact>,
    #[serde(default)]
    profile_updates: Vec<ExtractedProfileUpdate>,
}

#[derive(Debug, Deserialize)]
struct ExtractedEntity {
    name: String,
    #[serde(rename = "type", default = "default_entity_type")]
    entity_type: String,
    summary: Option<String>,
}

fn default_entity_type() -> String {
    "concept".to_string()
}

#[derive(Debug, Deserialize)]
struct ExtractedFact {
    source: String,
    relation: String,
    target: String,
    fact_text: String,
    #[serde(default = "default_confidence")]
    confidence: f32,
}

fn default_confidence() -> f32 {
    0.8
}

#[derive(Debug, Deserialize)]
struct ExtractedProfileUpdate {
    label: String,
    value: String,
}

#[derive(Debug, Deserialize)]
struct ResolutionOutput {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default)]
    target_fact_ids: Vec<String>,
}

fn default_action() -> String {
    "ADD".to_string()
}

pub struct MemoryCompiler {
    store: Arc<dyn MemoryStore>,
    cfg: EngineConfig,
    /// Optional local LLM strictly used for `local_only` jobs (and fallback).
    local_llm: Option<Arc<dyn LlmProvider>>,
    /// Primary LLM used for normal (non-local-only) jobs.
    primary_llm: Arc<dyn LlmProvider>,
    embedder: Option<Arc<dyn EmbedProvider>>,
}

impl MemoryCompiler {
    pub fn new(
        store: Arc<dyn MemoryStore>,
        cfg: EngineConfig,
        primary_llm: Arc<dyn LlmProvider>,
        local_llm: Option<Arc<dyn LlmProvider>>,
        embedder: Option<Arc<dyn EmbedProvider>>,
    ) -> Self {
        Self {
            store,
            cfg,
            local_llm,
            primary_llm,
            embedder,
        }
    }

    /// Processes a single claimed `CompileJob`.
    pub async fn process_job(&self, job: &CompileJob) -> Result<CompileReport> {
        let scope = MemoryScope::new(&job.tenant_id, &job.user_id);
        let episodes = self.store.get_episodes_by_ids(&scope, &job.episode_ids).await?;
        if episodes.is_empty() {
            return Ok(CompileReport {
                job_id: job.id,
                entities_upserted: 0,
                facts_added: 0,
                facts_confirmed: 0,
                facts_invalidated: 0,
                blocks_updated: 0,
            });
        }

        let job_is_local = job.local_only || episodes.iter().any(|e| e.local_only);
        let llm = self.select_llm(job_is_local)?;

        let transcript = episodes
            .iter()
            .map(|e| format!("{}: {}", e.role.to_uppercase(), e.content))
            .collect::<Vec<_>>()
            .join("\n\n");

        // Step 1: Extract structured entities, facts, and profile deltas.
        let raw_extract = llm
            .complete(
                EXTRACT_SYSTEM_PROMPT,
                &format!("Conversation turns:\n{transcript}"),
                true,
            )
            .await?;
        let parsed_val = extract_json_object(&raw_extract)?;
        let extracted: ExtractionOutput = serde_json::from_value(parsed_val)?;

        let mut report = CompileReport {
            job_id: job.id,
            entities_upserted: 0,
            facts_added: 0,
            facts_confirmed: 0,
            facts_invalidated: 0,
            blocks_updated: 0,
        };

        // Pre-embed entities if embedder is available and privacy permits
        let embedder = self.select_embedder(job_is_local);
        let embed_model = embedder.map(|e| e.model_name());

        // Step 2: Resolve & upsert entities
        let mut entity_map: HashMap<String, Uuid> = HashMap::new();
        for ent in &extracted.entities {
            if ent.name.trim().is_empty() {
                continue;
            }
            let ent_vec = match embedder {
                Some(emb) => emb
                    .embed(&[ent.name.clone()])
                    .await
                    .ok()
                    .and_then(|mut v| v.pop()),
                None => None,
            };

            let resolved = self
                .store
                .find_similar_entity(
                    &scope,
                    &ent.name,
                    ent_vec.as_deref(),
                    embed_model,
                    self.cfg.entity_trgm_threshold,
                    self.cfg.entity_vec_threshold,
                )
                .await?;

            let entity_id = if let Some(existing) = resolved {
                existing.id
            } else {
                let upserted = self
                    .store
                    .upsert_entity(
                        &scope,
                        &ent.name,
                        &ent.entity_type,
                        ent.summary.as_deref(),
                        job_is_local,
                        ent_vec.as_deref(),
                        embed_model,
                    )
                    .await?;
                report.entities_upserted += 1;
                upserted.id
            };

            entity_map.insert(ent.name.trim().to_lowercase(), entity_id);
        }

        // Step 3: Conflict-resolve and insert/confirm/invalidate bi-temporal facts
        for fact in &extracted.facts {
            if fact.fact_text.trim().is_empty() {
                continue;
            }
            let source_id = self
                .ensure_entity(&scope, &mut entity_map, &fact.source, job_is_local)
                .await?;
            let target_id = self
                .ensure_entity(&scope, &mut entity_map, &fact.target, job_is_local)
                .await?;

            let existing = self
                .store
                .active_facts_for_source(&scope, source_id, None, 10)
                .await?;

            let decision = if existing.is_empty() {
                ("ADD".to_string(), Vec::new())
            } else {
                self.resolve_conflict(llm, &fact.fact_text, &existing).await?
            };

            match decision.0.as_str() {
                "CONFIRM" => {
                    for fid in decision.1 {
                        self.store.confirm_fact(&scope, fid, &job.episode_ids).await?;
                        report.facts_confirmed += 1;
                    }
                }
                "INVALIDATE" => {
                    for fid in decision.1 {
                        if self.store.invalidate_fact(&scope, fid, Some(Utc::now())).await? {
                            report.facts_invalidated += 1;
                        }
                    }
                    let f_vec = match embedder {
                        Some(emb) => emb
                            .embed(&[fact.fact_text.clone()])
                            .await
                            .ok()
                            .and_then(|mut v| v.pop()),
                        None => None,
                    };
                    let labels = if self.cfg.auto_tag_sensitivity {
                        detect_sensitivity(&fact.fact_text)
                    } else {
                        Vec::new()
                    };
                    self.store
                        .insert_fact(
                            &scope,
                            source_id,
                            target_id,
                            &fact.relation,
                            &fact.fact_text,
                            fact.confidence,
                            0.85,
                            job_is_local,
                            &labels,
                            &job.episode_ids,
                            Some(Utc::now()),
                            f_vec.as_deref(),
                            embed_model,
                        )
                        .await?;
                    report.facts_added += 1;
                }
                _ => {
                    let f_vec = match embedder {
                        Some(emb) => emb
                            .embed(&[fact.fact_text.clone()])
                            .await
                            .ok()
                            .and_then(|mut v| v.pop()),
                        None => None,
                    };
                    let labels = if self.cfg.auto_tag_sensitivity {
                        detect_sensitivity(&fact.fact_text)
                    } else {
                        Vec::new()
                    };
                    self.store
                        .insert_fact(
                            &scope,
                            source_id,
                            target_id,
                            &fact.relation,
                            &fact.fact_text,
                            fact.confidence,
                            0.85,
                            job_is_local,
                            &labels,
                            &job.episode_ids,
                            Some(Utc::now()),
                            f_vec.as_deref(),
                            embed_model,
                        )
                        .await?;
                    report.facts_added += 1;
                }
            }
        }

        // Step 4: Apply optional profile block updates
        for upd in &extracted.profile_updates {
            if !upd.label.trim().is_empty() && !upd.value.trim().is_empty() {
                self.store
                    .upsert_memory_block(&scope, upd.label.trim(), upd.value.trim(), 2000, job_is_local)
                    .await?;
                report.blocks_updated += 1;
            }
        }

        Ok(report)
    }

    async fn ensure_entity(
        &self,
        scope: &MemoryScope,
        cache: &mut HashMap<String, Uuid>,
        name: &str,
        local_only: bool,
    ) -> Result<Uuid> {
        let key = name.trim().to_lowercase();
        if let Some(id) = cache.get(&key) {
            return Ok(*id);
        }
        let ent = match self
            .store
            .find_similar_entity(
                scope,
                name,
                None,
                None,
                self.cfg.entity_trgm_threshold,
                self.cfg.entity_vec_threshold,
            )
            .await?
        {
            Some(existing) => existing,
            None => {
                self.store
                    .upsert_entity(scope, name, "concept", None, local_only, None, None)
                    .await?
            }
        };
        cache.insert(key, ent.id);
        Ok(ent.id)
    }

    async fn resolve_conflict(
        &self,
        llm: &dyn LlmProvider,
        new_fact: &str,
        existing: &[Fact],
    ) -> Result<(String, Vec<Uuid>)> {
        let existing_lines = existing
            .iter()
            .map(|f| format!("- id={} | {}", f.id, f.fact_text))
            .collect::<Vec<_>>()
            .join("\n");

        let prompt = format!("NEW FACT:\n{new_fact}\n\nEXISTING ACTIVE FACTS:\n{existing_lines}");
        let raw = llm.complete(RESOLVE_SYSTEM_PROMPT, &prompt, true).await?;
        let val = extract_json_object(&raw)?;
        let out: ResolutionOutput = serde_json::from_value(val)?;

        let ids: Vec<Uuid> = out
            .target_fact_ids
            .iter()
            .filter_map(|s| Uuid::parse_str(s).ok())
            .collect();

        Ok((out.action.trim().to_uppercase(), ids))
    }

    fn select_llm(&self, job_is_local: bool) -> Result<&dyn LlmProvider> {
        if !job_is_local {
            return Ok(self.primary_llm.as_ref());
        }
        if self.primary_llm.is_local() {
            return Ok(self.primary_llm.as_ref());
        }
        if let Some(local) = &self.local_llm {
            return Ok(local.as_ref());
        }
        Err(crate::error::MemError::Policy(
            "job is local_only but no local LLM provider is configured".to_string(),
        ))
    }

    fn select_embedder(&self, job_is_local: bool) -> Option<&dyn EmbedProvider> {
        let emb = self.embedder.as_deref()?;
        if job_is_local && !emb.is_local() {
            return None;
        }
        Some(emb)
    }

    /// Runs a polling background worker loop inside your Rust chatbot process.
    pub fn spawn_worker(self: Arc<Self>, poll_interval: Duration) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            loop {
                match self.store.claim_next_compile_job().await {
                    Ok(Some(job)) => match self.process_job(&job).await {
                        Ok(report) => {
                            info!(
                                job_id = %report.job_id,
                                entities = report.entities_upserted,
                                added = report.facts_added,
                                confirmed = report.facts_confirmed,
                                invalidated = report.facts_invalidated,
                                "memory compile job finished"
                            );
                            if let Err(e) = self.store.mark_compile_job_done(job.id).await {
                                error!(error = %e, "failed to mark compile job done");
                            }
                        }
                        Err(e) => {
                            let retry = job.attempts < self.cfg.max_compile_attempts;
                            warn!(job_id = %job.id, retry, error = %e, "compile job failed");
                            let _ = self
                                .store
                                .mark_compile_job_failed(job.id, &e.to_string(), retry)
                                .await;
                        }
                    },
                    Ok(None) => tokio::time::sleep(poll_interval).await,
                    Err(e) => {
                        error!(error = %e, "failed polling compile_jobs");
                        tokio::time::sleep(poll_interval).await;
                    }
                }
            }
        })
    }
}
