use async_trait::async_trait;
use recalldb::{
    ContextRequest, EmbedProvider, EngineConfig, LlmProvider, MemoryCompiler, MemoryEngine,
    MemoryScope, NewEpisode, Result,
};
use serde_json::json;
use std::sync::Arc;

struct MockLlm;

#[async_trait]
impl LlmProvider for MockLlm {
    fn model_name(&self) -> &str {
        "mock-local"
    }
    fn is_local(&self) -> bool {
        true
    }
    async fn complete(&self, system: &str, _user: &str, _json_mode: bool) -> Result<String> {
        if system.contains("You extract structured long-term memory") {
            Ok(json!({
                "entities": [
                    {"name": "Pulse", "type": "project"},
                    {"name": "SQLite", "type": "tech"}
                ],
                "facts": [
                    {
                        "source": "Pulse",
                        "relation": "uses",
                        "target": "SQLite",
                        "fact_text": "Pulse uses SQLite for local persistence.",
                        "confidence": 0.95
                    }
                ],
                "profile_updates": [
                    {"label": "active_projects", "value": "Building Pulse with Rust and SQLite."}
                ]
            })
            .to_string())
        } else {
            Ok(json!({
                "action": "ADD",
                "target_fact_ids": []
            })
            .to_string())
        }
    }
}

struct MockEmbedder;

#[async_trait]
impl EmbedProvider for MockEmbedder {
    fn model_name(&self) -> &str {
        "mock-embed-4d"
    }
    fn is_local(&self) -> bool {
        true
    }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let low = t.to_lowercase();
                vec![
                    if low.contains("pulse") { 1.0 } else { 0.1 },
                    if low.contains("sqlite") || low.contains("database") {
                        1.0
                    } else {
                        0.1
                    },
                    if low.contains("rust") { 1.0 } else { 0.1 },
                    0.2,
                ]
            })
            .collect())
    }
}

#[tokio::test]
async fn sqlite_end_to_end_cross_session_graph_and_privacy() {
    let embedder = Arc::new(MockEmbedder);
    let memory = MemoryEngine::open_in_memory(EngineConfig::default(), Some(embedder.clone()))
        .await
        .expect("open in-memory sqlite");

    let scope = MemoryScope::new("tenant_a", "alice");

    // 1. Profile block + Letta-style replace tool
    memory
        .upsert_profile(&scope, "preferences", "Uses Python and likes verbose answers.", 500, false)
        .await
        .unwrap();
    let res = memory
        .run_tool(
            &scope,
            false,
            false,
            "profile_update",
            json!({
                "label": "preferences",
                "old_text": "Python",
                "new_text": "Rust"
            }),
        )
        .await
        .unwrap();
    assert_eq!(res["version"], 2);

    // 2. Log episodes across session 1 (one local-only secret) + session 2
    let ep1 = memory
        .log_episode(NewEpisode::user(
            scope.clone(),
            "s1",
            "I decided Pulse will store data locally using SQLite.",
        ))
        .await
        .unwrap();
    memory
        .log_episode(
            NewEpisode::user(
                scope.clone(),
                "s1",
                "Private vault password note for local-only mode.",
            )
            .with_local_only(true),
        )
        .await
        .unwrap();

    // 3. Background compiler processes queued job (extracts entities + facts + profile update)
    let job_id = memory
        .enqueue_compile(&scope, "s1", &[ep1.id], false)
        .await
        .unwrap();
    let claimed = memory
        .store()
        .claim_next_compile_job()
        .await
        .unwrap()
        .expect("job claimed");
    assert_eq!(claimed.id, job_id);

    let compiler = MemoryCompiler::new(
        memory.store_arc(),
        memory.config().clone(),
        Arc::new(MockLlm),
        Some(Arc::new(MockLlm)),
        Some(embedder),
    );
    let report = compiler.process_job(&claimed).await.unwrap();
    memory.store().mark_compile_job_done(claimed.id).await.unwrap();
    assert_eq!(report.facts_added, 1);
    assert_eq!(report.entities_upserted, 2);
    assert_eq!(report.blocks_updated, 1);

    // 4. Add a 2nd-hop graph edge and a local-only fact
    let mongo_fact = memory
        .remember_fact(
            &scope,
            "SQLite",
            "replaced",
            "MongoDB",
            "SQLite replaced MongoDB for Pulse.",
            false,
        )
        .await
        .unwrap();
    memory
        .remember_fact(
            &scope,
            "Alice",
            "has_secret",
            "Vault",
            "Local only secret note about Pulse.",
            true,
        )
        .await
        .unwrap();

    // 5. Verify 2-hop graph traversal from Pulse reaches MongoDB
    let edges = memory
        .graph_for_entity(&scope, "Pulse", 2, false, false)
        .await
        .unwrap();
    assert!(edges.iter().any(|e| e.target_name == "SQLite" && e.depth == 1));
    assert!(edges.iter().any(|e| e.target_name == "MongoDB" && e.depth == 2));

    // 6. Cross-session cloud context bundle hides local-only facts/episodes
    let mut cloud_req = ContextRequest::new(scope.clone(), "What database does Pulse use?", 1200);
    cloud_req.session_id = Some("s2".into());
    cloud_req.target_is_cloud = true;
    let cloud_bundle = memory.build_context(cloud_req).await.unwrap();
    assert!(cloud_bundle.system_context.contains("Pulse uses SQLite"));
    assert!(cloud_bundle.system_context.contains("Uses Rust"));
    assert!(!cloud_bundle.system_context.contains("Local only secret note"));
    assert!(!cloud_bundle.system_context.contains("Private vault password"));
    assert!(cloud_bundle.snapshot_id.is_some());

    // 7. Bi-temporal soft invalidation hides old fact by default, keeps it when include_history=true
    assert!(memory.forget_fact(&scope, mongo_fact.id).await.unwrap());
    let active = memory
        .graph_for_entity(&scope, "SQLite", 1, false, false)
        .await
        .unwrap();
    assert!(!active.iter().any(|e| e.fact_id == mongo_fact.id));
    let with_hist = memory
        .graph_for_entity(&scope, "SQLite", 1, false, true)
        .await
        .unwrap();
    assert!(with_hist.iter().any(|e| e.fact_id == mongo_fact.id && e.expired_at.is_some()));

    // 8. GDPR erasure deletes everything for the user
    memory.delete_user_data(&scope).await.unwrap();
    let after_wipe = memory
        .store()
        .list_memory_blocks(&scope, false)
        .await
        .unwrap();
    assert!(after_wipe.is_empty());
}
