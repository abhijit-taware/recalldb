use crate::config::EngineConfig;
use crate::error::Result;
use crate::providers::EmbedProvider;
use crate::store::MemoryStore;
use crate::types::{Chunk, ContextRequest, Episode, Fact};
use chrono::{DateTime, Utc};
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct RetrievedItems {
    pub facts: Vec<(Fact, f32)>,
    pub episodes: Vec<(Episode, f32)>,
    pub chunks: Vec<(Chunk, f32)>,
}

/// Deterministic Reciprocal Rank Fusion (RRF) across multiple ranked lists.
pub fn rrf_fuse<T, K, F>(
    lists: Vec<Vec<T>>,
    k: f32,
    key_fn: F,
) -> Vec<(T, f32)>
where
    K: Eq + Ord + std::hash::Hash + Copy,
    F: Fn(&T) -> (K, DateTime<Utc>),
{
    let mut scores: HashMap<K, (f32, DateTime<Utc>, T)> = HashMap::new();

    for list in lists {
        for (rank, item) in list.into_iter().enumerate() {
            let (id, ts) = key_fn(&item);
            let contrib = 1.0 / (k + (rank as f32) + 1.0);
            scores
                .entry(id)
                .and_modify(|entry| entry.0 += contrib)
                .or_insert((contrib, ts, item));
        }
    }

    let mut ranked: Vec<(K, f32, DateTime<Utc>, T)> = scores
        .into_iter()
        .map(|(id, (score, ts, item))| (id, score, ts, item))
        .collect();

    // Deterministic tie-breaking: higher score -> newer timestamp -> ascending key.
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    ranked.into_iter().map(|(_, s, _, item)| (item, s)).collect()
}

pub async fn hybrid_retrieve(
    store: &dyn MemoryStore,
    embedder: Option<&dyn EmbedProvider>,
    cfg: &EngineConfig,
    req: &ContextRequest,
) -> Result<RetrievedItems> {
    let query_vec = if let Some(emb) = embedder {
        // Local embedders are always safe; cloud embedders are only called when cloud is allowed.
        let can_use_embedder = emb.is_local() || req.target_is_cloud;
        if can_use_embedder {
            emb.embed(&[req.query.clone()])
                .await
                .ok()
                .and_then(|mut v| v.pop())
        } else {
            None
        }
    } else {
        None
    };

    let embed_model = embedder.map(|e| e.model_name());
    let allow_cloud = req.target_is_cloud;
    let exclude_session = req.session_id.as_deref();
    let limit = cfg.candidate_limit;

    // 1. Facts: FTS + vector
    let facts_fts: Vec<Fact> = store
        .search_facts_fts(
            &req.scope,
            &req.query,
            allow_cloud,
            req.include_history,
            req.as_of,
            limit,
        )
        .await?
        .into_iter()
        .map(|(f, _)| f)
        .collect();

    let facts_vec: Vec<Fact> = match (&query_vec, embed_model) {
        (Some(vec), Some(model)) => store
            .search_facts_vec(
                &req.scope,
                vec,
                model,
                allow_cloud,
                req.include_history,
                req.as_of,
                limit,
            )
            .await?
            .into_iter()
            .map(|(f, _)| f)
            .collect(),
        _ => Vec::new(),
    };

    // 2. Graph expansion: collect seed entities from top matched facts + direct name matches
    let mut seed_ids: HashSet<Uuid> = HashSet::new();
    for f in facts_fts.iter().chain(facts_vec.iter()).take(8) {
        seed_ids.insert(f.source_id);
        seed_ids.insert(f.target_id);
    }
    let direct_entities = store
        .search_entities_by_name(&req.scope, &req.query, allow_cloud, 5)
        .await?;
    for e in direct_entities {
        seed_ids.insert(e.id);
    }

    let seed_vec: Vec<Uuid> = seed_ids.into_iter().collect();
    let graph_edges = store
        .graph_neighbors(
            &req.scope,
            &seed_vec,
            cfg.graph_depth,
            allow_cloud,
            req.include_history,
            req.as_of,
            limit,
        )
        .await?;

    let facts_graph: Vec<Fact> = graph_edges
        .into_iter()
        .map(|e| Fact {
            id: e.fact_id,
            tenant_id: req.scope.tenant_id.clone(),
            user_id: req.scope.user_id.clone(),
            source_id: e.source_id,
            target_id: e.target_id,
            source_name: Some(e.source_name),
            target_name: Some(e.target_name),
            relation: e.relation,
            fact_text: e.fact_text,
            confidence: e.confidence,
            source_trust: 1.0,
            local_only: false,
            sensitivity: Vec::new(),
            source_episodes: Vec::new(),
            valid_at: e.valid_at,
            invalid_at: e.invalid_at,
            created_at: e.valid_at.unwrap_or_else(Utc::now),
            expired_at: e.expired_at,
        })
        .collect();

    let mut fused_facts = rrf_fuse(
        vec![facts_fts, facts_vec, facts_graph],
        cfg.rrf_k,
        |f| (f.id, f.created_at),
    );
    // Lightly boost by confidence & source_trust so high-confidence verified facts float up
    for (fact, score) in &mut fused_facts {
        let trust_boost = 0.8 + 0.2 * (fact.confidence * fact.source_trust).clamp(0.0, 1.0);
        *score *= trust_boost;
    }
    fused_facts.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.0.created_at.cmp(&a.0.created_at))
            .then_with(|| a.0.id.cmp(&b.0.id))
    });
    fused_facts.truncate(cfg.max_facts_in_bundle);

    // 3. Past cross-session episodes: FTS + vector
    let ep_fts: Vec<Episode> = store
        .search_episodes_fts(&req.scope, &req.query, exclude_session, allow_cloud, limit)
        .await?
        .into_iter()
        .map(|(e, _)| e)
        .collect();

    let ep_vec: Vec<Episode> = match (&query_vec, embed_model) {
        (Some(vec), Some(model)) => store
            .search_episodes_vec(&req.scope, vec, model, exclude_session, allow_cloud, limit)
            .await?
            .into_iter()
            .map(|(e, _)| e)
            .collect(),
        _ => Vec::new(),
    };

    let mut fused_episodes = rrf_fuse(vec![ep_fts, ep_vec], cfg.rrf_k, |e| (e.id, e.created_at));
    fused_episodes.truncate(cfg.max_episodes_in_bundle);

    // 4. Document/code chunks: FTS + vector
    let ch_fts: Vec<Chunk> = store
        .search_chunks_fts(&req.scope, &req.query, allow_cloud, limit)
        .await?
        .into_iter()
        .map(|(c, _)| c)
        .collect();

    let ch_vec: Vec<Chunk> = match (&query_vec, embed_model) {
        (Some(vec), Some(model)) => store
            .search_chunks_vec(&req.scope, vec, model, allow_cloud, limit)
            .await?
            .into_iter()
            .map(|(c, _)| c)
            .collect(),
        _ => Vec::new(),
    };

    let mut fused_chunks = rrf_fuse(vec![ch_fts, ch_vec], cfg.rrf_k, |c| (c.id, c.created_at));
    fused_chunks.truncate(cfg.max_chunks_in_bundle);

    Ok(RetrievedItems {
        facts: fused_facts,
        episodes: fused_episodes,
        chunks: fused_chunks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_prefers_items_present_in_multiple_lists() {
        let now = Utc::now();
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        let c = Uuid::new_v4();

        let l1 = vec![(a, now), (b, now)];
        let l2 = vec![(b, now), (c, now)];

        let fused = rrf_fuse(vec![l1, l2], 60.0, |x| *x);
        assert_eq!(fused[0].0 .0, b);
    }
}
