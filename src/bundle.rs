use crate::config::PrivacyPolicy;
use crate::privacy::redact_sensitive;
use crate::retriever::RetrievedItems;
use crate::types::{estimate_tokens, Citation, ContextBundle, Fact, MemoryBlock};
use sha2::{Digest, Sha256};

/// Builds a deterministic, policy-filtered, token-bounded ContextBundle.
/// Calling this with the same inputs produces identical `system_context` bytes and `bundle_hash`.
pub fn build_bundle(
    blocks: Vec<MemoryBlock>,
    retrieved: RetrievedItems,
    policy: &PrivacyPolicy,
    token_budget: usize,
) -> ContextBundle {
    let mut sections: Vec<String> = Vec::new();
    let mut citations: Vec<Citation> = Vec::new();
    let mut used_tokens = 0usize;

    let mut kept_blocks = Vec::new();
    let mut kept_facts = Vec::new();
    let mut kept_episodes = Vec::new();
    let mut kept_chunks = Vec::new();

    // 1. Core memory blocks (always highest priority)
    let mut block_lines = Vec::new();
    for mut b in blocks {
        if policy.allow_cloud && b.local_only {
            continue;
        }
        if policy.allow_cloud && !policy.deny_labels.is_empty() && policy.redact_instead_of_drop {
            b.value = redact_sensitive(&b.value);
        }
        let line = format!("- **{}**: {}", b.label, b.value.trim());
        let cost = estimate_tokens(&line) + 1;
        if used_tokens + cost <= token_budget {
            used_tokens += cost;
            citations.push(Citation {
                kind: "block".to_string(),
                id: b.id,
                label: b.label.clone(),
                session_id: None,
                source_uri: None,
                score: 1.0,
            });
            block_lines.push(line);
            kept_blocks.push(b);
        }
    }
    if !block_lines.is_empty() {
        sections.push(format!("## Core Memory Profile\n{}", block_lines.join("\n")));
    }

    // 2. Memory graph facts (cross-session, bi-temporal)
    let mut fact_lines = Vec::new();
    for (mut f, score) in retrieved.facts {
        if policy.allow_cloud && f.local_only {
            continue;
        }
        if let Some(filtered) = apply_label_policy(&f.fact_text, &f.sensitivity, policy) {
            f.fact_text = filtered;
        } else {
            continue;
        }

        let line = format_fact_line(&f);
        let cost = estimate_tokens(&line) + 1;
        if used_tokens + cost <= token_budget {
            used_tokens += cost;
            citations.push(Citation {
                kind: "fact".to_string(),
                id: f.id,
                label: truncate_label(&f.fact_text, 72),
                session_id: None,
                source_uri: None,
                score,
            });
            fact_lines.push(line);
            kept_facts.push(f);
        }
    }
    if !fact_lines.is_empty() {
        sections.push(format!("## Relevant Memory Graph\n{}", fact_lines.join("\n")));
    }

    // 3. Past cross-session excerpts
    let mut ep_lines = Vec::new();
    for (mut e, score) in retrieved.episodes {
        if policy.allow_cloud && e.local_only {
            continue;
        }
        if let Some(filtered) = apply_label_policy(&e.content, &e.sensitivity, policy) {
            e.content = filtered;
        } else {
            continue;
        }

        let snippet = truncate_label(&e.content.replace('\n', " "), 220);
        let line = format!(
            "- [{} | session {} | {}]: {}",
            e.created_at.format("%Y-%m-%d"),
            e.session_id,
            e.role,
            snippet
        );
        let cost = estimate_tokens(&line) + 1;
        if used_tokens + cost <= token_budget {
            used_tokens += cost;
            citations.push(Citation {
                kind: "episode".to_string(),
                id: e.id,
                label: format!("session {}", e.session_id),
                session_id: Some(e.session_id.clone()),
                source_uri: None,
                score,
            });
            ep_lines.push(line);
            kept_episodes.push(e);
        }
    }
    if !ep_lines.is_empty() {
        sections.push(format!(
            "## Related Past Session Context\n{}",
            ep_lines.join("\n")
        ));
    }

    // 4. Document / code chunks
    let mut chunk_lines = Vec::new();
    for (mut c, score) in retrieved.chunks {
        if policy.allow_cloud && c.local_only {
            continue;
        }
        if let Some(filtered) = apply_label_policy(&c.content, &c.sensitivity, policy) {
            c.content = filtered;
        } else {
            continue;
        }

        let snippet = truncate_label(&c.content.replace('\n', " "), 300);
        let line = format!("- [{} | {}]: {}", c.chunk_type, c.source_uri, snippet);
        let cost = estimate_tokens(&line) + 1;
        if used_tokens + cost <= token_budget {
            used_tokens += cost;
            citations.push(Citation {
                kind: "chunk".to_string(),
                id: c.id,
                label: c.source_uri.clone(),
                session_id: None,
                source_uri: Some(c.source_uri.clone()),
                score,
            });
            chunk_lines.push(line);
            kept_chunks.push(c);
        }
    }
    if !chunk_lines.is_empty() {
        sections.push(format!("## Relevant Documents & Code\n{}", chunk_lines.join("\n")));
    }

    let system_context = sections.join("\n\n");
    let token_count = estimate_tokens(&system_context);
    let bundle_hash = sha256_hex(&system_context);

    ContextBundle {
        snapshot_id: None,
        bundle_hash,
        token_count,
        system_context,
        citations,
        blocks: kept_blocks,
        facts: kept_facts,
        episodes: kept_episodes,
        chunks: kept_chunks,
    }
}

fn apply_label_policy(text: &str, labels: &[String], policy: &PrivacyPolicy) -> Option<String> {
    let blocked = labels.iter().any(|l| policy.deny_labels.contains(l));
    if !blocked {
        return Some(text.to_string());
    }
    if policy.redact_instead_of_drop {
        Some(redact_sensitive(text))
    } else {
        None
    }
}

fn format_fact_line(f: &Fact) -> String {
    let src = f.source_name.as_deref().unwrap_or("?");
    let tgt = f.target_name.as_deref().unwrap_or("?");
    let status = match (f.expired_at, f.invalid_at) {
        (Some(exp), _) => format!(" [superseded {}]", exp.format("%Y-%m-%d")),
        (None, Some(inv)) => format!(" [invalidated {}]", inv.format("%Y-%m-%d")),
        _ => String::new(),
    };
    format!(
        "- ({}) --[{}]--> ({}): {}{} [conf: {:.2}]",
        src, f.relation, tgt, f.fact_text, status, f.confidence
    )
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = chars.into_iter().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use std::collections::HashSet;
    use uuid::Uuid;

    #[test]
    fn bundle_enforces_local_only_and_is_deterministic() {
        let block_local = MemoryBlock {
            id: Uuid::new_v4(),
            tenant_id: "t1".into(),
            user_id: "u1".into(),
            label: "private_note".into(),
            value: "secret local project".into(),
            char_limit: 500,
            version: 1,
            local_only: true,
            updated_at: Utc::now(),
        };
        let block_public = MemoryBlock {
            id: Uuid::new_v4(),
            tenant_id: "t1".into(),
            user_id: "u1".into(),
            label: "preferences".into(),
            value: "concise Rust examples".into(),
            char_limit: 500,
            version: 1,
            local_only: false,
            updated_at: Utc::now(),
        };

        let mut blocked = HashSet::new();
        blocked.insert("secret".to_string());
        let policy = PrivacyPolicy::cloud_default(&blocked);

        let b1 = build_bundle(
            vec![block_local.clone(), block_public.clone()],
            RetrievedItems {
                facts: vec![],
                episodes: vec![],
                chunks: vec![],
            },
            &policy,
            400,
        );
        let b2 = build_bundle(
            vec![block_local, block_public],
            RetrievedItems {
                facts: vec![],
                episodes: vec![],
                chunks: vec![],
            },
            &policy,
            400,
        );

        assert!(!b1.system_context.contains("secret local project"));
        assert!(b1.system_context.contains("concise Rust examples"));
        assert_eq!(b1.bundle_hash, b2.bundle_hash);
    }
}
