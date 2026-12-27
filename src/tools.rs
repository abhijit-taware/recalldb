use crate::error::{MemError, Result};
use crate::MemoryEngine;
use crate::types::{ContextRequest, MemoryScope};
use serde_json::{json, Value};
use uuid::Uuid;

/// Returns OpenAI-compatible function/tool schemas for LLMs that support tool calling.
/// You can also expose these exact 5 tools directly from an MCP server.
pub fn tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "memory_search",
                "description": "Search cross-session memory graph, past conversations, and ingested documents/code.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "What to look up in memory." },
                        "include_history": { "type": "boolean", "description": "Include superseded/old facts.", "default": false },
                        "token_budget": { "type": "integer", "description": "Max tokens to return.", "default": 600 }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "graph_neighbors",
                "description": "Traverse the memory graph around an entity name (1-2 hops) to see connected facts and relationships.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "entity_name": { "type": "string" },
                        "depth": { "type": "integer", "minimum": 1, "maximum": 3, "default": 2 },
                        "include_history": { "type": "boolean", "default": false }
                    },
                    "required": ["entity_name"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "memory_remember",
                "description": "Explicitly store an important fact in the memory graph immediately.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source": { "type": "string", "description": "Subject entity, e.g. 'User' or 'Pulse'." },
                        "relation": { "type": "string", "description": "snake_case verb, e.g. 'prefers', 'uses'." },
                        "target": { "type": "string", "description": "Object entity, e.g. 'Rust' or 'SQLite'." },
                        "fact_text": { "type": "string", "description": "Standalone sentence describing the fact." }
                    },
                    "required": ["source", "relation", "target", "fact_text"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "memory_forget",
                "description": "Invalidate/expire a fact from active memory by its UUID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": { "type": "string", "description": "UUID of the fact to invalidate." }
                    },
                    "required": ["fact_id"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "profile_update",
                "description": "Update a pinned core memory block (Letta-style self-edit) by replacing text inside it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "label": { "type": "string", "description": "Block label, e.g. 'user_profile' or 'preferences'." },
                        "old_text": { "type": "string", "description": "Exact existing substring to replace (empty to create/overwrite)." },
                        "new_text": { "type": "string", "description": "Replacement text." }
                    },
                    "required": ["label", "new_text"]
                }
            }
        }),
    ]
}

/// Dispatches an LLM tool call against the `MemoryEngine`, scoped strictly to `(tenant_id, user_id)`.
pub async fn dispatch_tool(
    engine: &MemoryEngine,
    scope: &MemoryScope,
    target_is_cloud: bool,
    local_only_write: bool,
    tool_name: &str,
    args: Value,
) -> Result<Value> {
    match tool_name {
        "memory_search" => {
            let query = req_str(&args, "query")?;
            let include_history = args
                .get("include_history")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let token_budget = args
                .get("token_budget")
                .and_then(Value::as_u64)
                .unwrap_or(600) as usize;

            let mut req = ContextRequest::new(scope.clone(), query, token_budget);
            req.target_is_cloud = target_is_cloud;
            req.include_history = include_history;

            let bundle = engine.build_context(req).await?;
            Ok(json!({
                "context": bundle.system_context,
                "citations": bundle.citations,
                "token_count": bundle.token_count,
            }))
        }
        "graph_neighbors" => {
            let entity_name = req_str(&args, "entity_name")?;
            let depth = args.get("depth").and_then(Value::as_i64).unwrap_or(2) as i32;
            let include_history = args
                .get("include_history")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let edges = engine
                .graph_for_entity(scope, entity_name, depth, target_is_cloud, include_history)
                .await?;
            Ok(json!({ "edges": edges }))
        }
        "memory_remember" => {
            let source = req_str(&args, "source")?;
            let relation = req_str(&args, "relation")?;
            let target = req_str(&args, "target")?;
            let fact_text = req_str(&args, "fact_text")?;

            let fact = engine
                .remember_fact(scope, source, relation, target, fact_text, local_only_write)
                .await?;
            Ok(json!({ "stored": true, "fact_id": fact.id }))
        }
        "memory_forget" => {
            let fact_id_str = req_str(&args, "fact_id")?;
            let fact_id = Uuid::parse_str(fact_id_str)
                .map_err(|e| MemError::InvalidInput(format!("invalid fact_id UUID: {e}")))?;
            let invalidated = engine.forget_fact(scope, fact_id).await?;
            Ok(json!({ "invalidated": invalidated, "fact_id": fact_id }))
        }
        "profile_update" => {
            let label = req_str(&args, "label")?;
            let new_text = req_str(&args, "new_text")?;
            let old_text = args.get("old_text").and_then(Value::as_str).unwrap_or("");

            let block = if old_text.is_empty() {
                engine
                    .upsert_profile(scope, label, new_text, 2000, local_only_write)
                    .await?
            } else {
                engine
                    .store()
                    .replace_in_memory_block(scope, label, old_text, new_text)
                    .await?
            };
            Ok(json!({ "updated": true, "label": block.label, "version": block.version }))
        }
        other => Err(MemError::InvalidInput(format!("unknown memory tool: {other}"))),
    }
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| MemError::InvalidInput(format!("missing required string arg '{key}'")))
}
