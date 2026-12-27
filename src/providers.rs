use crate::error::{MemError, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Chat/extraction provider trait used by the background memory compiler.
/// Implement this for any local (Ollama, llama.cpp, vLLM) or cloud LLM.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn model_name(&self) -> &str;
    /// True if this provider executes locally (never sends data off-machine).
    fn is_local(&self) -> bool;
    /// Complete a system+user prompt and return raw text (expected JSON when `json_mode = true`).
    async fn complete(&self, system: &str, user: &str, json_mode: bool) -> Result<String>;
}

/// Embedding provider trait. Pin one model per deployment so vector dimensions stay aligned.
#[async_trait]
pub trait EmbedProvider: Send + Sync {
    fn model_name(&self) -> &str;
    fn is_local(&self) -> bool;
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

/// OpenAI-compatible HTTP client that works out-of-the-box with:
/// - Ollama (`http://localhost:11434/v1`)
/// - LM Studio (`http://localhost:1234/v1`)
/// - vLLM (`http://localhost:8000/v1`)
/// - OpenAI (`https://api.openai.com/v1`)
/// - Groq, Together, OpenRouter, Gemini OpenAI-compat endpoint, etc.
#[derive(Clone)]
pub struct OpenAiCompatClient {
    http: Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
    local: bool,
    temperature: f32,
}

impl OpenAiCompatClient {
    pub fn new(
        base_url: impl Into<String>,
        api_key: Option<String>,
        model: impl Into<String>,
        local: bool,
    ) -> Self {
        Self {
            http: Client::new(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key,
            model: model.into(),
            local,
            temperature: 0.0,
        }
    }

    /// Convenience constructor for local Ollama (`http://localhost:11434/v1`).
    pub fn ollama(model: impl Into<String>) -> Self {
        Self::new("http://localhost:11434/v1", None, model, true)
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    fn auth_header(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(key) = &self.api_key {
            req.bearer_auth(key)
        } else {
            req
        }
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessageResp,
}

#[derive(Debug, Deserialize)]
struct ChatMessageResp {
    content: Option<String>,
}

#[derive(Debug, Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Debug, Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedDatum>,
}

#[derive(Debug, Deserialize)]
struct EmbedDatum {
    index: usize,
    embedding: Vec<f32>,
}

#[async_trait]
impl LlmProvider for OpenAiCompatClient {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn is_local(&self) -> bool {
        self.local
    }

    async fn complete(&self, system: &str, user: &str, json_mode: bool) -> Result<String> {
        let mut body = json!({
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ]
        });
        if json_mode {
            body["response_format"] = json!({ "type": "json_object" });
        }

        let url = format!("{}/chat/completions", self.base_url);
        let resp = self
            .auth_header(self.http.post(&url).json(&body))
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(MemError::Provider(format!(
                "chat completion failed ({status}): {text}"
            )));
        }

        let parsed: ChatCompletionResponse = resp.json().await?;
        parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .ok_or_else(|| MemError::Provider("empty completion response".to_string()))
    }
}

#[async_trait]
impl EmbedProvider for OpenAiCompatClient {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn is_local(&self) -> bool {
        self.local
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let url = format!("{}/embeddings", self.base_url);
        let req_body = EmbedRequest {
            model: &self.model,
            input: texts,
        };
        let resp = self
            .auth_header(self.http.post(&url).json(&req_body))
            .send()
            .await?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(MemError::Provider(format!(
                "embeddings failed ({status}): {text}"
            )));
        }

        let mut parsed: EmbedResponse = resp.json().await?;
        parsed.data.sort_by_key(|d| d.index);
        Ok(parsed.data.into_iter().map(|d| d.embedding).collect())
    }
}

/// Extracts JSON payload from responses that might wrap JSON in markdown code fences
/// (common with smaller local models).
pub fn extract_json_object(raw: &str) -> Result<Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Ok(v);
    }

    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|s| s.strip_suffix("```"))
        .map(str::trim)
        .unwrap_or(trimmed);

    if let Ok(v) = serde_json::from_str::<Value>(stripped) {
        return Ok(v);
    }

    if let (Some(start), Some(end)) = (stripped.find('{'), stripped.rfind('}')) {
        if start < end {
            return Ok(serde_json::from_str::<Value>(&stripped[start..=end])?);
        }
    }

    Err(MemError::Provider(format!(
        "could not parse JSON from model output: {trimmed}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_fenced_and_noisy_json() {
        let fenced = "```json\n{\"facts\": []}\n```";
        assert_eq!(extract_json_object(fenced).unwrap(), json!({"facts": []}));

        let noisy = "Sure! Here is the JSON:\n{\"ok\": true}\nHope that helps.";
        assert_eq!(extract_json_object(noisy).unwrap(), json!({"ok": true}));
    }
}
