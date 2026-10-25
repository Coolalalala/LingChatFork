//! Ollama provider adapter.
//!
//! Ollama exposes an OpenAI-compatible `/api/chat` endpoint plus a native
//! `/api/tags` endpoint for model discovery. This module implements a
//! self-contained provider that:
//!
//! - Lists local models via `GET /api/tags`
//! - Issues chat completions at `POST /api/chat` (OpenAI-compatible body)
//! - Parses the OpenAI-compatible SSE stream
//! - Passes through `thinking` / `reasoning_effort` tags for compatible models
//!
//! Usage:
//!
//! ```text
//! provider   = ollama
//! model      = llama3:latest   (or any tag published by the Ollama server)
//! base_url   = http://localhost:11434   (optional, defaults to this)
//! api_key    = <unused>                  (local server, no auth)
//! ```

use std::collections::BTreeMap;

use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use axum::http;
use futures_util::StreamExt;
use reqwest::Client;
use reqwest::header::{ACCEPT, CONTENT_TYPE, USER_AGENT};
use serde_json::{Value, json};

use crate::ai_service::llm::provider::{LlmModelInfo, LlmProvider, LlmResponseWithTools};
use crate::ai_service::llm::{ChunkStream, LlmChunk, LlmConfig, LlmUsage};
use crate::ai_service::types::{LlmMessage, ToolCall, ToolDefinition};

/// Ollama provider adapter.
///
/// Ollama's API is OpenAI-compatible at `/api/chat`, but with a native
/// `/api/tags` endpoint for listing models. This provider implements a
/// dedicated adapter rather than reusing `GenaiProvider` to:
/// - query `/api/tags` for model discovery,
/// - handle Ollama's SSE format correctly,
/// - keep the provider self-contained (like `KimiCodeProvider` / `CodexProvider`).
pub struct OllamaProvider {
    model: String,
    base_url: String,
    temperature: Option<f64>,
    top_p: Option<f64>,
    thinking_state: Option<String>,
    enable_thinking: bool,
    reasoning_effort: Option<String>,
}

impl OllamaProvider {
    /// Construct from `LlmConfig`.
    pub fn from_config(cfg: &LlmConfig) -> Result<Self> {
        let model = if cfg.model.trim().is_empty() {
            String::new()
        } else {
            cfg.model.trim().to_string()
        };

        let base_url = if cfg.base_url.trim().is_empty() {
            "http://localhost:11434".to_string()
        } else {
            cfg.base_url.trim().to_string()
        };

        Ok(Self {
            model,
            base_url,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
            thinking_state: cfg.thinking_state.clone(),
            enable_thinking: cfg.enable_thinking,
            reasoning_effort: cfg.reasoning_effort.clone(),
        })
    }

    fn endpoint(&self) -> String {
        format!("{}/api/chat", self.base_url.trim_end_matches('/'))
    }

    fn tags_endpoint(&self) -> String {
        format!("{}/api/tags", self.base_url.trim_end_matches('/'))
    }

    fn headers(&self) -> Result<http::HeaderMap> {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            USER_AGENT,
            http::HeaderValue::from_static("lingchat-ollama/0.5"),
        );
        headers.insert(
            CONTENT_TYPE,
            http::HeaderValue::from_static("application/json"),
        );
        headers.insert(ACCEPT, http::HeaderValue::from_static("text/event-stream"));
        Ok(headers)
    }

    /// Build an OpenAI-compatible `/api/chat` request body.
    fn build_request(
        &self,
        messages: &[LlmMessage],
        stream: bool,
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<&str>,
    ) -> Result<Value> {
        let mut conversation: Vec<Value> = Vec::new();

        for msg in messages {
            match msg.role.as_str() {
                "system" => {
                    conversation.push(json!({ "role": "system", "content": msg.content.clone()+&(self.thinking_state.clone().unwrap_or(String::new())) }));
                },
                "user" => {
                    conversation.push(json!({ "role": "user", "content": msg.content }));
                },
                "assistant" if msg.tool_calls.is_some() => {
                    let calls = msg.tool_calls.as_ref().expect("tool_calls 已通过条件判断");
                    let mut blocks = Vec::new();
                    if !msg.content.is_empty() {
                        blocks.push(json!({ "type": "text", "text": msg.content }));
                    }
                    for call in calls {
                        blocks.push(json!({
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments
                            }
                        }));
                    }
                    conversation.push(json!({ "role": "assistant", "content": blocks }));
                },
                "assistant" => {
                    conversation.push(json!({ "role": "assistant", "content": msg.content }));
                },
                "tool" => {
                    let call_id = msg
                        .tool_call_id
                        .as_deref()
                        .filter(|id| !id.trim().is_empty())
                        .ok_or_else(|| anyhow!("Ollama tool 消息缺少 tool_call_id"))?;
                    conversation.push(json!({
                        "role": "user",
                        "content": msg.content,
                        "tool_call_id": call_id,
                        "name": call_id
                    }));
                },
                _ => {
                    conversation.push(json!({ "role": "user", "content": msg.content }));
                },
            }
        }

        let mut body = json!({
            "model": self.model,
            "messages": conversation,
            "stream": stream,
        });
        if let Some(temp) = self.temperature {
            body["temperature"] = json!(temp);
        }
        if let Some(p) = self.top_p {
            body["top_p"] = json!(p);
        }

        if let Some(tools) = tools {
            body["tools"] = json!(tools);
            body["tool_choice"] = match tool_choice {
                Some("none") => json!("none"),
                Some("any") | Some("required") => json!("required"),
                Some(other) => {
                    // 支持显式指定函数名或 JSON 对象
                    serde_json::from_str(other).unwrap_or(json!("auto"))
                },
                None => json!("auto"),
            };
        }

        // Thinking / reasoning passthrough for compatible models.
        body["think"] = json!(self.enable_thinking);
        if let Some(effort) = &self.reasoning_effort {
            if !effort.is_empty() {
                body["reasoning_effort"] = json!(effort);
            }
        }

        // TODO: debug
        tracing::warn!("body: {}", body);
        Ok(body)
    }

    /// Normalize an Ollama model record into `LlmModelInfo`.
    fn normalize_model_record(record: &Value) -> LlmModelInfo {
        let name = record
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();

        // Model families known to support reasoning/thinking.
        let mut supports_reasoning = false;
        let name_lower = name.to_lowercase();
        if name_lower.contains("r1")
            || name_lower.contains("deepseek")
            || name_lower.contains("qwen3")
            || name_lower.contains("llama3.3")
        {
            supports_reasoning = true;
        }

        LlmModelInfo {
            id: name.clone(),
            display_name: Some(name),
            context_length: None,
            supports_reasoning,
            supports_thinking_type: None,
            think_efforts: None,
        }
    }

    /// Stream implementation: OpenAI-compatible SSE.
    async fn stream_impl(
        &self,
        http: &Client,
        messages: &[LlmMessage],
        tools: Option<&[ToolDefinition]>,
        tool_choice: Option<&str>,
    ) -> Result<ChunkStream> {
        // Build API package as a JSON
        let body = self.build_request(messages, true, tools, tool_choice)?;
        // Log the request as a file
        crate::utils::llm_request_logger::log_request_body(
            "ollama",
            &serde_json::to_value(&body).unwrap_or_default(),
        );

        let resp = http
            .post(self.endpoint())
            .headers(self.headers()?)
            .json(&body)
            .send()
            .await
            .context("Ollama 流式请求失败")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp
                .text()
                .await
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>();
            return Err(anyhow!("Ollama 流式调用失败 ({status}): {text}"));
        }

        let byte_stream = resp.bytes_stream();
        let stream = async_stream::try_stream! {
            let mut pending: Vec<u8> = Vec::new();
            let mut thinking_buffer = String::new();
            let mut bs = byte_stream;

            // Ollama streaming uses NDJSON (newline-delimited JSON),
            // NOT SSE format. Each line is a complete JSON object.
            while let Some(item) = bs.next().await {
                let chunk = item.map_err(|e| anyhow!("Ollama 流式读取失败: {e}"))?;
                pending.extend_from_slice(&chunk);

                // Split on newlines
                loop {
                    let pos = match find_subslice(&pending, b"\n") {
                        Some(p) => p,
                        None => break,
                    };
                    let line = String::from_utf8_lossy(&pending[..pos]).into_owned();
                    pending.drain(..pos + 1);

                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }

                    if let Ok(parsed) = serde_json::from_str::<Value>(line) {
                        // Extract message content (partial text)
                        if let Some(message) = parsed.get("message") {
                            if let Some(content) = message.get("content").and_then(Value::as_str) {
                                if !content.is_empty() {
                                    yield LlmChunk::Content(content.to_string());
                                }
                            }
                            // Extract thinking/reasoning
                            if let Some(thinking) = message.get("thinking").and_then(Value::as_str) {
                                if !thinking.is_empty() {
                                    thinking_buffer.push_str(thinking);
                                }
                            }
                        }

                        // Check if this is the final chunk
                        if parsed.get("done").and_then(Value::as_bool).unwrap_or(false) {
                            // Extract tool calls from the final message
                            if let Some(message) = parsed.get("message") {
                                if let Some(tc_list) = message.get("tool_calls").and_then(Value::as_array) {
                                    let mut final_tool_calls = Vec::new();
                                    for tc_obj in tc_list {
                                        let fn_name = tc_obj
                                            .get("function")
                                            .and_then(|f| f.get("name"))
                                            .and_then(Value::as_str)
                                            .unwrap_or_default()
                                            .to_string();
                                        let fn_args = tc_obj
                                            .get("function")
                                            .and_then(|f| f.get("arguments"))
                                            .map(|a| serde_json::to_string(a).unwrap_or_else(|_| "{}".to_string()))
                                            .unwrap_or_else(|| "{}".to_string());
                                        if !fn_name.is_empty() {
                                            final_tool_calls.push(ToolCall {
                                                id: String::new(),
                                                type_: "function".to_string(),
                                                function: crate::ai_service::types::FunctionCall {
                                                    name: fn_name,
                                                    arguments: fn_args,
                                                },
                                            });
                                        }
                                    }
                                    if !final_tool_calls.is_empty() {
                                        yield LlmChunk::ToolCalls(final_tool_calls);
                                    }
                                }
                            }

                            if !thinking_buffer.is_empty() {
                                tracing::info!("[Ollama Thinking] {}", thinking_buffer);
                                yield LlmChunk::Reasoning(thinking_buffer.clone());
                            }

                            let done_reason = parsed.get("done_reason")
                                .and_then(Value::as_str)
                                .unwrap_or("stop")
                                .to_string();

                            yield LlmChunk::StreamEnd {
                                reason: Some(done_reason),
                                usage: Some(LlmUsage {
                                    prompt_tokens: parsed.get("prompt_eval_count").and_then(Value::as_u64).unwrap_or(0),
                                    completion_tokens: parsed.get("eval_count").and_then(Value::as_u64).unwrap_or(0),
                                    total_tokens: parsed.get("prompt_eval_count").and_then(Value::as_u64).unwrap_or(0)
                                        + parsed.get("eval_count").and_then(Value::as_u64).unwrap_or(0),
                                    cached_tokens: parsed.get("prompt_eval_cached_count").and_then(Value::as_u64).unwrap_or(0),
                                }),
                            };
                            return;
                        }
                    } else {
                        tracing::debug!("[Ollama] 无法解析 NDJSON 行: {line}");
                    }
                }
            }

            // Stream ended without a done:true chunk
            if !thinking_buffer.is_empty() {
                yield LlmChunk::Reasoning(thinking_buffer.clone());
            }
            yield LlmChunk::StreamEnd {
                reason: Some("stop".to_string()),
                usage: Some(LlmUsage::default()),
            };
        };

        Ok(Box::pin(stream))
    }

    /// 从非流式响应中提取文本。
    fn extract_text(parsed: &Value) -> Result<String> {
        tracing::warn!("parsed: {}", parsed);
        // TODO: debug
        let mut text = String::new();
        if let Some(message) = parsed.get("message") {
            if let Some(content) = message.get("content").and_then(Value::as_str) {
                text += content;
            }
        }
        if text.is_empty() {
            return Err(anyhow!("Ollama 响应中无可用文本内容"));
        }
        Ok(text)
    }

    /// 解析非流式响应中的工具调用。
    fn parse_response_with_tools(parsed: Value) -> Result<(String, Vec<ToolCall>)> {
        let mut content = String::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();

        if let Some(message) = parsed.get("message") {
            if let Some(c) = message.get("content") {
                if !c.is_null() {
                    content.push_str(c.as_str().unwrap_or(""));
                }
            }
            if let Some(tc_list) = message.get("tool_calls") {
                if let Some(arr) = tc_list.as_array() {
                    for tc_obj in arr {
                        let fn_name = tc_obj
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let fn_args: String = tc_obj
                            .get("function")
                            .and_then(|f| f.get("arguments"))
                            .map(|a| a.to_string())
                            .unwrap_or("{}".to_string());
                        if !fn_name.is_empty() {
                            tool_calls.push(ToolCall {
                                id: String::new(),
                                type_: "function".to_string(),
                                function: crate::ai_service::types::FunctionCall {
                                    name: fn_name,
                                    arguments: fn_args,
                                },
                            });
                        }
                    }
                }
            }
        }

        Ok((content, tool_calls))
    }
}

/// 跨分块查找字节子串（SSE 事件以空行分隔）。
///
/// `bytes_stream()` 的分块边界落在任意字节偏移上，若对每个分块单独
/// `String::from_utf8_lossy`，跨分块的多字节字符（中文占 3 字节）会被拆成
/// 两截、各自变成 U+FFFD；而 U+FFFD 在 JSON 字符串里是合法字符，
/// 后续 `serde_json::from_str` 不报错，损坏会静默流向回复、历史记录与 TTS
/// （与 Kimi-Code / Codex 的流式修复同款）。
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[async_trait]
impl LlmProvider for OllamaProvider {
    async fn list_models(&self, http: &Client) -> Result<Vec<LlmModelInfo>> {
        if self.model.is_empty() {
            return Err(anyhow!("请先填写 Ollama 模型名称（如 llama3:latest）"));
        }

        let tags_url = self.tags_endpoint();
        let response = http
            .get(&tags_url)
            .header(
                USER_AGENT,
                http::HeaderValue::from_static("lingchat-ollama/0.5"),
            )
            .send()
            .await
            .context("请求 Ollama 模型列表失败（/{}/api/tags）")?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response
                .text()
                .await
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>();
            return Err(anyhow!("获取 Ollama 模型列表失败 ({status}): {text}"));
        }

        let payload: Value = response.json().await.context("解析 Ollama 模型列表失败")?;

        let models = payload
            .get("models")
            .and_then(Value::as_array)
            .context("Ollama 响应中缺少 models 数组")?;

        let mut seen = std::collections::HashSet::new();
        let mut result = Vec::new();
        for record in models {
            let name = record
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_default()
                .to_string();
            if name.is_empty() || !seen.insert(name.clone()) {
                continue;
            }
            result.push(Self::normalize_model_record(record));
        }

        if result.is_empty() {
            return Err(anyhow!("Ollama 没有返回可用模型"));
        }

        tracing::info!("[Ollama] 已发现 {} 个模型", result.len());
        Ok(result)
    }

    async fn complete(&self, http: &Client, messages: &[LlmMessage]) -> Result<String> {
        let body = self.build_request(messages, false, None, None)?;
        let resp = http
            .post(self.endpoint())
            .headers(self.headers()?)
            .json(&body)
            .send()
            .await
            .context("Ollama 非流式调用失败")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp
                .text()
                .await
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>();
            return Err(anyhow!("Ollama 非流式调用失败 ({status}): {text}"));
        }

        let parsed: Value = resp.json().await.context("解析 Ollama 响应失败")?;
        Self::extract_text(&parsed)
    }

    async fn complete_stream(&self, http: &Client, messages: &[LlmMessage]) -> Result<ChunkStream> {
        self.stream_impl(http, messages, None, None).await
    }

    fn supports_streaming_tools(&self) -> bool {
        true
    }

    async fn complete_stream_with_tools(
        &self,
        http: &Client,
        messages: &[LlmMessage],
        tools: &[ToolDefinition],
        tool_choice: Option<&str>,
    ) -> Result<ChunkStream> {
        self.stream_impl(http, messages, Some(tools), tool_choice)
            .await
    }

    async fn complete_with_tools(
        &self,
        http: &Client,
        messages: &[LlmMessage],
        tools: &[ToolDefinition],
        tool_choice: Option<&str>,
    ) -> Result<LlmResponseWithTools> {
        let body = self.build_request(messages, false, Some(tools), tool_choice)?;
        let resp = http
            .post(self.endpoint())
            .headers(self.headers()?)
            .json(&body)
            .send()
            .await
            .context("Ollama function calling 请求失败")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp
                .text()
                .await
                .unwrap_or_default()
                .chars()
                .take(300)
                .collect::<String>();
            return Err(anyhow!("Ollama function calling 失败 ({status}): {text}"));
        }

        let parsed: Value = resp
            .json()
            .await
            .context("解析 Ollama function calling 响应失败")?;
        let (content, tool_calls) = Self::parse_response_with_tools(parsed)?;
        Ok(LlmResponseWithTools {
            content: if content.is_empty() {
                None
            } else {
                Some(content)
            },
            tool_calls: Some(tool_calls),
            usage: None,
        })
    }
}
