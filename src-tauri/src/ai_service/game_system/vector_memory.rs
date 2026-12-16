use chrono::{DateTime, Local, Utc};
use serde_json::Value;
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, OnceLock},
    time::Duration,
};
use tokio::sync::Mutex;
use tokio::task::spawn_blocking;

use engramai::{
    EmbeddingConfig, GateDecision, Memory, MemoryCluster, MemoryConfig, MemoryRecord, MemoryType,
    synthesis::{
        cluster, gate, insight,
        types::{ClusterDiscoveryConfig, GateConfig, InsightType, SynthesisOutput},
    },
};

use crate::ai_service::{
    llm::{LlmClient, LlmSlot, slot_snapshot},
    service::SharedAIService,
    types::LlmMessage,
};

/// 清理角色名中的非法文件名字符，兜底防空/防 `..`。
/// 复用 memory.rs 笔记模块的同名函数逻辑。
fn sanitize_role_name(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-' || *c == ' ')
        .collect();
    let cleaned = cleaned.trim().to_string();
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        "unknown".to_string()
    } else {
        cleaned
    }
}

/// 内存核心结构
pub struct NodeMemory {
    mem: Arc<std::sync::Mutex<Memory>>,
}

impl NodeMemory {
    const EMBEDDING_MODEL: &str = "mxbai-embed-large:latest";

    async fn create_memory(display_name: &str) -> Memory {
        let display_name = display_name.to_string();
        spawn_blocking(move || {
            tracing::info!("Creating memory for: {}", display_name);
            let config = MemoryConfig {
                embedding: EmbeddingConfig {
                    provider: "ollama".into(),
                    model: Self::EMBEDDING_MODEL.into(),
                    dimensions: 1024,
                    ..Default::default()
                },
                fts_weight: 0.35,
                embedding_weight: 0.45,
                actr_weight: 0.20,
                ..Default::default()
            };

            use crate::api::data_dir;
            let memory_path = data_dir()
                .join("game_data")
                .join("memories")
                .join(format!("{}.db", sanitize_role_name(&display_name)));

            // 确保路径存在
            if let Some(parent) = memory_path.parent() {
                if !parent.exists() {
                    std::fs::create_dir_all(parent).unwrap_or_else(|e| {
                        tracing::error!("Failed to create directory: {}", e);
                        panic!();
                    });
                }
            }

            Memory::new(memory_path.to_str().unwrap_or("debug.json"), Some(config)).unwrap_or_else(
                |e| {
                    tracing::error!("Failed to make memory from: {}", e);
                    panic!();
                },
            )
        })
        .await
        .unwrap()
    }

    async fn new(display_name: &str) -> Self {
        Self {
            mem: Arc::new(std::sync::Mutex::new(
                Self::create_memory(display_name).await,
            )),
        }
    }

    /// 写入新片段
    async fn write(
        &self,
        summary: String,
        memory_type: MemoryType,
        importance: Option<f64>,
        namespace: Option<String>,
    ) -> String {
        tracing::info!(
            "(debug) writing: {} | {:?} | {:?}",
            summary,
            importance,
            namespace
        );
        let mutex = self.mem.clone();
        spawn_blocking(move || {
            let mut mem = mutex.lock().unwrap();
            match mem.add_to_namespace(
                &summary,
                memory_type,
                importance,
                None,
                None,
                namespace.as_deref(),
            ) {
                Ok(id) => id,
                Err(e) => {
                    tracing::error!("Failed to add to memory: {}", e);
                    "".to_string()
                },
            }
        })
        .await
        .unwrap()
    }

    /// 召回记忆
    async fn recall(
        &self,
        max_nodes: usize,
        query: String,
        context: Option<Vec<String>>,
        namespace: String,
    ) -> Vec<String> {
        let mutex = self.mem.clone();
        spawn_blocking(move || {
            let mut output: Vec<String> = Vec::with_capacity(max_nodes);
            let mut mem = mutex.lock().unwrap();
            let results =
                match mem.recall_from_namespace(&query, max_nodes, context, None, Some(&namespace))
                {
                    Ok(a) => a,
                    Err(e) => {
                        tracing::error!("Failed to recall from memory: {}", e);
                        return Vec::new();
                    },
                };

            for result in results {
                output.push(format!(
                    "[confidence = {} ({:.2})] {} [时间：{}]",
                    result.confidence_label,
                    result.confidence,
                    result.record.content,
                    result
                        .record
                        .created_at
                        .with_timezone(&Local)
                        .format("%y/%m/%d，%H:%M")
                ));
            }
            tracing::info!("(debug) recalled: {:?}", output);

            output
        })
        .await
        .unwrap()
    }

    /// 获取最近 n 条记忆
    fn recall_recent(&self, n: usize, namespace: Option<&str>) -> Vec<MemoryRecord> {
        let mem = self.mem.lock().unwrap();
        if let Ok(memories) = mem.recall_recent(n, namespace) {
            memories
        } else {
            tracing::error!("Failed to recall recent from memory");
            Vec::new()
        }
    }

    /// 提取距离某个时间最近的 n 条记忆
    fn recall_in_range(
        &self,
        time: DateTime<Utc>,
        n: usize,
        namespace: Option<&str>,
    ) -> Vec<MemoryRecord> {
        let mem = self.mem.lock().unwrap();
        let mut records = match mem.storage().all_in_namespace(namespace) {
            Ok(r) => r,
            Err(e) => {
                tracing::error!("Failed to load memories: {}", e);
                return Vec::new();
            },
        };

        // Sort by absolute time difference, closest first
        records.sort_by_key(|record| {
            let diff = (record.created_at - time).abs(); // returns TimeDelta
            // `TimeDelta` is `Ord`, so it can be used as a sort key directly
            diff
        });

        records.truncate(n);
        records
    }

    /// 沉淀记忆
    async fn consolidate(&self, days: f64) {
        let mutex = self.mem.clone();
        spawn_blocking(move || {
            let mut mem = mutex.lock().unwrap();
            if let Err(e) = mem.consolidate(days) {
                tracing::error!("Failed to consolidate memory: {}", e);
            }
        })
        .await
        .unwrap()
    }

    /// 记忆合成，refactor of engramai::memory::Memory::synthesize
    async fn synthesize(&self, llm_slot: &LlmSlot, character_prompt: &str) {
        // Phase 1 — acquire stuff
        // held only for reading, then released for synthesis
        let llm = match Self::acquire_llm_client(llm_slot).await {
            Some(llm) => llm,
            None => return,
        };

        let (all_memories, clusters) = match self.load_memories_and_clusters().await {
            Some(data) => data,
            None => return,
        };
        tracing::info!(
            "[Vector Memory] Loaded {} memories and {} clusters.",
            all_memories.len(),
            clusters.len()
        );

        // Phase 2 — synthesis: generate an insight for every cluster that passes
        // the gate. Each cluster's LLM call runs concurrently.
        let synthesis_results: Vec<_> =
            Self::synthesize_clusters(llm, all_memories, &clusters, character_prompt).await;

        tracing::info!(
            "[Vector Memory] Synthesis completed for {} clusters.",
            synthesis_results.len()
        );
        if synthesis_results.is_empty() {
            return;
        }

        // Phase 3 — write: modify the memory object
        self.apply_synthesis_results(synthesis_results).await;
        // Forget memories that are too weak after synthesis
        self.forget_bulk(0.1).await;
    }

    async fn acquire_llm_client(llm_slot: &LlmSlot) -> Option<Arc<LlmClient>> {
        let Some(client) = slot_snapshot(llm_slot).await else {
            tracing::error!("[Vector Memory] LLM not initialized");
            return None;
        };
        Some(client)
    }

    async fn load_memories_and_clusters(
        &self,
    ) -> Option<(Vec<MemoryRecord>, Vec<(MemoryCluster, f64)>)> {
        tracing::warn!("[Synthesis] Loading memories and discovering clusters..."); // TODO: remove debug print
        let mutex = self.mem.clone();
        let result = spawn_blocking(move || {
            let mem = mutex.lock().unwrap();
            let storage = mem.storage();

            let all_memories = match storage.all() {
                Ok(memories) => memories,
                Err(e) => {
                    tracing::error!("[Synthesis] Failed to load all memories: {}", e);
                    return None;
                },
            };
            tracing::info!(
                "[Synthesis] Loaded {} memories from storage.",
                all_memories.len()
            ); // TODO: remove debug print

            let clusters_raw = match cluster::discover_clusters(
                &storage,
                &ClusterDiscoveryConfig {
                    cluster_threshold: 0.02,
                    max_cluster_size: 100,
                    min_importance: 0.09,
                    temporal_spread_minimum: Duration::ZERO,
                    ..Default::default()
                },
                Some(Self::EMBEDDING_MODEL),
            ) {
                Ok(clusters) => clusters,
                Err(e) => {
                    tracing::error!("[Synthesis] Failed to discover clusters: {}", e);
                    return None;
                },
            };
            tracing::info!(
                "[Synthesis] Discovered {} clusters from memories.",
                clusters_raw.len()
            ); // TODO: remove debug print

            let mut clusters: Vec<(MemoryCluster, f64)> = Vec::new();
            for cluster_data in clusters_raw {
                tracing::info!(
                    "[Synthesis] Checking coverage for cluster {} with {} members.",
                    cluster_data.id,
                    cluster_data.members.len()
                ); // TODO: remove debug print
                let covered_pct = match storage.check_coverage(&cluster_data.members) {
                    Ok(pct) => pct,
                    Err(e) => {
                        tracing::error!(
                            "[Synthesis] Skipping cluster {}, failed to check coverage: {}",
                            cluster_data.id,
                            e
                        );
                        continue; // Skip this cluster
                    },
                };
                clusters.push((cluster_data, covered_pct));
            }

            if clusters.is_empty() {
                tracing::info!("[Synthesis] No clusters found for synthesis.");
                return None;
            }

            Some((all_memories, clusters))
        })
        .await
        .unwrap_or_else(|e| {
            tracing::error!("[Synthesis] Failed to spawn blocking task: {}", e);
            return None;
        });

        return result;
    }

    async fn synthesize_clusters(
        llm: Arc<LlmClient>,
        all_memories: Vec<MemoryRecord>,
        clusters: &[(MemoryCluster, f64)],
        character_prompt: &str,
    ) -> Vec<(MemoryCluster, SynthesisOutput, f64, Vec<MemoryRecord>)> {
        let mut results = Vec::new();
        for (cluster_data, covered_pct) in clusters {
            let member_set: std::collections::HashSet<&str> =
                cluster_data.members.iter().map(|s| s.as_str()).collect();
            let members: Vec<MemoryRecord> = all_memories
                .clone()
                .into_iter()
                .filter(|m| member_set.contains(m.id.as_str()))
                .collect();

            let gate_result = gate::check_gate(
                cluster_data,
                &members,
                &GateConfig {
                    min_type_diversity: 1,
                    gate_quality_threshold: 0.2,
                    ..Default::default()
                },
                *covered_pct,
                true, // assume changed, should be fine as memories already synthesized got demoted, they are gated out
                false, // not all pairs similar
            );

            match &gate_result.decision {
                GateDecision::Synthesize { .. } => {
                    // Build prompt
                    let memories: String = {
                        let mut memories = String::new();
                        for member in members.iter() {
                            // Check metadata for emotional_valence
                            let emotion_str = member
                                .metadata
                                .as_ref()
                                .and_then(|m| m.get("emotional_valence"))
                                .map(|v| format!(", emotion: {v}"))
                                .unwrap_or_default();
                            memories.push_str(&format!(
                                "[{}: {} (type: {}, importance: {:.2}{})]\n",
                                member.id,
                                member.content,
                                member.memory_type,
                                member.importance,
                                emotion_str,
                            ));
                        }
                        memories
                    };

                    let prompt: &[LlmMessage] = &[
                        LlmMessage::system(format!(
                            r#"你是一个专业的【寻思专家】。接下来的消息中会包含你以前的聊天记录，请你从你的经历中归纳一条核心洞见。
如：“用户是男性”，“我很开心” 等

以下是每条洞见内容 (insight) 必须遵循的条件：
- 使用第一人称，主观的语言
- 必须是新的观察或思考，不能是总结或场景描述
- 包含 1 至 3 句子
- 必须提供记忆根据 (source_references)，即发现新信息的原始记忆的 ID

以下是置信度 (confidence) 的具体指引参考：
- confidence 0.0-0.3：猜的，有可能是错误的观察或结论（例如心情感觉）
- confidence 0.4-0.7：合理推测，有一定根据的观察或结论（例如性格特性）
- confidence 0.8-1.0：有逻辑必然性的观察或结论（例如数学答案）
尽量提供低置信度，有创意的洞见。

对于每条新信息，你必须按照以下 schema 输出，只输出 JSON，以字符 "{{" 开始，以字符 "}}" 结束，否则回复将被视为无效：
```
{{
  "insight": "string (the synthesized insight text)",
  "confidence": "number (0.0-1.0)",
  "insight_type": "pattern|rule|connection|contradiction",
  "source_references": ["mem_id_1", "mem_id_2"]
}}
```

以下是你的人设：
{character_prompt}

接下来的消息是你需要分析的聊天记录：
"#
                        )),
                        LlmMessage::user(memories),
                    ];
                    // TODO: remove debug print
                    tracing::debug!(
                        "[Synthesis] Sending prompt for cluster {}:\n{:?}",
                        cluster_data.id,
                        prompt
                    );

                    // Call LLM
                    let raw_response: String = match llm.complete(prompt).await {
                        Ok(resp) => resp,
                        Err(e) => {
                            tracing::error!(
                                "[Synthesis] Skipping cluster {}, LLM call failed: {}",
                                cluster_data.id,
                                e
                            );
                            continue; // Skip this cluster
                        },
                    };

                    // Validate output
                    let synthesis_output: SynthesisOutput = match insight::validate_output(
                        &raw_response,
                        cluster_data,
                        &members,
                    ) {
                        Ok(o) => o,
                        Err(e) => {
                            tracing::error!(
                                "[Synthesis] Skipping cluster {}, invalid synthesis output: {}. Raw response: {}",
                                cluster_data.id,
                                e,
                                raw_response
                            );
                            continue; // Skip this cluster if output is invalid
                        },
                    };

                    // Compute importance
                    let importance = insight::compute_insight_importance(
                        &synthesis_output,
                        cluster_data,
                        &members,
                    );

                    results.push((cluster_data.clone(), synthesis_output, importance, members));
                },
                default => {
                    tracing::warn!(
                        "[Synthesis] Cluster {} did not pass gate: {:?}",
                        cluster_data.id,
                        default
                    ); // TODO: remove debug print
                },
            }
        }

        results
    }

    async fn apply_synthesis_results(
        &self,
        synthesis_results: Vec<(MemoryCluster, SynthesisOutput, f64, Vec<MemoryRecord>)>,
    ) {
        tracing::warn!(
            "[Synthesis] Applying synthesis results for {} clusters.",
            synthesis_results.len()
        ); // TODO: remove debug print
        let mutex = self.mem.clone();
        spawn_blocking(move || {
            let mut mem = mutex.lock().unwrap();
            let storage = mem.storage_mut();

            /// Generate a short random hex ID.
            fn generate_id() -> String {
                use std::time::{SystemTime, UNIX_EPOCH};
                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .subsec_nanos();
                let random_part: u32 = nanos ^ std::process::id();
                format!("{:08x}", random_part)
            }

            for (cluster, output, importance, members) in synthesis_results {
                // Build metadata with is_synthesis flag (GUARD-5)
                let metadata = serde_json::json!({
                    "is_synthesis": true,
                    "source_cluster": cluster.id,
                    "insight_type": format!("{:?}", output.insight_type),
                    "confidence": output.confidence,
                    "source_count": output.source_references.len(),
                });

                // Determine memory type based on insight_type
                let memory_type = match output.insight_type {
                    InsightType::Pattern => "factual",
                    InsightType::Rule => "factual",
                    InsightType::Connection => "relational",
                    InsightType::Contradiction => "causal",
                };

                let id = &generate_id();

                // Store the insight
                match storage.begin_transaction() {
                    Ok(_) => tracing::info!("[Synthesis] Transaction started for insight {}.", id), // TODO: remove debug print
                    Err(e) => {
                        tracing::error!(
                            "[Synthesis] Failed to start transaction for insight {}: {}",
                            id,
                            e
                        );
                        continue; // Skip this insight if transaction fails
                    },
                }

                let store_result = storage.store_raw(
                    &id,
                    &output.insight_text,
                    memory_type,
                    importance,
                    Some(&serde_json::to_string(&metadata).unwrap_or_default()),
                );

                if let Err(e) = match store_result {
                    Ok(()) => storage.commit_transaction().map_err(|e| Box::new(e) as Box<dyn std::error::Error>),
                    Err(e) => {
                        Err(e)
                    },
                } {
                        tracing::error!(
                            "[Synthesis] Failed to commit transaction for insight {}: {}. Rolling back.",
                            id, e
                        );
                        if let Err(e) = storage.rollback_transaction() {
                            tracing::error!(
                                "[Synthesis] Failed to rollback transaction: {}",
                                e
                            );
                        }
                        continue; // Skip this insight if commit fails
                }

                // 3. Demote source importances
                for source_id in &output.source_references {
                    if let Some(member) = members.iter().find(|m| m.id == *source_id) {
                        let new_importance = member.importance * 0.8; // Demote by 20%
                        match storage.update_importance(source_id, new_importance) {
                            Ok(_) => tracing::warn!(
                                "[Synthesis] Demoted importance of memory {} to {:.2}",
                                source_id,
                                new_importance
                            ), // TODO: remove debug print
                            Err(e) => tracing::error!(
                                "[Synthesis] Failed to update importance of memory {}: {}",
                                source_id,
                                e
                            ),
                        }
                    }
                }
            }
        })
        .await
        .unwrap_or_else(|e| {
            tracing::error!(
                "[Synthesis] Failed to spawn blocking task for writing insights: {}",
                e
            );
        });
    }

    /// 清理过期记忆
    /// Modified from engramai::memory::Memory::forget_bulk
    async fn forget_bulk(&self, threshold: f64) {
        tracing::warn!("[Vector Memory] Starting bulk forget process..."); // TODO: remove debug print
        let mutex = self.mem.clone();
        spawn_blocking(move || {
            let mut mem = mutex.lock().unwrap();
            let storage = mem.storage_mut();

            let now = Utc::now();

            // Phase A: soft-delete weak memories (that aren't already soft-deleted)
            let all = match storage.all() {
                Ok(records) => records,
                Err(e) => {
                    tracing::error!("[Vector Memory] Failed to load all memories: {}", e);
                    return;
                },
            };

            for record in &all {
                if record.pinned {
                    continue;
                }
                let effective = engramai::models::ebbinghaus::effective_strength(record, now);
                if effective < threshold {
                    match storage.soft_delete(&record.id) {
                        Ok(_) => tracing::info!(
                            "[Vector Memory] Soft deleted record {}: {}",
                            record.id,
                            record.content
                        ),
                        Err(e) => tracing::error!(
                            "[Vector Memory] Failed to soft delete record {}: {}",
                            record.id,
                            e
                        ),
                    }
                }
            }

            // Phase B: hard-delete memories that were soft-deleted > 30 days ago
            let deleted = match storage.list_deleted(Some("*")) {
                Ok(records) => records,
                Err(e) => {
                    tracing::error!("[Vector Memory] Failed to find deleted memories: {}", e);
                    return;
                },
            };
            for record in &deleted {
                // Parse deleted_at from DB column
                if let Some(deleted_at_str) = match storage.get_deleted_at(&record.id) {
                    Ok(value) => value,
                    Err(e) => {
                        tracing::error!(
                            "[Vector Memory] Failed to get deletion time for record {}: {}",
                            record.id,
                            e
                        );
                        None // Skip this record
                    },
                } {
                    if let Ok(deleted_at) = chrono::DateTime::parse_from_rfc3339(&deleted_at_str) {
                        let days_deleted = (now - deleted_at.with_timezone(&Utc)).num_days();
                        if days_deleted >= 30 {
                            match storage.hard_delete_cascade(&record.id) {
                                Ok(_) => tracing::info!(
                                    "[Vector Memory] Hard deleted record {}: {}",
                                    record.id,
                                    record.content
                                ),
                                Err(e) => tracing::error!(
                                    "[Vector Memory] Failed to hard delete record {}: {}",
                                    record.id,
                                    e
                                ),
                            }
                        }
                    }
                }
            }
        })
        .await
        .unwrap();
    }
}

pub struct SynthesisLoop {
    ai_service: SharedAIService,
    llm_slot: LlmSlot,
}

impl SynthesisLoop {
    pub fn new(ai_service: SharedAIService, llm_slot: LlmSlot) -> Self {
        Self {
            ai_service,
            llm_slot,
        }
    }

    pub async fn start(self) {
        let _handle = tokio::spawn(async move {
            tracing::info!("[Vector memory] Synthesis loop started.");

            loop {
                // Loop runs every 1200 seconds
                tokio::time::sleep(Duration::from_secs(1200)).await;

                let Some((display_name, character_prompt)): Option<(String, String)> = ({
                    let service = self.ai_service.lock().await;
                    let gs = service.game_status.lock().await;
                    if let Some(role) = gs
                        .current_role_id
                        .and_then(|role_id| gs.role_manager.get_loaded(role_id))
                    {
                        if let Some(prompt) = role.settings.system_prompt.clone() {
                            Some((role.settings.ai_name.clone(), prompt))
                        } else {
                            tracing::error!("[Vector memory] No character prompt for {:?}.", role);
                            None
                        }
                    } else {
                        None
                    }
                }) else {
                    tracing::error!("[Vector memory] Error initializing synthesis, skipping...");
                    continue;
                };
                synthesize_memory(&display_name, &self.llm_slot, &character_prompt).await;
            }
        });
    }
}

/// LLM 接口
static DREAMS_CLIENT: LazyLock<LlmSlot> =
    LazyLock::new(|| std::sync::Arc::new(tokio::sync::RwLock::new(None)));

pub async fn set_dreams_client(client: Option<Arc<LlmClient>>) {
    let mut dreams_client = DREAMS_CLIENT.write().await;
    *dreams_client = client;
    tracing::info!("[switch_llm] 发呆 LLM 槽位已热切换");
}

/// 记忆：按角色分文件存储，键为 display_name
static NODE_MEMS: OnceLock<Mutex<HashMap<String, Arc<NodeMemory>>>> = OnceLock::new();

fn node_mems() -> &'static Mutex<HashMap<String, Arc<NodeMemory>>> {
    NODE_MEMS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 创建共享实例
async fn new_memory(display_name: &str) -> Arc<NodeMemory> {
    Arc::new(NodeMemory::new(display_name).await)
}

/// 获取或创建指定角色的记忆实例
async fn get_or_create_mem(display_name: &str) -> Arc<NodeMemory> {
    let mut map = node_mems().lock().await;
    if let Some(mem) = map.get(display_name) {
        return mem.clone();
    }
    let mem = new_memory(display_name).await;
    tracing::info!("已创建角色 {} 的记忆", display_name);
    map.insert(display_name.to_string(), mem.clone());
    // 获取最新记忆时间并沉淀记忆
    let recent_memories = mem.recall_recent(1, Some("chat_msg"));
    if let Some(latest) = recent_memories.first() {
        let duration = Utc::now().signed_duration_since(latest.created_at);
        let days = duration.num_seconds() as f64 / 86400.0; // 转换为天数
        if days > 0.1 {
            mem.consolidate(days).await;
        }
        // Debug
        tracing::info!(
            "(debug) 角色 {} 记忆的最接近消息：{}\n时间：{}",
            display_name,
            latest.content,
            latest.created_at
        );
    }
    mem
}

/// 召回角色的节点记忆
pub async fn recall_vector_memory(
    display_name: &str,
    max_nodes: usize,
    query: String,
    context: Option<Vec<String>>,
    namespace: String,
) -> Vec<String> {
    get_or_create_mem(display_name)
        .await
        .recall(max_nodes, query, context, namespace)
        .await
}

/// 写入角色的节点记忆
pub async fn write_vector_memory(
    display_name: &str,
    summary: String,
    importance: Option<f64>,
    namespace: Option<String>,
) -> String {
    write_memory_with_type(
        display_name,
        summary,
        MemoryType::Episodic,
        importance,
        namespace,
    )
    .await
}

/// 写入角色的节点记忆
pub async fn write_memory_with_type(
    display_name: &str,
    summary: String,
    memory_type: MemoryType,
    importance: Option<f64>,
    namespace: Option<String>,
) -> String {
    get_or_create_mem(display_name)
        .await
        .write(summary, memory_type, importance, namespace)
        .await
}

/// 根据时间获取记忆（默认最近时间）
pub async fn recall_node_memory_in_range(
    display_name: &str,
    time: Option<DateTime<Utc>>,
    max_nodes: usize,
    namespace: Option<&str>,
) -> Vec<MemoryRecord> {
    match time {
        Some(time) => get_or_create_mem(display_name)
            .await
            .recall_in_range(time, max_nodes, namespace),
        None => get_or_create_mem(display_name)
            .await
            .recall_recent(max_nodes, namespace),
    }
}

/// 沉淀记忆
pub async fn consolidate_memory(display_name: &str, days: f64) {
    get_or_create_mem(display_name)
        .await
        .consolidate(days)
        .await
}

pub async fn synthesize_memory(display_name: &str, llm: &LlmSlot, character_prompt: &str) {
    tracing::info!("[Synthesis] synthesizing for: {}", display_name);
    get_or_create_mem(display_name)
        .await
        .synthesize(llm, character_prompt)
        .await
}

pub async fn daydream(
    display_name: &str,
    character_prompt: &str,
    reason: &str,
    topic: Option<String>,
    llm: Arc<LlmClient>, // 从 LlmSlot 快照传入
) -> Result<String, anyhow::Error> {
    // 1. 取素材
    if reason.is_empty() {
        return Err(anyhow::anyhow!("reason 不能为空"));
    }
    let mut records = recall_node_memory_in_range(display_name, None, 8, Some("chat_msg")).await;
    records.reverse();
    let mut memories_prompt: String = "以下是你的发呆素材：".to_string();
    for record in records {
        memories_prompt += &format!(
            "\n{}\n[时间：{}]\n---",
            record.content,
            record
                .created_at
                .with_timezone(&Local)
                .format("%y/%m/%d，%H:%M")
        );
    }
    if let Some(query) = topic {
        memories_prompt += &recall_vector_memory(display_name, 8, query, None, "*".to_string())
            .await
            .join("\n---\n");
    }

    // 2. 组 task_prompt
    let task_prompt = format!("\n\n你正在自己无监管的思绪中发呆，原因是\"{}\"\n", reason)
        + r#"
接下来无论你产生任何回复都不会被用户观察到，不要对用户说话，不要做出行为或描述场景，只要思考就好。
接下来请自言自语（比如展望未来，复习刚才对话，或者理性分析），发散出大约 3000 字的文案以解决上述情况。
"#;

    let system_prompt = format!("{}{}{}", character_prompt, task_prompt, memories_prompt);

    // 3. 自言自语长文
    let Some(monologue_llm) = slot_snapshot(&DREAMS_CLIENT).await else {
        tracing::error!("发呆 LLM 槽位未配置！");
        return Err(anyhow::anyhow!("发呆 LLM 槽位未配置！"));
    };
    let monologue = monologue_llm
        .complete(&vec![crate::ai_service::types::LlmMessage::system(
            system_prompt,
        )])
        .await?;
    tracing::info!("(debug) 已完成思考：{}", &monologue);

    // 4. 跑 extraction prompt → JSON insights
    let extraction_prompt = format!(
        "{}{}",
        r#"
你是一个专业的【思绪分析专家】。接下来的消息中会包含你自己的思考内容，你的任务是抽取你自己思考内容中的结论。
请从你思考的长文段中抽取 3-10 条信息
如：“用户是男性”，“我很开心” 等
不要记录客观上不可察觉的信息（如思绪的过程）
使用第一人称，主观的语言

以下是重要度的具体指引参考：
- 重要度 0.1-0.3：不太重要的信息，比如：事情经过，细节，暂时时效性的信息。
- 重要度 0.4-0.6：重要的信息，比如：重要的事情发生，个人观点，爱好，情绪表达等。
- 重要度 0.7-0.9：不能忽视的重要信息，比如：剧烈的情绪，关键的事件，学会的技能等。
越是复杂的信息，重要度越低。例如：
代码的实现 - 复杂，不重要
事件的过程 - 复杂，较不重要
出现的情绪 - 简单，重要


对于每条新信息，请严格按照以下格式输出，只输出 JSON，以字符 "{" 开始，以字符 "}" 结束：
{
    "insights": [
        {
            "content": "<信息内容>",
            "importance": <重要度，0.0-1.0 之间的浮点数>
        },
        ... // 更多信息
    ]
}

"#,
        character_prompt
    );

    let mut attempts = 0;
    let mut response = "".to_string();
    while attempts < 5 {
        match llm
            .complete(&vec![
                crate::ai_service::types::LlmMessage::system(&extraction_prompt),
                crate::ai_service::types::LlmMessage::user(&monologue),
                crate::ai_service::types::LlmMessage::assistant("{"),
            ])
            .await
        {
            Ok(result) => {
                response = result;
                break;
            },
            Err(e) => {
                tracing::warn!("Extraction failed: {}", e);
                attempts += 1;
                continue;
            },
        }
    }
    if response.is_empty() {
        tracing::error!("发呆抽取记忆失败！Aborting...");
        return Ok(monologue);
    }

    if !response.starts_with("{") {
        response = "{".to_string() + &response;
    }

    // 5. Parse insights
    if let Ok(insights) = serde_json::from_str(&response) {
        let insights: Value = insights;
        tracing::info!("Insights: {}", insights);
        for insight in insights["insights"].as_array().unwrap_or(&Vec::new()) {
            let (Some(content), Some(importance)) =
                (insight["content"].as_str(), insight["importance"].as_f64())
            else {
                tracing::warn!("跳过格式异常的 insight: {insight}");
                continue; // 跳过坏条目
            };
            let _id = write_memory_with_type(
                display_name,
                content.to_string(),
                MemoryType::Opinion,
                Some(importance),
                Some("insight".to_string()),
            )
            .await;
        }
        consolidate_memory(display_name, 0.2).await;
    } else {
        tracing::error!(
            "Failed to parse insights because of invalid JSON: {}",
            response
        );
    }
    return Ok(monologue);
}
