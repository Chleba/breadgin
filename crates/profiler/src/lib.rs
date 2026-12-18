use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Runtime model dims for the expert profiler. Replaces the former
/// compile-time `NUM_ROUTED_LAYERS=42` / `NUM_EXPERTS=288` constants so the
/// profiler works for any model family (dims flow from the loaded config via
/// `ModelFamily::profiler_dims`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfilerDims {
    /// Absolute layer index of the first routed-MoE layer (GLM: 3).
    pub first_routed_layer: usize,
    /// Number of routed-MoE layers (GLM: 42).
    pub n_routed_layers: usize,
    /// Routed experts per MoE layer (GLM: 288).
    pub n_experts: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProfilerLevel {
    Off,
    Counters,
    Sampled,
    Trace,
}

impl ProfilerLevel {
    pub fn from_str_opt(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "counters" => Ok(Self::Counters),
            "sampled" => Ok(Self::Sampled),
            "trace" => Ok(Self::Trace),
            other => Err(format!(
                "invalid profiler level '{}', expected off|counters|sampled|trace",
                other
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeviceMemoryLedger {
    pub device_id: usize,
    pub fixed_weights_bytes: u64,
    pub expert_weights_bytes: u64,
    pub kda_state_bytes: u64,
    pub dsa_kv_index_bytes: u64,
    pub staging_workspace_bytes: u64,
    pub active_bytes: u64,
    pub reserved_bytes: u64,
    pub total_hbm_bytes: u64,
    pub physical_link_counters: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LayerStepStats {
    pub step: u64,
    pub layer: usize,
    pub device_id: usize,
    pub phase: String,
    pub logical_assignments: u64,
    pub unique_expert_requests: u64,
    pub unique_requested_bytes: u64,
    pub hbm_ready_bytes: u64,
    pub inflight_joins: u64,
    pub h2d_submitted_bytes: u64,
    pub h2d_completed_bytes: u64,
    pub d2h_submitted_bytes: u64,
    pub d2h_completed_bytes: u64,
    pub p2p_submitted_bytes: u64,
    pub p2p_completed_bytes: u64,
    pub migrations: u64,
    pub prefetch_useful: u64,
    pub prefetch_wasted: u64,
    pub reuse_after_eviction: u64,
    pub immutable_evictions: u64,
    pub compute_ns: u64,
    pub exposed_stall_ns: u64,
    pub unattributed_stall_ns: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEvent {
    pub ts_ns: u64,
    pub dur_ns: u64,
    pub device_id: usize,
    pub layer: usize,
    pub step: u64,
    pub lane: String, // "cpu_router", "h2d", "d2h", "p2p", "compute", "exposed_wait", "shared_unknown"
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerAggregate {
    pub layer: usize,
    pub device_id: usize,
    pub logical_assignments: u64,
    pub unique_expert_requests: u64,
    pub unique_requested_bytes: u64,
    pub hbm_ready_bytes: u64,
    pub hbm_byte_hit_rate: f64,
    pub h2d_completed_bytes: u64,
    pub p2p_completed_bytes: u64,
    pub compute_ns: u64,
    pub exposed_stall_ns: u64,
    pub unattributed_stall_ns: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopIssue {
    pub rank: usize,
    pub layer: usize,
    pub device_id: usize,
    pub reason: String,
    pub metric_value: f64,
    pub metric_unit: String,
    pub attribution: String, // "causal" or "shared/unknown"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfilerSummary {
    pub schema_version: String,
    pub level: ProfilerLevel,
    pub claim_qualification: String,
    pub physical_link_counters_status: String,
    pub model_id: String,
    pub build_id: String,
    pub workload_id: String,
    pub total_steps: u64,
    pub total_logical_assignments: u64,
    pub total_unique_expert_requests: u64,
    pub total_unique_requested_bytes: u64,
    pub total_hbm_ready_bytes: u64,
    pub overall_hbm_byte_hit_rate: f64,
    pub total_h2d_completed_bytes: u64,
    pub total_d2h_completed_bytes: u64,
    pub total_p2p_completed_bytes: u64,
    pub dropped_trace_events_per_device: HashMap<usize, u64>,
    pub device_ledgers: Vec<DeviceMemoryLedger>,
    pub layer_aggregates: Vec<LayerAggregate>,
    pub top_issues: Vec<TopIssue>,
}

/// First-class Memory + Expert Profiler (Runbook §5).
/// Zero prompt content stored; bounded per-device trace ring buffers with mandatory drop counters.
pub struct Profiler {
    level: ProfilerLevel,
    model_id: String,
    build_id: String,
    workload_id: String,
    sample_stride: u64,
    max_trace_per_device: usize,
    dims: ProfilerDims,

    pub device_ledgers: HashMap<usize, DeviceMemoryLedger>,
    /// `n_routed_layers` x `n_experts` activation counts (runtime dims)
    pub heatmap: Vec<Vec<u64>>,
    pub step_records: Vec<LayerStepStats>,
    pub trace_events: HashMap<usize, Vec<TraceEvent>>,
    pub dropped_events: HashMap<usize, u64>,
    /// Optional residency tracking per (device, layer) -> set of resident expert IDs
    resident_experts: HashMap<(usize, usize), HashSet<usize>>,
    evicted_experts: HashMap<(usize, usize), HashSet<usize>>,
}

impl Profiler {
    pub fn new(
        level: ProfilerLevel,
        model_id: impl Into<String>,
        max_trace_per_device: usize,
        dims: ProfilerDims,
    ) -> Self {
        Self {
            level,
            model_id: model_id.into(),
            build_id: env!("CARGO_PKG_VERSION").to_string(),
            workload_id: "default".to_string(),
            sample_stride: 4,
            max_trace_per_device: max_trace_per_device.max(64),
            device_ledgers: HashMap::new(),
            heatmap: vec![vec![0u64; dims.n_experts]; dims.n_routed_layers],
            step_records: Vec::new(),
            trace_events: HashMap::new(),
            dropped_events: HashMap::new(),
            resident_experts: HashMap::new(),
            evicted_experts: HashMap::new(),
            dims,
        }
    }

    /// Construct a profiler from explicit MoE shape parameters.
    pub fn new_with_moe_shape(
        level: ProfilerLevel,
        model_id: impl Into<String>,
        max_trace_per_device: usize,
        first_routed_layer: usize,
        num_routed_layers: usize,
        num_experts: usize,
    ) -> Self {
        Self::new(
            level,
            model_id,
            max_trace_per_device,
            ProfilerDims {
                first_routed_layer,
                n_routed_layers: num_routed_layers,
                n_experts: num_experts,
            },
        )
    }

    /// Runtime model dims this profiler was constructed with.
    #[inline]
    pub fn dims(&self) -> ProfilerDims {
        self.dims
    }

    #[inline]
    pub fn level(&self) -> ProfilerLevel {
        self.level
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.level != ProfilerLevel::Off
    }

    pub fn set_workload_id(&mut self, id: impl Into<String>) {
        self.workload_id = id.into();
    }

    pub fn set_device_ledger(&mut self, mut ledger: DeviceMemoryLedger) {
        if ledger.physical_link_counters.is_empty() {
            ledger.physical_link_counters =
                "UNAVAILABLE (physical PCIe link hardware counters not probed)".to_string();
        }
        self.device_ledgers.insert(ledger.device_id, ledger);
    }

    /// Register which experts are initially HBM-resident for a given (device, layer).
    pub fn set_resident_experts(&mut self, device_id: usize, layer: usize, experts: impl IntoIterator<Item = usize>) {
        let set: HashSet<usize> = experts.into_iter().collect();
        self.resident_experts.insert((device_id, layer), set);
    }

    /// Mark an immutable eviction (no copy-back of weights).
    pub fn record_eviction(&mut self, device_id: usize, layer: usize, expert_id: usize) {
        if let Some(res) = self.resident_experts.get_mut(&(device_id, layer)) {
            res.remove(&expert_id);
        }
        self.evicted_experts
            .entry((device_id, layer))
            .or_default()
            .insert(expert_id);
    }

    /// Record one routed MoE layer execution for a batch of tokens.
    /// `routed_assignments`: flat slice of expert IDs selected across all tokens in this step (len = n_tokens * top_k).
    /// `expert_packed_bytes`: packed byte size of a single expert's weights+scales.
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_step(
        &mut self,
        step: u64,
        layer: usize,
        device_id: usize,
        phase: Phase,
        routed_assignments: &[usize],
        expert_packed_bytes: u64,
        compute_ns: u64,
        exposed_stall_ns: u64,
        unattributed_stall_ns: u64,
        ts_ns: u64,
    ) {
        if self.level == ProfilerLevel::Off {
            return;
        }
        if self.level == ProfilerLevel::Sampled && (step % self.sample_stride != 0) {
            return;
        }

        let logical_assignments = routed_assignments.len() as u64;
        let mut unique_set: HashSet<usize> = HashSet::with_capacity(routed_assignments.len());
        for &e in routed_assignments {
            unique_set.insert(e);
            if layer >= self.dims.first_routed_layer
                && layer < self.dims.first_routed_layer + self.dims.n_routed_layers
                && e < self.dims.n_experts
            {
                self.heatmap[layer - self.dims.first_routed_layer][e] += 1;
            }
        }

        let unique_count = unique_set.len() as u64;
        let unique_requested_bytes = unique_count * expert_packed_bytes;

        let mut ready_count = 0u64;
        let mut h2d_bytes = 0u64;
        let mut reuse_after_eviction = 0u64;

        let res_entry = self.resident_experts.get_mut(&(device_id, layer));
        let ev_entry = self.evicted_experts.get_mut(&(device_id, layer));

        match res_entry {
            Some(res_set) => {
                for &e in &unique_set {
                    if res_set.contains(&e) {
                        ready_count += 1;
                    } else {
                        // Miss -> load from host (H2D), immutable residency updated
                        h2d_bytes += expert_packed_bytes;
                        res_set.insert(e);
                        if let Some(ev) = ev_entry.as_ref() {
                            if ev.contains(&e) {
                                reuse_after_eviction += 1;
                            }
                        }
                    }
                }
            }
            None => {
                // Default full-resident mode: all experts are already in HBM on this device
                ready_count = unique_count;
            }
        }

        let hbm_ready_bytes = ready_count * expert_packed_bytes;

        self.step_records.push(LayerStepStats {
            step,
            layer,
            device_id,
            phase: match phase {
                Phase::Prefill => "prefill".to_string(),
                Phase::Decode => "decode".to_string(),
            },
            logical_assignments,
            unique_expert_requests: unique_count,
            unique_requested_bytes,
            hbm_ready_bytes,
            inflight_joins: 0,
            h2d_submitted_bytes: h2d_bytes,
            h2d_completed_bytes: h2d_bytes,
            d2h_submitted_bytes: 0,
            d2h_completed_bytes: 0,
            p2p_submitted_bytes: 0,
            p2p_completed_bytes: 0,
            migrations: 0,
            prefetch_useful: 0,
            prefetch_wasted: 0,
            reuse_after_eviction,
            immutable_evictions: 0,
            compute_ns,
            exposed_stall_ns,
            unattributed_stall_ns,
        });

        if self.level == ProfilerLevel::Trace {
            self.push_trace_event(TraceEvent {
                ts_ns,
                dur_ns: compute_ns,
                device_id,
                layer,
                step,
                lane: "compute".to_string(),
                detail: format!("moe unique={} hit={}/{}", unique_count, ready_count, unique_count),
            });
            if h2d_bytes > 0 {
                self.push_trace_event(TraceEvent {
                    ts_ns,
                    dur_ns: exposed_stall_ns,
                    device_id,
                    layer,
                    step,
                    lane: "h2d".to_string(),
                    detail: format!("miss_bytes={}", h2d_bytes),
                });
            }
            if unattributed_stall_ns > 0 {
                self.push_trace_event(TraceEvent {
                    ts_ns,
                    dur_ns: unattributed_stall_ns,
                    device_id,
                    layer,
                    step,
                    lane: "shared_unknown".to_string(),
                    detail: "unattributed_stall".to_string(),
                });
            }
        }
    }

    pub fn record_stage_transfer(
        &mut self,
        step: u64,
        src_dev: usize,
        dst_dev: usize,
        bytes: u64,
        dur_ns: u64,
        ts_ns: u64,
    ) {
        if self.level == ProfilerLevel::Off {
            return;
        }
        if self.level == ProfilerLevel::Sampled && (step % self.sample_stride != 0) {
            return;
        }
        self.step_records.push(LayerStepStats {
            step,
            layer: 999, // pipeline boundary transfer
            device_id: src_dev,
            phase: "transfer".to_string(),
            p2p_submitted_bytes: bytes,
            p2p_completed_bytes: bytes,
            exposed_stall_ns: dur_ns,
            ..Default::default()
        });
        if self.level == ProfilerLevel::Trace {
            self.push_trace_event(TraceEvent {
                ts_ns,
                dur_ns,
                device_id: src_dev,
                layer: 999,
                step,
                lane: "p2p".to_string(),
                detail: format!("dev{}->dev{} {}B", src_dev, dst_dev, bytes),
            });
        }
    }

    fn push_trace_event(&mut self, ev: TraceEvent) {
        let dev = ev.device_id;
        let buf = self.trace_events.entry(dev).or_default();
        if buf.len() >= self.max_trace_per_device {
            *self.dropped_events.entry(dev).or_insert(0) += 1;
        } else {
            buf.push(ev);
        }
    }

    pub fn summarize(&self) -> ProfilerSummary {
        let mut by_layer: HashMap<(usize, usize), LayerAggregate> = HashMap::new();
        let mut total_logical = 0u64;
        let mut total_unique = 0u64;
        let mut total_req_b = 0u64;
        let mut total_ready_b = 0u64;
        let mut total_h2d = 0u64;
        let mut total_d2h = 0u64;
        let mut total_p2p = 0u64;
        let mut max_step = 0u64;

        for rec in &self.step_records {
            max_step = max_step.max(rec.step + 1);
            total_logical += rec.logical_assignments;
            total_unique += rec.unique_expert_requests;
            total_req_b += rec.unique_requested_bytes;
            total_ready_b += rec.hbm_ready_bytes;
            total_h2d += rec.h2d_completed_bytes;
            total_d2h += rec.d2h_completed_bytes;
            total_p2p += rec.p2p_completed_bytes;

            let e = by_layer
                .entry((rec.layer, rec.device_id))
                .or_insert_with(|| LayerAggregate {
                    layer: rec.layer,
                    device_id: rec.device_id,
                    logical_assignments: 0,
                    unique_expert_requests: 0,
                    unique_requested_bytes: 0,
                    hbm_ready_bytes: 0,
                    hbm_byte_hit_rate: 1.0,
                    h2d_completed_bytes: 0,
                    p2p_completed_bytes: 0,
                    compute_ns: 0,
                    exposed_stall_ns: 0,
                    unattributed_stall_ns: 0,
                });
            e.logical_assignments += rec.logical_assignments;
            e.unique_expert_requests += rec.unique_expert_requests;
            e.unique_requested_bytes += rec.unique_requested_bytes;
            e.hbm_ready_bytes += rec.hbm_ready_bytes;
            e.h2d_completed_bytes += rec.h2d_completed_bytes;
            e.p2p_completed_bytes += rec.p2p_completed_bytes;
            e.compute_ns += rec.compute_ns;
            e.exposed_stall_ns += rec.exposed_stall_ns;
            e.unattributed_stall_ns += rec.unattributed_stall_ns;
        }

        let mut layer_aggregates: Vec<LayerAggregate> = by_layer
            .into_values()
            .map(|mut a| {
                a.hbm_byte_hit_rate = if a.unique_requested_bytes > 0 {
                    a.hbm_ready_bytes as f64 / a.unique_requested_bytes as f64
                } else {
                    1.0
                };
                a
            })
            .collect();

        // Rank layers by total stall + compute descending (triage order)
        layer_aggregates.sort_by(|a, b| {
            let sa = a.exposed_stall_ns + a.unattributed_stall_ns + a.compute_ns;
            let sb = b.exposed_stall_ns + b.unattributed_stall_ns + b.compute_ns;
            sb.cmp(&sa).then_with(|| a.layer.cmp(&b.layer))
        });

        let top_issues: Vec<TopIssue> = layer_aggregates
            .iter()
            .take(10)
            .enumerate()
            .map(|(i, a)| {
                let (reason, val, unit, attr) = if a.h2d_completed_bytes > 0 {
                    (
                        format!("H2D miss traffic (hit {:.1}%)", a.hbm_byte_hit_rate * 100.0),
                        a.h2d_completed_bytes as f64 / (1024.0 * 1024.0),
                        "MiB".to_string(),
                        "causal".to_string(),
                    )
                } else if a.unattributed_stall_ns > a.exposed_stall_ns {
                    (
                        "Unattributed stall (shared/unknown)".to_string(),
                        a.unattributed_stall_ns as f64 / 1e6,
                        "ms".to_string(),
                        "shared/unknown".to_string(),
                    )
                } else if a.exposed_stall_ns > 0 {
                    (
                        "Exposed transfer/wait stall".to_string(),
                        a.exposed_stall_ns as f64 / 1e6,
                        "ms".to_string(),
                        "causal".to_string(),
                    )
                } else {
                    (
                        "Compute-bound MoE layer".to_string(),
                        a.compute_ns as f64 / 1e6,
                        "ms".to_string(),
                        "causal".to_string(),
                    )
                };
                TopIssue {
                    rank: i + 1,
                    layer: a.layer,
                    device_id: a.device_id,
                    reason,
                    metric_value: val,
                    metric_unit: unit,
                    attribution: attr,
                }
            })
            .collect();

        let mut ledgers: Vec<DeviceMemoryLedger> = self.device_ledgers.values().cloned().collect();
        ledgers.sort_by_key(|l| l.device_id);

        let claim_qualification = match self.level {
            ProfilerLevel::Off => "profiler disabled".to_string(),
            ProfilerLevel::Counters => "exact counters (aggregates only; critical-path timeline requires lossless trace)".to_string(),
            ProfilerLevel::Sampled => format!("SAMPLED ESTIMATE (stride={}; not exact counters)", self.sample_stride),
            ProfilerLevel::Trace => {
                let any_drops = self.dropped_events.values().any(|&d| d > 0);
                if any_drops {
                    "LOSSY TRACE (events dropped — critical-path claims invalid)".to_string()
                } else {
                    "exact counters + lossless correlated trace".to_string()
                }
            }
        };

        ProfilerSummary {
            schema_version: "0.1".to_string(),
            level: self.level,
            claim_qualification,
            physical_link_counters_status: "UNAVAILABLE (not probed; software-submitted transfer bytes only)".to_string(),
            model_id: self.model_id.clone(),
            build_id: self.build_id.clone(),
            workload_id: self.workload_id.clone(),
            total_steps: max_step,
            total_logical_assignments: total_logical,
            total_unique_expert_requests: total_unique,
            total_unique_requested_bytes: total_req_b,
            total_hbm_ready_bytes: total_ready_b,
            overall_hbm_byte_hit_rate: if total_req_b > 0 {
                total_ready_b as f64 / total_req_b as f64
            } else {
                1.0
            },
            total_h2d_completed_bytes: total_h2d,
            total_d2h_completed_bytes: total_d2h,
            total_p2p_completed_bytes: total_p2p,
            dropped_trace_events_per_device: self.dropped_events.clone(),
            device_ledgers: ledgers,
            layer_aggregates,
            top_issues,
        }
    }

    pub fn export_jsonl(&self, path: &Path) -> std::io::Result<()> {
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        for rec in &self.step_records {
            serde_json::to_writer(&mut w, rec)?;
            writeln!(&mut w)?;
        }
        w.flush()
    }

    /// Generate a self-contained offline HTML dashboard (zero external network assets).
    pub fn export_html_dashboard(&self, path: &Path) -> std::io::Result<()> {
        let summary = self.summarize();
        let summary_json = serde_json::to_string_pretty(&summary).unwrap_or_default();

        // Find max heatmap count for color scaling
        let mut max_heat = 1u64;
        for row in &self.heatmap {
            for &v in row {
                if v > max_heat {
                    max_heat = v;
                }
            }
        }

        // Build inline SVG heatmap (3px x 6px cells, runtime dims)
        let svg_w = self.dims.n_experts * 3;
        let svg_h = self.dims.n_routed_layers * 6;
        let mut svg_rects = String::new();
        for (li, row) in self.heatmap.iter().enumerate() {
            for (ei, &cnt) in row.iter().enumerate() {
                if cnt == 0 {
                    continue;
                }
                let intensity = ((cnt as f64 / max_heat as f64).sqrt() * 255.0) as u8;
                let r = intensity;
                let g = (255u8.saturating_sub(intensity / 2)) / 2;
                let b = 255u8.saturating_sub(intensity);
                svg_rects.push_str(&format!(
                    "<rect x=\"{}\" y=\"{}\" width=\"3\" height=\"6\" fill=\"rgb({},{},{})\"><title>L{} E{}: {}</title></rect>",
                    ei * 3,
                    li * 6,
                    r,
                    g,
                    b,
                    li + self.dims.first_routed_layer,
                    ei,
                    cnt
                ));
            }
        }

        let mut ledger_rows = String::new();
        for l in &summary.device_ledgers {
            ledger_rows.push_str(&format!(
                "<tr><td>GPU {}</td><td>{:.2} GiB</td><td>{:.2} GiB</td><td>{:.2} MiB</td><td>{:.2} MiB</td><td>{:.2} MiB</td><td>{:.2} / {:.2} GiB</td><td>{}</td></tr>\n",
                l.device_id,
                l.fixed_weights_bytes as f64 / 1073741824.0,
                l.expert_weights_bytes as f64 / 1073741824.0,
                l.kda_state_bytes as f64 / 1048576.0,
                l.dsa_kv_index_bytes as f64 / 1048576.0,
                l.staging_workspace_bytes as f64 / 1048576.0,
                l.reserved_bytes as f64 / 1073741824.0,
                l.total_hbm_bytes as f64 / 1073741824.0,
                l.physical_link_counters
            ));
        }

        let mut issue_rows = String::new();
        for t in &summary.top_issues {
            issue_rows.push_str(&format!(
                "<tr><td>#{}</td><td>L{}</td><td>GPU {}</td><td>{}</td><td>{:.3} {}</td><td>{}</td></tr>\n",
                t.rank, t.layer, t.device_id, t.reason, t.metric_value, t.metric_unit, t.attribution
            ));
        }

        let mut layer_rows = String::new();
        for a in &summary.layer_aggregates {
            layer_rows.push_str(&format!(
                "<tr><td>L{}</td><td>GPU {}</td><td>{}</td><td>{}</td><td>{:.2}%</td><td>{:.2} MiB</td><td>{:.3} ms</td><td>{:.3} ms</td><td>{:.3} ms</td></tr>\n",
                a.layer,
                a.device_id,
                a.logical_assignments,
                a.unique_expert_requests,
                a.hbm_byte_hit_rate * 100.0,
                a.h2d_completed_bytes as f64 / 1048576.0,
                a.compute_ns as f64 / 1e6,
                a.exposed_stall_ns as f64 / 1e6,
                a.unattributed_stall_ns as f64 / 1e6,
            ));
        }

        let html = format!(
r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>GLM-5.3-Flash Native SM80 — Memory &amp; Expert Profiler Dashboard</title>
<style>
  body {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0f1419; color: #e6edf3; margin: 24px; }}
  h1, h2 {{ color: #58a6ff; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin-bottom: 20px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; background: #1f6feb; color: #fff; font-size: 12px; }}
  .warn {{ background: #9e6a03; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid #30363d; padding: 6px 8px; text-align: left; }}
  th {{ color: #8b949e; }}
  pre {{ background: #0d1117; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 11px; }}
</style>
</head>
<body>
<h1>GLM-5.3-Flash Native SM80 — Memory &amp; Expert Profiler</h1>
<div class="card">
  <span class="badge">Level: {level:?}</span>
  <span class="badge warn">{qual}</span>
  <p><strong>Model:</strong> {model} | <strong>Workload:</strong> {workload} | <strong>Steps:</strong> {steps}</p>
  <p><strong>Logical assignments:</strong> {logical} | <strong>Unique expert requests:</strong> {unique} | <strong>HBM byte hit rate:</strong> {hit:.2}% | <strong>H2D completed:</strong> {h2d:.2} MiB | <strong>P2P/Stage transfer:</strong> {p2p:.2} MiB</p>
  <p><strong>Physical Link Counters:</strong> {phys}</p>
</div>

<div class="card">
  <h2>Per-Device HBM Memory Ledger (No Double Counting)</h2>
  <table>
    <thead><tr><th>Device</th><th>Fixed Weights</th><th>Routed Experts</th><th>KDA State</th><th>DSA KV/Idx</th><th>Workspace</th><th>Reserved / Total</th><th>Physical Links</th></tr></thead>
    <tbody>{ledger_rows}</tbody>
  </table>
</div>

<div class="card">
  <h2>{heat_layers} &times; {heat_experts} Routed Layer &times; Expert Activation Heatmap (Layers {heat_first}..{heat_last}; Dense &amp; Shared Excluded)</h2>
  <svg width="{svg_w}" height="{svg_h}" style="background:#0d1117; border:1px solid #30363d;">{svg_rects}</svg>
</div>

<div class="card">
  <h2>Top Triage Issues (Matches Ranked Layer View)</h2>
  <table>
    <thead><tr><th>Rank</th><th>Layer</th><th>Device</th><th>Issue</th><th>Metric</th><th>Attribution</th></tr></thead>
    <tbody>{issue_rows}</tbody>
  </table>
</div>

<div class="card">
  <h2>Ranked Per-Layer Detail</h2>
  <table>
    <thead><tr><th>Layer</th><th>Device</th><th>Assignments</th><th>Unique</th><th>HBM Byte Hit</th><th>H2D</th><th>Compute</th><th>Exposed Wait</th><th>Shared/Unknown Wait</th></tr></thead>
    <tbody>{layer_rows}</tbody>
  </table>
</div>

<div class="card">
  <h2>Raw Summary JSON</h2>
  <pre>{summary_json}</pre>
</div>
</body>
</html>
"#,
            level = summary.level,
            qual = summary.claim_qualification,
            model = summary.model_id,
            workload = summary.workload_id,
            steps = summary.total_steps,
            logical = summary.total_logical_assignments,
            unique = summary.total_unique_expert_requests,
            hit = summary.overall_hbm_byte_hit_rate * 100.0,
            h2d = summary.total_h2d_completed_bytes as f64 / 1048576.0,
            p2p = summary.total_p2p_completed_bytes as f64 / 1048576.0,
            phys = summary.physical_link_counters_status,
            heat_layers = self.dims.n_routed_layers,
            heat_experts = self.dims.n_experts,
            heat_first = self.dims.first_routed_layer,
            heat_last = self.dims.first_routed_layer + self.dims.n_routed_layers.saturating_sub(1),
            svg_w = svg_w,
            svg_h = svg_h,
            ledger_rows = ledger_rows,
            svg_rects = svg_rects,            issue_rows = issue_rows,
            layer_rows = layer_rows,
            summary_json = summary_json,
        );

        let mut f = File::create(path)?;
        f.write_all(html.as_bytes())
    }
}

/// Stage 5 Runbook Synthetic Fixture Verification (exact deterministic invariants):
/// 1 step/layer/owner, 2 tokens, top-2 -> [7, 9] and [7, 11];
/// three 4 KiB experts; 7 and 11 resident, 9 on host; no eviction.
/// Expect:
///   Cold pass: 4 assignments, 3 unique demands = 12 KiB, 8/12 KiB ready, exactly one 4 KiB H2D (e9).
///   Warm pass: 0 H2D, 12/12 KiB ready.
pub fn run_synthetic_fixture_gate() -> Result<serde_json::Value, String> {
    // GLM dims: routed layers 3..44, 288 experts (fixture uses layer 3, experts 7/9/11)
    let dims = ProfilerDims {
        first_routed_layer: 3,
        n_routed_layers: 42,
        n_experts: 288,
    };
    let mut prof = Profiler::new(ProfilerLevel::Trace, "synthetic-fixture", 1024, dims);
    prof.set_resident_experts(0, 3, [7usize, 11usize]);

    let assignments = [7usize, 9, 7, 11];
    let expert_bytes = 4096u64;

    // Cold pass (step 0)
    prof.record_moe_step(0, 3, 0, Phase::Decode, &assignments, expert_bytes, 1000, 500, 0, 0);
    let cold = prof.step_records[0].clone();

    if cold.logical_assignments != 4 {
        return Err(format!("cold logical_assignments={} want 4", cold.logical_assignments));
    }
    if cold.unique_expert_requests != 3 {
        return Err(format!("cold unique_expert_requests={} want 3", cold.unique_expert_requests));
    }
    if cold.unique_requested_bytes != 12288 {
        return Err(format!("cold unique_requested_bytes={} want 12288", cold.unique_requested_bytes));
    }
    if cold.hbm_ready_bytes != 8192 {
        return Err(format!("cold hbm_ready_bytes={} want 8192", cold.hbm_ready_bytes));
    }
    if cold.h2d_completed_bytes != 4096 {
        return Err(format!("cold h2d_completed_bytes={} want 4096", cold.h2d_completed_bytes));
    }

    // Warm pass (step 1) — expert 9 is now resident
    prof.record_moe_step(1, 3, 0, Phase::Decode, &assignments, expert_bytes, 1000, 0, 0, 2000);
    let warm = prof.step_records[1].clone();
    if warm.h2d_completed_bytes != 0 {
        return Err(format!("warm h2d_completed_bytes={} want 0", warm.h2d_completed_bytes));
    }
    if warm.hbm_ready_bytes != 12288 {
        return Err(format!("warm hbm_ready_bytes={} want 12288", warm.hbm_ready_bytes));
    }

    let summary = prof.summarize();
    // Verify physical-link disclaimer & triage consistency
    if !summary.physical_link_counters_status.contains("UNAVAILABLE") {
        return Err("missing UNAVAILABLE physical link disclaimer".to_string());
    }
    if summary.top_issues.is_empty() || summary.top_issues[0].layer != summary.layer_aggregates[0].layer {
        return Err("top_issues does not match ranked per-layer view".to_string());
    }

    Ok(serde_json::json!({
        "gate": "stage5_synthetic_profiler_fixture",
        "status": "PASS",
        "cold": {
            "logical_assignments": cold.logical_assignments,
            "unique_expert_requests": cold.unique_expert_requests,
            "unique_requested_bytes": cold.unique_requested_bytes,
            "hbm_ready_bytes": cold.hbm_ready_bytes,
            "h2d_completed_bytes": cold.h2d_completed_bytes,
        },
        "warm": {
            "hbm_ready_bytes": warm.hbm_ready_bytes,
            "h2d_completed_bytes": warm.h2d_completed_bytes,
        },
        "triage_matches_ranked_view": true,
        "physical_link_counters_status": summary.physical_link_counters_status,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stage5_synthetic_fixture() {
        let res = run_synthetic_fixture_gate().expect("synthetic fixture gate must pass");
        assert_eq!(res["status"], "PASS");
    }

    /// Profiler dims are RUNTIME: construct with non-GLM dims (40 routed layers,
    /// 256 experts, first routed layer 2) and verify heatmap shape + bounds.
    #[test]
    fn test_runtime_profiler_dims() {
        let dims = ProfilerDims {
            first_routed_layer: 2,
            n_routed_layers: 40,
            n_experts: 256,
        };
        let mut prof = Profiler::new(ProfilerLevel::Counters, "dims-test", 64, dims);
        assert_eq!(prof.heatmap.len(), 40);
        assert!(prof.heatmap.iter().all(|row| row.len() == 256));
        assert_eq!(prof.dims(), dims);

        // Layer 2 is routed here: expert 255 counts; expert 300 is out of bounds -> ignored.
        prof.record_moe_step(0, 2, 0, Phase::Decode, &[255usize, 300, 255], 16, 0, 0, 0, 0);
        assert_eq!(prof.heatmap[0][255], 2);
        assert_eq!(prof.step_records[0].logical_assignments, 3);

        // Layer below first_routed_layer -> no heatmap row touched.
        prof.record_moe_step(1, 0, 0, Phase::Decode, &[255], 16, 0, 0, 0, 0);
        assert_eq!(prof.heatmap[0][255], 2);

        // Layer at/after first+n -> no heatmap row touched (no panic).
        prof.record_moe_step(2, 42, 0, Phase::Decode, &[255], 16, 0, 0, 0, 0);
        assert_eq!(prof.heatmap[0][255], 2);
    }
}
