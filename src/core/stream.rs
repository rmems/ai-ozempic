//! Out-of-core streaming quantization engine
//!
//! 1. **Manifest pass** — scans safetensors shards or `.npy` files and records
//!    only `(path, name, shape, dtype, router?)` (no weight payloads).
//! 2. **Header pass** — writes **GOZ1** metadata + tensor table with placeholder
//!    offsets via [`PackStreamWriter::begin`](crate::core::weight_pack::PackStreamWriter::begin).
//! 3. **Data pass** — for each manifest row, memory-maps the source tensor,
//!    quantizes **one tensor at a time**, and streams bytes with
//!    [`PackStreamWriter::write_tensor_data`](crate::core::weight_pack::PackStreamWriter::write_tensor_data).
//!
//! **JAX / Flax** checkpoints are not read directly; export tensors to **`.npy`**
//! (or **safetensors**) first. Python **pickle** is not supported.

mod paths;
pub use paths::reject_manifest_collisions;

use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use half::f16;
use safetensors::SafeTensors;

use crate::{
    core::{
        manifest::{DissectManifest, embedded_grok1_baseline, load_manifest},
        npy::{MmapNpy, NpyDtype, npy_stem_to_tensor_name},
        precision::decide_for_tensor as precision_decide,
        quantizer::{convert_f32_to_f16_bytes, passthrough_f16, quantize_f16, quantize_f32},
        selection::{TensorClass, classify},
        weight_pack::{
            OZ1_VERSION, PackMetaValue, PackStreamWriter, PackTensorHeader, TENSOR_F16,
            TENSOR_TERNARY, TensorRowStats,
        },
    },
    error::{AiOzempicError, Result},
    types::{QuantizationConfig, QuantizationInputFormat, TensorPrecision},
};

// Grok-1 (JAX) architecture hints embedded in GOZ1 metadata — confirm against
// https://huggingface.co/xai-org/grok-1 `config.json` when updating.
const GROK1_CONTEXT_LENGTH: u32 = 8192;
const GROK1_EMBEDDING_LENGTH: u32 = 6144;
pub const GROK1_FEED_FORWARD_LENGTH: u32 = 32768;
const GROK1_ATTENTION_HEAD_COUNT: u32 = 48;
const GROK1_ATTENTION_HEAD_COUNT_KV: u32 = 8;
pub const GROK1_BLOCK_COUNT: u32 = 64;
/// MoE experts **per layer** (matches HF Grok-1 and [`crate::types::HybridConfig`] defaults).
pub const GROK1_EXPERT_COUNT: u32 = 8;

/// Append Grok-1 model shape hints into GOZ1 metadata (for your own loaders / JAX tooling).
pub fn append_grok1_arch_metadata(meta: &mut BTreeMap<String, PackMetaValue>) {
    meta.insert(
        "grok1.architecture".into(),
        PackMetaValue::Str("grok-1".into()),
    );
    meta.insert(
        "grok1.context_length".into(),
        PackMetaValue::U32(GROK1_CONTEXT_LENGTH),
    );
    meta.insert(
        "grok1.embedding_length".into(),
        PackMetaValue::U32(GROK1_EMBEDDING_LENGTH),
    );
    meta.insert(
        "grok1.feed_forward_length".into(),
        PackMetaValue::U32(GROK1_FEED_FORWARD_LENGTH),
    );
    meta.insert(
        "grok1.attention.head_count".into(),
        PackMetaValue::U32(GROK1_ATTENTION_HEAD_COUNT),
    );
    meta.insert(
        "grok1.attention.head_count_kv".into(),
        PackMetaValue::U32(GROK1_ATTENTION_HEAD_COUNT_KV),
    );
    meta.insert(
        "grok1.block_count".into(),
        PackMetaValue::U32(GROK1_BLOCK_COUNT),
    );
    meta.insert(
        "grok1.expert_count".into(),
        PackMetaValue::U32(GROK1_EXPERT_COUNT),
    );
}

// ---------------------------------------------------------------------------
// Manifest resolution & deprecation warning
// ---------------------------------------------------------------------------

/// Environment variable consulted when [`QuantizationConfig::manifest_path`]
/// is `None`.
pub const MANIFEST_ENV_VAR: &str = "AI_OZEMPIC_MANIFEST";

/// First nonempty manifest path, preferring `AI_OZEMPIC_MANIFEST`
/// over the legacy `GROK_OZEMPIC_MANIFEST`.
///
/// Under `cfg(test)`, unit tests inject a path (or force unset) via
/// `test_manifest_env` so they never call process-wide `set_var` /
/// `remove_var` (unsafe on Unix when other threads may read the env).
pub fn manifest_env_path() -> Option<PathBuf> {
    manifest_env_paths().next()
}

/// Nonempty native paths from both manifest environment variables, in precedence order.
pub fn manifest_env_paths() -> impl Iterator<Item = PathBuf> {
    let configured = [MANIFEST_ENV_VAR, "GROK_OZEMPIC_MANIFEST"].map(|key| {
        std::env::var_os(key)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });
    #[cfg(test)]
    let configured = match test_manifest_env::current() {
        Some(path) => [path, None],
        None => configured,
    };
    configured.into_iter().flatten()
}

/// Resolve the xai-dissect manifest that governs this `run_quantization`
/// call.
///
/// Precedence (first hit wins, errors bubble; no silent fallthrough):
///
/// 1. [`QuantizationConfig::manifest_path`] (explicit caller override).
/// 2. `AI_OZEMPIC_MANIFEST`, then the legacy `GROK_OZEMPIC_MANIFEST` environment variable.
/// 3. Embedded Grok-1 baseline via [`embedded_grok1_baseline`], but
///    **only** when [`QuantizationConfig::use_embedded_baseline`] is
///    `true`. This is opt-in so upgrading from phase 1 does not
///    silently apply a Grok-1 manifest to non-Grok-1 exports.
/// 4. `None` — selection falls back to the legacy heuristic in
///    [`crate::core::selection::classify`].
fn resolve_manifest(config: &QuantizationConfig) -> Result<Option<DissectManifest>> {
    if let Some(path) = &config.manifest_path {
        return Ok(Some(load_manifest(path)?));
    }
    if let Some(env_path) = manifest_env_path() {
        return Ok(Some(load_manifest(&env_path)?));
    }
    if config.use_embedded_baseline {
        // Embedded baseline: clone once so callers own a DissectManifest.
        // The OnceLock inside manifest.rs keeps the parse one-shot.
        return Ok(Some(embedded_grok1_baseline()?.clone()));
    }
    Ok(None)
}

/// Test-only injection for [`manifest_env_path`] — thread-local so parallel
/// tests do not race and so no process `set_var` is required.
#[cfg(test)]
mod test_manifest_env {
    use std::cell::RefCell;
    use std::path::PathBuf;

    thread_local! {
        /// `None` = use real process env.
        /// `Some(None)` = force unset.
        /// `Some(Some(path))` = force this path.
        static OVERRIDE: RefCell<Option<Option<PathBuf>>> = const { RefCell::new(None) };
    }

    pub(super) fn current() -> Option<Option<PathBuf>> {
        OVERRIDE.with(|c| c.borrow().clone())
    }

    /// Restores the previous override on drop (including panic unwind).
    pub(super) struct Guard {
        prev: Option<Option<PathBuf>>,
    }

    impl Guard {
        pub(super) fn set(path: impl Into<PathBuf>) -> Self {
            let path = path.into();
            let prev = OVERRIDE.with(|c| c.borrow().clone());
            OVERRIDE.with(|c| *c.borrow_mut() = Some(Some(path)));
            Self { prev }
        }

        pub(super) fn unset() -> Self {
            let prev = OVERRIDE.with(|c| c.borrow().clone());
            OVERRIDE.with(|c| *c.borrow_mut() = Some(None));
            Self { prev }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            let prev = self.prev.take();
            // `prev` was `Option<Option<PathBuf>>` stored as the cell value;
            // restore it even when it was `None` (no override).
            OVERRIDE.with(|c| *c.borrow_mut() = prev);
        }
    }
}

/// Return `true` if a deprecation warning about `router_patterns`
/// alongside a manifest should be emitted.
///
/// Exposed (crate-private) so tests can assert the condition without
/// capturing stderr.
pub(crate) fn should_warn_router_patterns_deprecated(
    manifest: Option<&DissectManifest>,
    config: &QuantizationConfig,
) -> bool {
    manifest.is_some() && !config.router_patterns.is_empty()
}

fn maybe_warn_router_patterns_deprecated(
    manifest: Option<&DissectManifest>,
    config: &QuantizationConfig,
) {
    if should_warn_router_patterns_deprecated(manifest, config) {
        eprintln!(
            "ai-ozempic: router_patterns is set alongside an xai-dissect manifest; \
             the manifest wins and router_patterns is ignored (deprecated)."
        );
    }
}

// ---------------------------------------------------------------------------
// Source dtype (safetensors + npy)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceDtype {
    F32,
    F16,
    BF16,
    Other,
}

fn parse_safetensors_dtype(dt: safetensors::Dtype) -> SourceDtype {
    match dt {
        safetensors::Dtype::F32 => SourceDtype::F32,
        safetensors::Dtype::F16 => SourceDtype::F16,
        safetensors::Dtype::BF16 => SourceDtype::BF16,
        _ => SourceDtype::Other,
    }
}

fn npy_dtype_to_source(dt: NpyDtype) -> SourceDtype {
    match dt {
        NpyDtype::F32 => SourceDtype::F32,
        NpyDtype::F16 => SourceDtype::F16,
        NpyDtype::BF16 => SourceDtype::BF16,
        NpyDtype::Other => SourceDtype::Other,
    }
}

// ---------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ManifestEntry {
    dtype: SourceDtype,
    source_path: PathBuf,
    tensor_name: String,
    shape: Vec<u64>,
    precision: TensorPrecision,
    gif_threshold: f32,
}

impl ManifestEntry {
    fn check_source(&self, dtype: SourceDtype, shape: &[usize]) -> Result<()> {
        if dtype != self.dtype
            || !shape
                .iter()
                .map(|&d| d as u64)
                .eq(self.shape.iter().copied())
        {
            return Err(AiOzempicError::InvalidConfig(format!(
                "tensor {} changed dtype or shape between the manifest and data passes",
                self.tensor_name
            )));
        }
        Ok(())
    }

    /// True when this tensor is emitted as FP16 bytes in the GOZ1
    /// tensor table (i.e. tagged `TENSOR_F16`).
    ///
    /// In GOZ1 v1 both [`TensorPrecision::Fp16`] and
    /// [`TensorPrecision::Preserve`] share the FP16-at-rest encoding
    /// (see the `TensorPrecision::Preserve` doc for rationale). The
    /// two tiers remain semantically distinct upstream of this point.
    fn emits_fp16_bytes(&self) -> bool {
        matches!(
            self.precision,
            TensorPrecision::Fp16 | TensorPrecision::Preserve
        )
    }
}

/// Diagnostic statistics emitted after processing each shard / source file.
#[derive(Debug, Default)]
pub struct ShardStats {
    pub shard_path: PathBuf,
    pub tensors_ternary: usize,
    pub tensors_fp16: usize,
    pub tensors_skipped: usize,
    pub avg_sparsity: f32,
}

/// Run the full out-of-core quantization pipeline described by the config.
///
/// Keep input files stable until the run finishes. Both passes read file-backed
/// memory, and truncating a mapped shard can interrupt the process.
pub fn run_quantization(config: &QuantizationConfig) -> Result<Vec<ShardStats>> {
    let output = Path::new(&config.output_path);
    reject_manifest_collisions(output, config.manifest_path.as_deref())?;
    let dissect_manifest = resolve_manifest(config)?;
    maybe_warn_router_patterns_deprecated(dissect_manifest.as_ref(), config);

    let weights = collect_weights(Path::new(&config.input_dir))?;
    paths::reject_input_weight_collisions(&weights, output)?;
    let extension = match config.input_format {
        QuantizationInputFormat::Safetensors => "safetensors",
        QuantizationInputFormat::NpyDir => "npy",
    };
    let selected: Vec<_> = weights
        .iter()
        .filter(|path| path.extension().is_some_and(|ext| ext == extension))
        .cloned()
        .collect();
    if selected.is_empty() {
        return Err(AiOzempicError::InvalidConfig(format!(
            "no .{extension} files found in '{}'",
            config.input_dir
        )));
    }
    let manifest = match config.input_format {
        QuantizationInputFormat::Safetensors => {
            build_manifest_safetensors(&selected, dissect_manifest.as_ref(), config)?
        }
        QuantizationInputFormat::NpyDir => {
            build_manifest_npy(&selected, dissect_manifest.as_ref(), config)?
        }
    };

    if manifest.is_empty() {
        return Err(AiOzempicError::InvalidConfig(
            "no quantizable tensors found (all skipped as unsupported dtype?)".into(),
        ));
    }

    let headers: Vec<PackTensorHeader> = manifest
        .iter()
        .map(|e| PackTensorHeader {
            name: e.tensor_name.clone(),
            shape: e.shape.clone(),
            // GOZ1 v1: Fp16 and Preserve share the TENSOR_F16 encoding
            // by design (see TensorPrecision::Preserve). The semantic
            // distinction lives in the manifest / classifier, not in
            // the tensor table.
            tensor_type: if e.emits_fp16_bytes() {
                TENSOR_F16
            } else {
                TENSOR_TERNARY
            },
        })
        .collect();

    let mut metadata: BTreeMap<String, PackMetaValue> = BTreeMap::new();
    metadata.insert(
        "oz.name".into(),
        PackMetaValue::Str(env!("CARGO_PKG_NAME").into()),
    );
    // Provenance twin of the binary OZ1_VERSION. Both move to 3 together: the
    // binary field gates the layout, this one records it for anything reading
    // metadata only (GH #65).
    metadata.insert(
        "oz.quantization_version".into(),
        PackMetaValue::U32(OZ1_VERSION),
    );
    // The baseline gif_threshold: `defaults.gif_threshold` when the manifest sets
    // one, else the CLI config. This is a *baseline*, not what was applied.
    //
    // The original comment here claimed it "reflects what was actually applied …
    // the pipeline-level default that governs the majority of tensors". Both
    // halves can be false: per-tensor `ternary_candidates[].gif_threshold`
    // outranks defaults (see precision::resolve_threshold), and a tier-aware
    // manifest can override *every* ternary tensor, so this key may describe no
    // tensor in the pack at all. That is the #58 trap, and #66's fix is the
    // per-tensor threshold now in each v3 tensor row.
    //
    // The key is retained for backwards compatibility, with a companion key
    // naming where authority actually lives so a reader does not have to know
    // this history to avoid the trap.
    let baseline_gif_threshold = dissect_manifest
        .as_ref()
        .and_then(|m| m.defaults.gif_threshold)
        .unwrap_or(config.gif_threshold);
    metadata.insert(
        "oz.gif_threshold".into(),
        PackMetaValue::Str(baseline_gif_threshold.to_string()),
    );
    metadata.insert(
        "oz.gif_threshold_authority".into(),
        PackMetaValue::Str("tensor_row".into()),
    );
    metadata.insert(
        "oz.gif_threshold_scope".into(),
        PackMetaValue::Str("baseline_only_not_applied".into()),
    );
    // Provenance marker for the SAAQ τ source: when a saaq-tau-map was
    // supplied, per-tensor gif_threshold values may come from it (precedence
    // 2 — see core::saaq). The applied values remain in the v3 tensor rows;
    // this key just records that the source was active.
    if let Some(map) = &config.saaq_tau_map {
        metadata.insert(
            "oz.saaq_tau_entries".into(),
            PackMetaValue::U32(map.entries.len() as u32),
        );
    }
    append_grok1_arch_metadata(&mut metadata);

    let out_file =
        paths::open_output(output, config.manifest_path.as_deref(), &weights, extension)?;
    let mut out_writer = BufWriter::new(out_file);

    let mut stream = PackStreamWriter::begin(&mut out_writer, &metadata, &headers)?;

    let mut all_stats: Vec<ShardStats> = Vec::new();
    let mut current_path: Option<PathBuf> = None;
    let mut mapping;
    let mut current_shard = None;
    let mut shard_stats = ShardStats::default();
    let mut sparsity_sum = 0.0f32;
    let mut sparsity_n = 0usize;

    for entry in &manifest {
        if current_path.as_ref() != Some(&entry.source_path) {
            if current_path.is_some() {
                if sparsity_n > 0 {
                    shard_stats.avg_sparsity = sparsity_sum / sparsity_n as f32;
                }
                all_stats.push(shard_stats);
                sparsity_sum = 0.0;
                sparsity_n = 0;
            }
            shard_stats = ShardStats {
                shard_path: entry.source_path.clone(),
                ..Default::default()
            };
            current_path = Some(entry.source_path.clone());
            if config.input_format == QuantizationInputFormat::Safetensors {
                mapping = super::map_input(&entry.source_path)?;
                current_shard = Some(SafeTensors::deserialize(&mapping)?);
            }
        }

        let payload = match &current_shard {
            Some(shard) => quantize_safetensors_entry(entry, shard)?,
            None => quantize_npy_entry(entry)?,
        };
        if entry.emits_fp16_bytes() {
            shard_stats.tensors_fp16 += 1;
        } else {
            shard_stats.tensors_ternary += 1;
            if let Some(sp) = payload.ternary_sparsity {
                sparsity_sum += sp;
                sparsity_n += 1;
            }
        }
        stream.write_tensor_data(&payload.bytes, payload.stats)?;
    }
    if current_path.is_some() {
        if sparsity_n > 0 {
            shard_stats.avg_sparsity = sparsity_sum / sparsity_n as f32;
        }
        all_stats.push(shard_stats);
    }

    stream.finalize()?;
    out_writer.flush().map_err(AiOzempicError::Io)?;

    Ok(all_stats)
}

/// One tensor's encoded payload plus what the pack header needs to record.
///
/// A named struct rather than a tuple because the two `f32`-ish members mean
/// very different things and are easy to transpose at a call site: `sparsity`
/// is a diagnostic, while `scale` is load-bearing — it is the only thing that
/// makes a ternary payload reconstructible (GH #65).
struct QuantizedPayload {
    bytes: Vec<u8>,
    /// `None` for fp16 tensors, which are not ternary-quantized.
    ternary_sparsity: Option<f32>,
    /// Row values the pack header records: `α*` plus the applied thresholds
    /// (GH #65, #66). Identity/zero for fp16.
    stats: TensorRowStats,
}

fn quantize_safetensors_entry(
    entry: &ManifestEntry,
    shard: &SafeTensors<'_>,
) -> Result<QuantizedPayload> {
    let view = shard.tensor(&entry.tensor_name)?;
    let dtype = parse_safetensors_dtype(view.dtype());
    entry.check_source(dtype, view.shape())?;
    quantize_raw(dtype, view.data(), entry)
}

fn quantize_npy_entry(entry: &ManifestEntry) -> Result<QuantizedPayload> {
    let npy = MmapNpy::map_path(&entry.source_path)?;
    let dtype = npy_dtype_to_source(npy.dtype());
    if dtype == SourceDtype::Other {
        return Err(AiOzempicError::InvalidConfig(format!(
            "npy {} has unsupported descr",
            entry.source_path.display()
        )));
    }
    entry.check_source(dtype, npy.shape())?;
    quantize_raw(dtype, npy.data(), entry)
}

/// Turn one tensor's raw source bytes into its GOZ1 payload.
///
/// Format-independent by construction: everything past "give me the bytes and
/// their dtype" was byte-identical between the safetensors and npy paths, and
/// keeping two copies is how the GH #40 fail-closed guard ended up tested on
/// only one of them (GH #103). The callers keep exactly what genuinely differs
/// — how the source is opened, how its dtype is read, and their distinct
/// unsupported-dtype messages, which are user-visible and not interchangeable.
///
/// `dtype` must not be [`SourceDtype::Other`]; callers reject that first so
/// they can name the offending file in the format's own vocabulary.
fn quantize_raw(dtype: SourceDtype, raw: &[u8], entry: &ManifestEntry) -> Result<QuantizedPayload> {
    debug_assert_ne!(
        dtype,
        SourceDtype::Other,
        "callers must reject Other before calling quantize_raw"
    );

    if entry.emits_fp16_bytes() {
        return Ok(QuantizedPayload {
            bytes: encode_fp16_bytes(dtype, raw)?,
            ternary_sparsity: None,
            stats: TensorRowStats::fp16(),
        });
    }

    let qt = match dtype {
        SourceDtype::F32 => quantize_f32(&float_values(raw), entry.gif_threshold),
        SourceDtype::F16 => {
            let f16_slice = float_values::<f16>(raw);
            quantize_f16(&f16_slice, entry.gif_threshold)
        }
        SourceDtype::BF16 => {
            let f32_vals = bf16_bytes_to_f32(raw);
            quantize_f32(&f32_vals, entry.gif_threshold)
        }
        SourceDtype::Other => unreachable!("rejected by the caller"),
    };
    Ok(QuantizedPayload {
        bytes: qt.packed,
        ternary_sparsity: Some(qt.sparsity),
        // The applied multiplier comes back from the quantizer rather than
        // being re-read from `entry`, so the row records what the gate
        // actually used.
        stats: TensorRowStats::ternary(qt.scale, qt.gif_threshold, qt.threshold),
    })
}

/// Encode raw source bytes as FP16 for tensors that emit through the
/// GOZ1 `TENSOR_F16` slot (both `TensorPrecision::Fp16` and
/// `TensorPrecision::Preserve` route here in GOZ1 v1).
fn encode_fp16_bytes(dtype: SourceDtype, raw: &[u8]) -> Result<Vec<u8>> {
    let b = match dtype {
        SourceDtype::F16 => {
            let f16_slice = float_values::<f16>(raw);
            passthrough_f16(&f16_slice)
        }
        SourceDtype::F32 => {
            let f32_slice = float_values::<f32>(raw);
            convert_f32_to_f16_bytes(&f32_slice)
        }
        SourceDtype::BF16 => {
            let f32_vals = bf16_bytes_to_f32(raw);
            convert_f32_to_f16_bytes(&f32_vals)
        }
        SourceDtype::Other => unreachable!(),
    };
    Ok(b)
}

fn classify_and_decide(
    name: &str,
    dissect_manifest: Option<&DissectManifest>,
    config: &QuantizationConfig,
) -> Result<(TensorClass, TensorPrecision, f32)> {
    // selection.rs is the single source of truth for classification.
    // When a manifest is supplied, router_patterns is ignored (the
    // deprecation warning above already informed the caller).
    let legacy_patterns: &[String] = if dissect_manifest.is_some() {
        &[]
    } else {
        &config.router_patterns
    };
    let class = classify(name, dissect_manifest, legacy_patterns);
    // V2 and other non-V1 conventions are fail-closed: they are authored for
    // full explicit coverage, so a Default classification means the input name
    // does not follow the declared convention (or a rule is missing).
    // Falling through to defaults here is how routers/norms would get
    // silently ternary-quantized — hard-error instead (GH #40 / RM-191,
    // GH #32 / RM-65).
    if matches!(class, TensorClass::Default)
        && dissect_manifest.is_some_and(|m| m.unmatched_tensors_fail_closed())
    {
        return Err(AiOzempicError::ManifestV2UnmatchedTensor { name: name.into() });
    }
    let (precision, gif_threshold) = precision_decide(name, &class, dissect_manifest, config)?;
    Ok((class, precision, gif_threshold))
}

fn build_manifest_safetensors(
    shards: &[PathBuf],
    dissect_manifest: Option<&DissectManifest>,
    config: &QuantizationConfig,
) -> Result<Vec<ManifestEntry>> {
    let mut v = Vec::new();
    for shard in shards {
        let mapping = super::map_input(shard)?;
        let tensors = SafeTensors::deserialize(&mapping)?;
        // The tensor table uses a randomized hash map. Keep GOZ1 order stable.
        let mut named = tensors.tensors();
        named.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for (name, view) in named {
            let dtype = parse_safetensors_dtype(view.dtype());
            let shape = view.shape().iter().map(|&d| d as u64).collect();
            push_classified_entry(&mut v, shard, name, dtype, shape, dissect_manifest, config)?;
        }
    }
    Ok(v)
}

fn build_manifest_npy(
    paths: &[PathBuf],
    dissect_manifest: Option<&DissectManifest>,
    config: &QuantizationConfig,
) -> Result<Vec<ManifestEntry>> {
    let mut v = Vec::new();
    for path in paths {
        let npy = MmapNpy::map_path(path)?;
        let dtype = npy_dtype_to_source(npy.dtype());
        let stem = path.file_stem().and_then(|s| s.to_str()).ok_or_else(|| {
            AiOzempicError::InvalidConfig(format!("bad npy filename: {}", path.display()))
        })?;
        let tensor_name = npy_stem_to_tensor_name(stem);
        let shape: Vec<u64> = npy.shape().iter().map(|&d| d as u64).collect();
        push_classified_entry(
            &mut v,
            path,
            tensor_name,
            dtype,
            shape,
            dissect_manifest,
            config,
        )?;
    }
    Ok(v)
}

/// Classify one source tensor and append its [`ManifestEntry`], or skip it.
///
/// This is the single place the GH #40 / RM-191 fail-closed rule is applied to
/// a discovered tensor. It used to be copy-pasted once per input format, which
/// is exactly how the safetensors copy ended up exercised by nothing until
/// GH #103 — the raise in `classify_and_decide` was shared, but the call that
/// reaches it for unsupported dtypes was not.
///
/// Unsupported (`SourceDtype::Other`) tensors are skipped by the float stream:
/// i8/Other from the xai-dissect inventory are covered by the structural
/// manifest for alignment only (see `grok1_inventory.rs` NOTE and
/// `structural-manifest.json` `_i8_streaming_note`) and enter through the
/// artifact wrapping path, not here. Under a fail-closed (non-V1) manifest
/// their names are still classified **before** that skip, so a legacy or
/// misspelled stem cannot silently disappear past fail-closed.
///
/// Note this rejects on *misclassification*, never on *absence*: a tensor that
/// is simply missing from the input produces no name to match. Completeness is
/// enforced separately — see `.claude/rules/goz1-pipeline.md`.
fn push_classified_entry(
    out: &mut Vec<ManifestEntry>,
    source_path: &Path,
    tensor_name: String,
    dtype: SourceDtype,
    shape: Vec<u64>,
    dissect_manifest: Option<&DissectManifest>,
    config: &QuantizationConfig,
) -> Result<()> {
    if dtype == SourceDtype::Other {
        if dissect_manifest.is_some_and(|m| m.unmatched_tensors_fail_closed()) {
            let _ = classify_and_decide(&tensor_name, dissect_manifest, config)?;
        }
        return Ok(());
    }
    let (_class, precision, gif_threshold) =
        classify_and_decide(&tensor_name, dissect_manifest, config)?;
    out.push(ManifestEntry {
        dtype,
        source_path: source_path.to_path_buf(),
        tensor_name,
        shape,
        precision,
        gif_threshold,
    });
    Ok(())
}

fn collect_weights(dir: &Path) -> Result<Vec<PathBuf>> {
    collect_weight_paths(fs::read_dir(dir)?.map(|entry| entry.map(|file| file.path())))
}

fn collect_weight_paths(
    entries: impl Iterator<Item = std::io::Result<PathBuf>>,
) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry?;
        // Protect backups with mixed-case extensions too. Shard selection
        // remains case-sensitive so these never change the packed model.
        if path.extension().is_some_and(|ext| {
            ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("npy")
        }) {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

/// Borrow aligned, native-endian weights. Unaligned Safetensors payloads
/// need an owned buffer because a typed slice must satisfy its alignment.
fn float_values<T: bytemuck::Pod>(raw: &[u8]) -> std::borrow::Cow<'_, [T]> {
    assert_eq!(raw.len() % std::mem::size_of::<T>(), 0, "incomplete float");
    match bytemuck::try_cast_slice(raw) {
        Ok(values) => std::borrow::Cow::Borrowed(values),
        Err(_) => std::borrow::Cow::Owned(bytemuck::pod_collect_to_vec(raw)),
    }
}

fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 2, 0, "bf16 data length must be a multiple of 2");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| {
            let bf16_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            let f32_bits = (bf16_bits as u32) << 16;
            f32::from_bits(f32_bits)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Router-classification tests moved to src/core/selection.rs; this
    // file no longer owns classification logic.

    // ---------- test helpers ----------
    //
    // Minimal FP32 `.npy` writer sufficient for round-tripping through
    // `run_quantization`. Mirrors the header format exercised by
    // `core::npy::tests::parse_simple_v1_header`.
    fn write_npy_f32(path: &std::path::Path, shape: &[usize], data: &[f32]) {
        use std::io::Write as _;
        let expected: usize = shape.iter().product();
        assert_eq!(expected, data.len(), "data length must match shape");
        let shape_str = if shape.is_empty() {
            "()".to_string()
        } else if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            let inner = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!("({inner})")
        };
        let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
        let magic = b"\x93NUMPY";
        let preamble_len = magic.len() + 1 /* major */ + 1 /* minor */ + 2 /* hlen */;
        // Pad the header string with spaces so (preamble + hlen) is a
        // multiple of 64, then terminate with `\n` inside the padded
        // region (NumPy convention). Our parser only requires 64-byte
        // alignment, so plain space-padding is fine here.
        let raw_header_len = dict.len();
        let total_unpadded = preamble_len + raw_header_len;
        let pad = (64 - (total_unpadded % 64)) % 64;
        let header_len = raw_header_len + pad;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(magic);
        bytes.push(1); // major
        bytes.push(0); // minor
        bytes.extend_from_slice(&(header_len as u16).to_le_bytes());
        bytes.extend_from_slice(dict.as_bytes());
        bytes.extend(std::iter::repeat_n(b' ', pad));
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&bytes).unwrap();
    }

    /// Minimal i8 `.npy` (descr `<i1`) so `SourceDtype::Other` is exercised
    /// without needing safetensors fixtures.
    fn write_npy_i8(path: &std::path::Path, shape: &[usize], data: &[i8]) {
        use std::io::Write as _;
        let expected: usize = shape.iter().product();
        assert_eq!(expected, data.len(), "data length must match shape");
        let shape_str = if shape.is_empty() {
            "()".to_string()
        } else if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            let inner = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!("({inner})")
        };
        let dict = format!("{{'descr': '<i1', 'fortran_order': False, 'shape': {shape_str}, }}");
        let magic = b"\x93NUMPY";
        let preamble_len = magic.len() + 1 + 1 + 2;
        let raw_header_len = dict.len();
        let total_unpadded = preamble_len + raw_header_len;
        let pad = (64 - (total_unpadded % 64)) % 64;
        let header_len = raw_header_len + pad;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(magic);
        bytes.push(1);
        bytes.push(0);
        bytes.extend_from_slice(&(header_len as u16).to_le_bytes());
        bytes.extend_from_slice(dict.as_bytes());
        bytes.extend(std::iter::repeat_n(b' ', pad));
        bytes.extend(data.iter().map(|&v| v as u8));
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&bytes).unwrap();
    }

    /// Write a shard with the upstream serializer for the streaming tests.
    /// Unlike `.npy` (one tensor per file), a shard holds many tensors and the
    /// names live inside the file — the filename only has to end in
    /// `.safetensors` so `collect_weights` picks it up.
    fn write_safetensors_raw(
        path: &std::path::Path,
        tensors: &[(&str, safetensors::Dtype, &[usize], &[u8])],
    ) {
        use safetensors::tensor::TensorView;
        let views: Vec<(&str, TensorView<'_>)> = tensors
            .iter()
            .map(|&(name, dtype, shape, data)| {
                let view = TensorView::new(dtype, shape.to_vec(), data)
                    .expect("safetensors fixture: data length must match dtype x shape");
                (name, view)
            })
            .collect();
        let bytes = safetensors::serialize(views, None).expect("serialize safetensors fixture");
        std::fs::write(path, bytes).expect("write safetensors fixture");
    }

    /// F32 shard: `&[(tensor_name, shape, data)]`.
    fn write_safetensors_f32(path: &std::path::Path, tensors: &[(&str, &[usize], &[f32])]) {
        let payloads: Vec<Vec<u8>> = tensors
            .iter()
            .map(|(_, shape, data)| {
                let expected: usize = shape.iter().product();
                assert_eq!(expected, data.len(), "data length must match shape");
                data.iter().flat_map(|v| v.to_le_bytes()).collect()
            })
            .collect();
        let rows: Vec<(&str, safetensors::Dtype, &[usize], &[u8])> = tensors
            .iter()
            .zip(&payloads)
            .map(|((name, shape, _), bytes)| {
                (*name, safetensors::Dtype::F32, *shape, bytes.as_slice())
            })
            .collect();
        write_safetensors_raw(path, &rows);
    }

    /// I8 shard — `parse_safetensors_dtype` maps I8 to [`SourceDtype::Other`],
    /// which is the branch that exercises the V2 pre-skip classification at
    /// `build_manifest_safetensors`. The safetensors counterpart of
    /// [`write_npy_i8`].
    fn write_safetensors_i8(path: &std::path::Path, tensors: &[(&str, &[usize], &[i8])]) {
        let payloads: Vec<Vec<u8>> = tensors
            .iter()
            .map(|(_, shape, data)| {
                let expected: usize = shape.iter().product();
                assert_eq!(expected, data.len(), "data length must match shape");
                data.iter().map(|v| *v as u8).collect()
            })
            .collect();
        let rows: Vec<(&str, safetensors::Dtype, &[usize], &[u8])> = tensors
            .iter()
            .zip(&payloads)
            .map(|((name, shape, _), bytes)| {
                (*name, safetensors::Dtype::I8, *shape, bytes.as_slice())
            })
            .collect();
        write_safetensors_raw(path, &rows);
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        tempfile::Builder::new()
            .prefix(tag)
            .tempdir()
            .expect("temporary stream test directory")
            .keep()
    }

    /// Write the phase-2 parity fixture. Names chosen so the legacy
    /// heuristic and the in-tree Grok-1 baseline manifest agree on the
    /// precision of every tensor:
    ///
    /// - `blk.0.moe_gate.weight`      legacy: 'gate'/'moe_gate' substring →
    ///   FP16. Baseline: preserve list → FP16-at-rest (GOZ1 v1).
    /// - `blk.0.expert_router.weight` legacy: 'expert_router' → FP16.
    ///   Baseline: preserve → FP16-at-rest (GOZ1 v1).
    /// - `blk.0.attn_router.weight`   legacy: 'router' → FP16. Baseline:
    ///   fp16 list → FP16.
    /// - `blk.0.ffn_up.weight`        legacy: no match → ternary.
    ///   Baseline: defaults → ternary_snn.
    fn write_parity_fixture(dir: &std::path::Path) {
        // 2x2 tensors are enough to exercise ternary pack alignment.
        let moe_gate = [0.1f32, -0.2, 0.3, -0.4];
        let expert_router = [1.0f32, -1.0, 0.5, -0.5];
        let attn_router = [0.05f32, 0.9, -0.05, -0.9];
        let ffn_up = [0.3f32, -0.3, 0.01, -0.01];
        write_npy_f32(
            &dir.join("blk__0__moe_gate__weight.npy"),
            &[2, 2],
            &moe_gate,
        );
        write_npy_f32(
            &dir.join("blk__0__expert_router__weight.npy"),
            &[2, 2],
            &expert_router,
        );
        write_npy_f32(
            &dir.join("blk__0__attn_router__weight.npy"),
            &[2, 2],
            &attn_router,
        );
        write_npy_f32(&dir.join("blk__0__ffn_up__weight.npy"), &[2, 2], &ffn_up);
    }

    fn base_config(dir: &std::path::Path, out: &std::path::Path) -> QuantizationConfig {
        // gif_threshold must match the baseline manifest's
        // defaults.gif_threshold (0.05) for parity. The embedded
        // baseline's default overrides the config value per
        // precision::decide, so matching the two makes the two code
        // paths produce identical thresholds on ternary tensors.
        QuantizationConfig {
            input_dir: dir.to_string_lossy().into_owned(),
            output_path: out.to_string_lossy().into_owned(),
            gif_threshold: 0.05,
            input_format: QuantizationInputFormat::NpyDir,
            ..Default::default()
        }
    }

    fn goz1_bytes(p: &std::path::Path) -> Vec<u8> {
        std::fs::read(p).expect("failed to read GOZ1 output")
    }

    // ---------- tests ----------

    #[test]
    fn deprecation_warning_fires_when_both_present() {
        use crate::core::manifest::{
            DissectManifest, MANIFEST_NAME_CONVENTION_V1, MANIFEST_SCHEMA_VERSION,
            ManifestDefaults, ManifestModel,
        };
        let manifest = DissectManifest {
            schema: "xai-dissect.manifest".into(),
            schema_version: MANIFEST_SCHEMA_VERSION,
            model: ManifestModel {
                family: "grok-1".into(),
                source: "".into(),
                tensor_name_convention: MANIFEST_NAME_CONVENTION_V1.into(),
            },
            produced_by: None,
            defaults: ManifestDefaults::default(),
            preserve: vec![],
            fp16: vec![],
            ternary_candidates: vec![],
            blocks: vec![],
        };

        let config_with_patterns = QuantizationConfig {
            router_patterns: vec!["legacy_router".into()],
            ..Default::default()
        };
        assert!(should_warn_router_patterns_deprecated(
            Some(&manifest),
            &config_with_patterns,
        ));

        let config_empty = QuantizationConfig::default();
        assert!(!should_warn_router_patterns_deprecated(
            Some(&manifest),
            &config_empty,
        ));

        assert!(!should_warn_router_patterns_deprecated(
            None,
            &config_with_patterns,
        ));
    }

    #[test]
    fn bf16_bytes_to_f32_one() {
        let raw = [0x80u8, 0x3F];
        let result = bf16_bytes_to_f32(&raw);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], 1.0f32);
    }

    #[test]
    fn bf16_bytes_to_f32_zero() {
        let raw = [0x00u8, 0x00];
        let result = bf16_bytes_to_f32(&raw);
        assert_eq!(result[0], 0.0f32);
    }

    #[test]
    fn safetensors_preflight_allows_unrecognized_output_extensions() {
        let _env = test_manifest_env::Guard::unset();
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("input.safetensors");
        write_safetensors_f32(&shard, &[("weights", &[2], &[1., -1.])]);
        let output = dir.path().join("overwrite.bin");
        fs::write(&output, b"old output").unwrap();
        run_quantization(&safetensors_config(dir.path(), &output)).unwrap();
        crate::verify_pack_file(&output).unwrap();
        let saved = fs::read(&shard).unwrap();
        let err = run_quantization(&safetensors_config(dir.path(), &shard)).unwrap_err();
        assert!(err.to_string().contains("collides with input weight"));
        assert_eq!(fs::read(shard).unwrap(), saved);
    }

    #[cfg(unix)]
    #[test]
    fn dangling_manifest_links_reserve_their_target_before_first_write() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let target = root.join("next.json");
        let fallback = root.join("fallback.json");
        symlink("next.json", &fallback).unwrap();
        write_npy_f32(&root.join("block_000.slot_11.router.npy"), &[2], &[1., -1.]);
        let _env = test_manifest_env::Guard::set(&fallback);
        let mut config = base_config(root, &target);
        config.manifest_path = Some(in_tree_structural_manifest());
        for _ in 0..2 {
            let err = if root.to_str().is_some() {
                run_quantization(&config).unwrap_err()
            } else {
                // QuantizationConfig uses UTF-8 for input/output. Exercise the
                // same native preflight that the CLI uses for other paths.
                reject_manifest_collisions(&target, config.manifest_path.as_deref()).unwrap_err()
            };
            assert!(
                err.to_string().contains("configured fallback manifest"),
                "{err}"
            );
            assert!(!target.exists());
        }
    }

    #[test]
    fn direct_quantization_preserves_manifest_and_input_files() {
        let dir = tempfile::tempdir().unwrap();
        let policy = dir.path().join("policy.json");
        let weights = dir.path().join("weight.npy");
        write_npy_f32(&weights, &[2], &[1.0, -1.0]);
        let bytes = std::fs::read(in_tree_structural_manifest()).unwrap();
        std::fs::write(&policy, &bytes).unwrap();

        let _env = test_manifest_env::Guard::set(&policy);
        for path in [&policy, &weights] {
            let before = std::fs::read(path).unwrap();
            let config = base_config(dir.path(), path);
            let error = run_quantization(&config).unwrap_err().to_string();
            assert!(error.contains("collides"), "{error}");
            assert_eq!(std::fs::read(path).unwrap(), before);
        }
        let alias = dir.path().join("output.goz1");
        match std::fs::hard_link(&policy, &alias) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => return,
            #[cfg(windows)]
            Err(e) if matches!(e.raw_os_error(), Some(1 | 50)) => return,
            Err(e) => panic!("hard-link fixture: {e}"),
        }
        let config = base_config(dir.path(), &alias);
        let error = run_quantization(&config).unwrap_err().to_string();
        assert!(error.contains("classification manifest"), "{error}");
        assert_eq!(std::fs::read(policy).unwrap(), bytes);
    }

    #[test]
    fn npy_data_pass_rejects_changed_shape_or_dtype() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.npy");
        write_npy_f32(&path, &[2, 2], &[1.0; 4]);
        let config = base_config(dir.path(), &dir.path().join("out.goz1"));
        let entries = build_manifest_npy(std::slice::from_ref(&path), None, &config).unwrap();
        let assert_changed = || {
            let Err(AiOzempicError::InvalidConfig(message)) = quantize_npy_entry(&entries[0])
            else {
                panic!("expected a dtype or shape mismatch");
            };
            assert!(message.contains("changed dtype or shape"), "{message}");
        };
        write_npy_f32(&path, &[4], &[1.0; 4]);
        assert_changed();

        // Keep the original dimensions but use another supported float encoding.
        let header = b"{'descr': '<f2', 'fortran_order': False, 'shape': (2, 2), }";
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&118u16.to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.resize(127, b' ');
        bytes.push(b'\n');
        bytes.extend_from_slice(&[0; 8]);
        fs::write(&path, bytes).unwrap();
        assert_changed();
    }

    #[test]
    fn safetensors_data_pass_rejects_missing_and_changed_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.safetensors");
        let config = safetensors_config(dir.path(), &dir.path().join("out.goz1"));
        assert!(matches!(
            crate::core::map_input(&path),
            Err(AiOzempicError::Io(_))
        ));
        fs::write(&path, b"bad header").unwrap();
        assert!(matches!(
            build_manifest_safetensors(std::slice::from_ref(&path), None, &config),
            Err(AiOzempicError::Safetensors(_))
        ));
        write_safetensors_f32(&path, &[("tensor", &[4], &[1.0; 4])]);
        let entries =
            build_manifest_safetensors(std::slice::from_ref(&path), None, &config).unwrap();
        for (name, shape) in [("renamed", &[4][..]), ("tensor", &[2, 2][..])] {
            write_safetensors_f32(&path, &[(name, shape, &[1.0; 4])]);
            let mapping = crate::core::map_input(&path).unwrap();
            let shard = SafeTensors::deserialize(&mapping).unwrap();
            let result = quantize_safetensors_entry(&entries[0], &shard);
            if name == "renamed" {
                assert!(matches!(result, Err(AiOzempicError::Safetensors(_))));
            } else {
                assert!(matches!(result, Err(AiOzempicError::InvalidConfig(_))));
            }
        }
    }

    #[test]
    fn half_precision_sources_round_trip_through_both_policies() {
        let half = [0x00, 0x3c, 0x00, 0xbc];
        let brain = [0x80, 0x3f, 0x80, 0xbf];
        let mut entry = ManifestEntry {
            dtype: SourceDtype::F16,
            tensor_name: "tensor".into(),
            source_path: PathBuf::new(),
            shape: vec![2],
            gif_threshold: 0.05,
            precision: TensorPrecision::TernarySnn,
        };
        for (name, data) in [
            (safetensors::Dtype::F16, half),
            (safetensors::Dtype::BF16, brain),
        ] {
            let dtype = parse_safetensors_dtype(name);
            entry.dtype = dtype;
            entry.precision = TensorPrecision::TernarySnn;
            assert_eq!(quantize_raw(dtype, &data, &entry).unwrap().bytes, vec![9]);
            entry.precision = TensorPrecision::Preserve;
            assert_eq!(quantize_raw(dtype, &data, &entry).unwrap().bytes, half);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn safetensors_native_filename_is_distinct_from_lossy_spelling() {
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        let raw = dir
            .path()
            .join(std::ffi::OsStr::from_bytes(b"shard-\xff.safetensors"));
        let other = dir.path().join("shard-\u{fffd}.safetensors");
        write_safetensors_f32(&other, &[("other", &[1], &[1.0])]);
        write_safetensors_f32(&raw, &[("other", &[1], &[-1.0])]);
        let out = dir.path().join("weights.goz1");
        let config = safetensors_config(dir.path(), &out);
        let mut packed = Vec::new();
        for path in [&raw, &other] {
            let entries =
                build_manifest_safetensors(std::slice::from_ref(path), None, &config).unwrap();
            let mapping = crate::core::map_input(&entries[0].source_path).unwrap();
            let shard = SafeTensors::deserialize(&mapping).unwrap();
            packed.push(
                quantize_safetensors_entry(&entries[0], &shard)
                    .unwrap()
                    .bytes,
            );
        }
        assert_ne!(packed[0], packed[1]);
    }

    #[test]
    fn aligned_and_unaligned_float_views_match() {
        let floats = [1.0f32, -2.0f32, 3.5f32];
        let raw = bytemuck::cast_slice::<f32, u8>(&floats);
        let aligned = float_values::<f32>(raw);
        assert!(matches!(aligned, std::borrow::Cow::Borrowed(_)));
        assert_eq!(aligned.as_ref(), floats);
        let mut storage = [0u32; 4];
        let bytes = &mut bytemuck::cast_slice_mut::<u32, u8>(&mut storage)[1..13];
        bytes.copy_from_slice(raw);
        let unaligned = float_values::<f32>(bytes);
        assert!(matches!(unaligned, std::borrow::Cow::Owned(_)));
        assert_eq!(unaligned.as_ref(), floats);
    }

    #[test]
    fn incomplete_directory_scan_propagates_io_failure() {
        let entries = [
            Ok(PathBuf::from("first.safetensors")),
            Err(std::io::Error::other("directory scan interrupted")),
        ];
        let result = collect_weight_paths(entries.into_iter());
        assert!(matches!(result, Err(AiOzempicError::Io(_))));
    }

    #[test]
    fn mixed_format_inputs_are_protected_in_both_directions() {
        let _env = test_manifest_env::Guard::unset();
        let dir = tempfile::tempdir().unwrap();
        let npy = dir.path().join("matrix.npy");
        let shard = dir.path().join("matrix.safetensors");
        write_npy_f32(&npy, &[2], &[1., -1.]);
        write_safetensors_f32(&shard, &[("weights", &[2], &[1., -1.])]);
        let original_npy = fs::read(&npy).unwrap();
        let original_shard = fs::read(&shard).unwrap();
        for config in [
            base_config(dir.path(), &shard),
            safetensors_config(dir.path(), &npy),
        ] {
            let err = run_quantization(&config).unwrap_err();
            assert!(err.to_string().contains("collides with input weight"));
            assert_eq!(fs::read(&npy).unwrap(), original_npy);
            assert_eq!(fs::read(&shard).unwrap(), original_shard);
        }
    }

    fn utf8_pack_fixture() -> tempfile::TempDir {
        let parent = std::env::temp_dir();
        // QuantizationConfig takes UTF-8 paths. Use a representable fixture
        // root on Unix when TMPDIR contains bytes outside UTF-8.
        #[cfg(unix)]
        let parent = parent.to_str().map_or_else(|| Path::new("/tmp"), Path::new);
        tempfile::tempdir_in(parent).expect("temporary directory for pack fixture")
    }

    #[test]
    fn mixed_case_backups_are_protected_but_never_packed() {
        let _env = test_manifest_env::Guard::unset();
        let dir = utf8_pack_fixture();
        let root = dir.path();
        write_npy_f32(&root.join("matrix.npy"), &[2], &[1., -1.]);
        write_safetensors_f32(
            &root.join("matrix.safetensors"),
            &[("weights", &[2], &[1., -1.])],
        );
        for name in ["backup.NPY", "backup.SafeTensors"] {
            let backup = root.join(name);
            fs::write(&backup, b"preserve me").unwrap();
            let err = run_quantization(&base_config(root, &backup)).unwrap_err();
            assert!(err.to_string().contains("collides with input weight"));
            assert_eq!(fs::read(backup).unwrap(), b"preserve me");
        }
        for config in [
            base_config(root, &root.join("matrix.goz1")),
            safetensors_config(root, &root.join("weights.goz1")),
        ] {
            assert_eq!(run_quantization(&config).unwrap().len(), 1);
        }
    }

    #[test]
    fn unused_directory_and_loop_do_not_block_valid_shards() {
        let _env = test_manifest_env::Guard::unset();
        let dir = utf8_pack_fixture();
        let root = dir.path();
        write_npy_f32(&root.join("matrix.npy"), &[2], &[1., -1.]);
        fs::create_dir(root.join("backup.NPY")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("loop.NPY", root.join("loop.NPY")).unwrap();
        let output = root.join("matrix.goz1");
        let config = base_config(root, &output);
        assert_eq!(run_quantization(&config).unwrap().len(), 1);
        crate::verify_pack_file(&output).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("selected.npy", root.join("selected.npy")).unwrap();
            assert!(run_quantization(&config).is_err());
            crate::verify_pack_file(&output).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn inactive_manifest_loop_does_not_block_explicit_manifest() {
        let dir = utf8_pack_fixture();
        let root = dir.path();
        let fallback = root.join("fallback.json");
        std::os::unix::fs::symlink("fallback.json", &fallback).unwrap();
        let _env = test_manifest_env::Guard::set(&fallback);
        write_npy_f32(&root.join("block_000.slot_11.router.npy"), &[2], &[1., -1.]);
        let output = root.join("weights.goz1");
        let mut config = base_config(root, &output);
        config.manifest_path = Some(in_tree_structural_manifest());
        assert_eq!(run_quantization(&config).unwrap().len(), 1);
        crate::verify_pack_file(&output).unwrap();

        config.manifest_path = None;
        assert!(run_quantization(&config).is_err());
        crate::verify_pack_file(&output).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn oversized_inactive_paths_do_not_block_pack() {
        let dir = utf8_pack_fixture();
        let root = dir.path();
        let oversized = "x".repeat(256);
        let backup = root.join("backup.NPY");
        let fallback = root.join("fallback.json");
        std::os::unix::fs::symlink(&oversized, &backup).unwrap();
        std::os::unix::fs::symlink(&oversized, &fallback).unwrap();
        write_npy_f32(&root.join("block_000.slot_11.router.npy"), &[2], &[1., -1.]);
        let output = root.join("weights.goz1");
        let mut config = base_config(root, &output);
        for manifest in [fallback, root.join(&oversized)] {
            let _env = test_manifest_env::Guard::set(&manifest);
            config.manifest_path = Some(in_tree_structural_manifest());
            assert_eq!(run_quantization(&config).unwrap().len(), 1);
            crate::verify_pack_file(&output).unwrap();
            let saved = fs::read(&output).unwrap();

            config.manifest_path = None;
            assert!(run_quantization(&config).is_err());
            assert_eq!(fs::read(&output).unwrap(), saved);
        }

        let _env = test_manifest_env::Guard::unset();
        config.manifest_path = Some(in_tree_structural_manifest());
        let saved = fs::read(&output).unwrap();
        fs::rename(&backup, root.join("selected.npy")).unwrap();
        assert!(run_quantization(&config).is_err());
        assert_eq!(fs::read(&output).unwrap(), saved);
    }

    #[test]
    fn collect_shards_nonexistent_dir() {
        let result = collect_weights(Path::new("/tmp/nonexistent_ai_ozempic_dir_xyz"));
        assert!(result.is_err());
    }

    // ---------- parity / divergence / precedence / env-var ----------

    /// Parity test: on the carefully chosen fixture, the legacy heuristic
    /// (no manifest) and the embedded Grok-1 baseline (opt-in) produce
    /// byte-identical GOZ1 output.
    #[test]
    fn parity_legacy_vs_baseline_is_byte_identical() {
        // Force-unset so a real process env cannot leak into the legacy path.
        let _env = super::test_manifest_env::Guard::unset();

        let dir = scratch_dir("parity-input");
        write_parity_fixture(&dir);

        let out_legacy = scratch_dir("parity-legacy-out").join("a.goz1");
        let out_baseline = scratch_dir("parity-baseline-out").join("b.goz1");

        let mut config = base_config(&dir, &out_legacy);
        run_quantization(&config).expect("legacy path");

        config.output_path = out_baseline.to_string_lossy().into_owned();
        config.use_embedded_baseline = true;
        run_quantization(&config).expect("baseline path");

        let a = goz1_bytes(&out_legacy);
        let b = goz1_bytes(&out_baseline);
        if a != b {
            let first_diff = a
                .iter()
                .zip(b.iter())
                .position(|(x, y)| x != y)
                .unwrap_or(a.len().min(b.len()));
            panic!(
                "parity failed: a.len={} b.len={} first_diff_at={} a_byte={:?} b_byte={:?}",
                a.len(),
                b.len(),
                first_diff,
                a.get(first_diff),
                b.get(first_diff),
            );
        }
    }

    /// Divergence test: adding `blk.0.ffn_gate.weight` to the fixture
    /// forces the two paths apart. The legacy heuristic false-matches
    /// the `gate` substring and routes it to FP16; the baseline manifest
    /// does not match it at all so it goes ternary. This documents the
    /// value of the manifest wiring.
    #[test]
    fn divergence_on_ffn_gate_false_positive() {
        let _env = super::test_manifest_env::Guard::unset();

        let dir = scratch_dir("diverge-input");
        write_parity_fixture(&dir);
        let ffn_gate = [0.7f32, -0.7, 0.4, -0.4];
        write_npy_f32(
            &dir.join("blk__0__ffn_gate__weight.npy"),
            &[2, 2],
            &ffn_gate,
        );

        let out_legacy = scratch_dir("diverge-legacy-out").join("a.goz1");
        let out_baseline = scratch_dir("diverge-baseline-out").join("b.goz1");

        let mut config = base_config(&dir, &out_legacy);
        run_quantization(&config).expect("legacy path");

        config.output_path = out_baseline.to_string_lossy().into_owned();
        config.use_embedded_baseline = true;
        run_quantization(&config).expect("baseline path");

        let a = goz1_bytes(&out_legacy);
        let b = goz1_bytes(&out_baseline);
        assert_ne!(
            a, b,
            "`ffn_gate` false-positive should make the two paths diverge"
        );
    }

    /// End-to-end: an explicit `manifest_path` winning over the embedded
    /// baseline and producing the same bytes as a config that points at
    /// the in-tree baseline file directly.
    #[test]
    fn explicit_manifest_path_wins_over_env_var() {
        // Build a tiny manifest-from-disk and a DIFFERENT env-var manifest.
        // Classify a single tensor that each classifies differently; the
        // explicit path must win.
        let dir = scratch_dir("prec-input");
        let ffn_up = [0.3f32, -0.3, 0.01, -0.01];
        write_npy_f32(&dir.join("blk__0__ffn_up__weight.npy"), &[2, 2], &ffn_up);

        // Explicit manifest forces ffn_up to FP16.
        let explicit_path = scratch_dir("prec-explicit").join("m.json");
        std::fs::write(
            &explicit_path,
            r#"{
                "schema": "xai-dissect.manifest",
                "schema_version": 1,
                "model": {
                    "family": "grok-1",
                    "tensor_name_convention": "blk.{L}.{role}.weight"
                },
                "fp16": [ { "name": "blk.0.ffn_up.weight" } ]
            }"#,
        )
        .unwrap();

        // Env manifest forces ffn_up into preserve.
        let env_path = scratch_dir("prec-env").join("m.json");
        std::fs::write(
            &env_path,
            r#"{
                "schema": "xai-dissect.manifest",
                "schema_version": 1,
                "model": {
                    "family": "grok-1",
                    "tensor_name_convention": "blk.{L}.{role}.weight"
                },
                "preserve": [ { "name": "blk.0.ffn_up.weight" } ]
            }"#,
        )
        .unwrap();

        let out_a = scratch_dir("prec-out-a").join("a.goz1");
        let out_b = scratch_dir("prec-out-b").join("b.goz1");

        // A: explicit + env — explicit must win.
        {
            let _env = super::test_manifest_env::Guard::set(&env_path);
            let mut config = base_config(&dir, &out_a);
            config.manifest_path = Some(explicit_path.clone());
            run_quantization(&config).expect("explicit+env run");
        }

        // B: explicit only — same explicit manifest, no env. Should
        // produce identical bytes to A if explicit truly won.
        {
            let _env = super::test_manifest_env::Guard::unset();
            let mut config = base_config(&dir, &out_b);
            config.manifest_path = Some(explicit_path.clone());
            run_quantization(&config).expect("explicit only run");
        }

        let a = goz1_bytes(&out_a);
        let b = goz1_bytes(&out_b);
        assert_eq!(
            a, b,
            "explicit manifest_path must win over AI_OZEMPIC_MANIFEST"
        );
    }

    /// `AI_OZEMPIC_MANIFEST` is honored when no explicit path is set
    /// (and changes classification versus the no-manifest legacy path).
    #[test]
    fn env_var_manifest_is_resolved_when_no_explicit_path() {
        let dir = scratch_dir("env-input");
        let ffn_up = [0.3f32, -0.3, 0.01, -0.01];
        write_npy_f32(&dir.join("blk__0__ffn_up__weight.npy"), &[2, 2], &ffn_up);

        // Env manifest forces ffn_up to FP16 (legacy heuristic would
        // leave it ternary, so the bytes must differ).
        let env_path = scratch_dir("env-manifest").join("m.json");
        std::fs::write(
            &env_path,
            r#"{
                "schema": "xai-dissect.manifest",
                "schema_version": 1,
                "model": {
                    "family": "grok-1",
                    "tensor_name_convention": "blk.{L}.{role}.weight"
                },
                "fp16": [ { "name": "blk.0.ffn_up.weight" } ]
            }"#,
        )
        .unwrap();

        let out_legacy = scratch_dir("env-out-legacy").join("a.goz1");
        let out_env = scratch_dir("env-out-env").join("b.goz1");

        // Legacy run (env path forced unset).
        {
            let _env = super::test_manifest_env::Guard::unset();
            let config = base_config(&dir, &out_legacy);
            run_quantization(&config).expect("legacy run");
        }

        // Env-var run.
        {
            let _env = super::test_manifest_env::Guard::set(&env_path);
            let config = base_config(&dir, &out_env);
            run_quantization(&config).expect("env var run");
        }

        assert_ne!(
            goz1_bytes(&out_legacy),
            goz1_bytes(&out_env),
            "env-var-supplied manifest must change classification vs legacy"
        );
    }

    /// Regression guard for the **final GOZ1-v1 semantic** of
    /// `TensorPrecision::Preserve`: a tensor classified `Preserve`
    /// (manifest `preserve` list) and the same tensor classified
    /// `Fp16` (manifest `fp16` list) must produce **byte-identical**
    /// GOZ1 output. The two tiers are semantically distinct upstream
    /// but share the FP16-at-rest encoding on disk.
    ///
    /// If a future change introduces a separate `TENSOR_PRESERVE`
    /// constant or a different on-disk encoding for `Preserve`, this
    /// test will fail and force an explicit decision rather than
    /// silent drift.
    #[test]
    fn preserve_and_fp16_tiers_emit_identical_goz1_bytes() {
        let _env = super::test_manifest_env::Guard::unset();

        let dir = scratch_dir("preserve-fp16-input");
        let ffn_up = [0.3f32, -0.3, 0.01, -0.01];
        write_npy_f32(&dir.join("blk__0__ffn_up__weight.npy"), &[2, 2], &ffn_up);

        // Manifest A: tensor lives in `preserve`.
        let preserve_path = scratch_dir("preserve-manifest").join("m.json");
        std::fs::write(
            &preserve_path,
            r#"{
                "schema": "xai-dissect.manifest",
                "schema_version": 1,
                "model": {
                    "family": "grok-1",
                    "tensor_name_convention": "blk.{L}.{role}.weight"
                },
                "preserve": [ { "name": "blk.0.ffn_up.weight" } ]
            }"#,
        )
        .unwrap();

        // Manifest B: same tensor, but listed under `fp16`.
        let fp16_path = scratch_dir("fp16-manifest").join("m.json");
        std::fs::write(
            &fp16_path,
            r#"{
                "schema": "xai-dissect.manifest",
                "schema_version": 1,
                "model": {
                    "family": "grok-1",
                    "tensor_name_convention": "blk.{L}.{role}.weight"
                },
                "fp16": [ { "name": "blk.0.ffn_up.weight" } ]
            }"#,
        )
        .unwrap();

        let out_preserve = scratch_dir("preserve-out").join("a.goz1");
        let out_fp16 = scratch_dir("fp16-out").join("b.goz1");

        let mut config = base_config(&dir, &out_preserve);
        config.manifest_path = Some(preserve_path);
        run_quantization(&config).expect("preserve-tier run");

        let mut config = base_config(&dir, &out_fp16);
        config.manifest_path = Some(fp16_path);
        run_quantization(&config).expect("fp16-tier run");

        let a = goz1_bytes(&out_preserve);
        let b = goz1_bytes(&out_fp16);
        if a != b {
            let first_diff = a
                .iter()
                .zip(b.iter())
                .position(|(x, y)| x != y)
                .unwrap_or(a.len().min(b.len()));
            panic!(
                "Preserve and Fp16 tiers diverged: a.len={} b.len={} \
                 first_diff_at={} a_byte={:?} b_byte={:?}. \
                 In GOZ1 v1 they must emit identical FP16 bytes.",
                a.len(),
                b.len(),
                first_diff,
                a.get(first_diff),
                b.get(first_diff),
            );
        }
    }

    // ---------- V2 structural manifest bridge (GH #40 / RM-191) ----------

    fn in_tree_structural_manifest() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("dissect/grok-1/structural-manifest.json")
    }

    /// Structural-named npy fixture, one tensor per file so per-file
    /// `ShardStats` is an exact per-tensor classification oracle.
    ///
    /// Expected classes under `dissect/grok-1/structural-manifest.json`:
    /// - `block_000.slot_11.router`            preserve  → fp16-at-rest
    /// - `block_000.slot_07.block_norm`        preserve  → fp16-at-rest
    /// - `block_000.slot_00.moe_expert.gate`   ternary candidate
    /// - `embedding.slot_00.token_embedding`   ternary candidate
    fn write_structural_fixture(dir: &std::path::Path) {
        write_npy_f32(
            &dir.join("block_000__slot_00__moe_expert__gate.npy"),
            &[2, 2],
            &[0.1f32, -0.2, 0.3, -0.4],
        );
        write_npy_f32(
            &dir.join("block_000__slot_07__block_norm.npy"),
            &[2, 2],
            &[1.0f32, -1.0, 0.5, -0.5],
        );
        write_npy_f32(
            &dir.join("block_000__slot_11__router.npy"),
            &[2, 2],
            &[0.05f32, 0.9, -0.05, -0.9],
        );
        write_npy_f32(
            &dir.join("embedding__slot_00__token_embedding.npy"),
            &[2, 2],
            &[0.3f32, -0.3, 0.01, -0.01],
        );
    }

    fn assert_structural_fixture_stats(stats: &[ShardStats]) {
        assert_eq!(stats.len(), 4, "one ShardStats per npy file");
        for s in stats {
            let stem = s
                .shard_path
                .file_stem()
                .and_then(|f| f.to_str())
                .expect("utf-8 stem");
            let preserved = stem.contains("router") || stem.contains("block_norm");
            if preserved {
                assert_eq!(
                    (s.tensors_fp16, s.tensors_ternary),
                    (1, 0),
                    "{stem} must be preserved (fp16-at-rest), not ternary"
                );
            } else {
                assert_eq!(
                    (s.tensors_ternary, s.tensors_fp16),
                    (1, 0),
                    "{stem} must be a ternary candidate"
                );
            }
        }
    }

    /// End-to-end: the in-tree V2 structural manifest drives a real
    /// `run_quantization` over structural-named npy inputs — routers and
    /// norms are preserved, embedding and MoE gate go ternary.
    #[test]
    fn v2_structural_manifest_end_to_end_npy() {
        let dir = scratch_dir("v2-e2e-input");
        write_structural_fixture(&dir);
        let out = scratch_dir("v2-e2e-out").join("v2.goz1");

        let mut config = base_config(&dir, &out);
        config.manifest_path = Some(in_tree_structural_manifest());
        let stats = run_quantization(&config).expect("V2 structural manifest must be accepted");
        assert_structural_fixture_stats(&stats);
    }

    /// Fail-closed regression for the #40 disaster scenario: legacy-named
    /// inputs against a V2 structural manifest must hard-error on the
    /// unmatched tensor instead of silently ternary-quantizing it through
    /// `defaults.precision`.
    #[test]
    fn v2_manifest_fails_closed_on_unmatched_name() {
        let dir = scratch_dir("v2-fail-closed-input");
        write_npy_f32(
            &dir.join("blk__0__moe_gate__weight.npy"),
            &[2, 2],
            &[0.1f32, -0.2, 0.3, -0.4],
        );
        let out = scratch_dir("v2-fail-closed-out").join("bad.goz1");

        let mut config = base_config(&dir, &out);
        config.manifest_path = Some(in_tree_structural_manifest());
        let err = run_quantization(&config)
            .expect_err("V1-named input under a V2 manifest must fail closed");
        match err {
            AiOzempicError::ManifestV2UnmatchedTensor { ref name } => {
                assert_eq!(name, "blk.0.moe_gate.weight");
            }
            other => panic!("expected ManifestV2UnmatchedTensor, got {other:?}"),
        }
    }

    /// HF MoE plugins share fail-closed unmatched handling with V2
    /// (CodeAnt on PR #138 / GH #32).
    #[test]
    fn hf_moe_manifest_fails_closed_on_unmatched_name() {
        let dir = scratch_dir("hf-moe-fail-closed-input");
        write_npy_f32(
            &dir.join("blk__0__moe_gate__weight.npy"),
            &[2, 2],
            &[0.1f32, -0.2, 0.3, -0.4],
        );
        let manifest_path = scratch_dir("hf-moe-fail-closed-manifest").join("m.json");
        std::fs::write(
            &manifest_path,
            r#"{
                "schema": "xai-dissect.manifest",
                "schema_version": 1,
                "model": {
                    "family": "toy-moe",
                    "tensor_name_convention": "model.layers.{L}.{module}.{param}"
                },
                "defaults": { "precision": "ternary_snn" },
                "preserve": [
                    { "name": "model.layers.*.block_sparse_moe.gate.weight" }
                ]
            }"#,
        )
        .unwrap();
        let out = scratch_dir("hf-moe-fail-closed-out").join("bad.goz1");

        let mut config = base_config(&dir, &out);
        config.manifest_path = Some(manifest_path);
        let err = run_quantization(&config)
            .expect_err("legacy name under an HF MoE manifest must fail closed");
        match err {
            AiOzempicError::ManifestV2UnmatchedTensor { ref name } => {
                assert_eq!(name, "blk.0.moe_gate.weight");
            }
            other => panic!("expected ManifestV2UnmatchedTensor, got {other:?}"),
        }
    }

    /// Unsupported dtypes are skipped by the float stream, but under V2 their
    /// names must still be classified so a legacy/misspelled stem cannot
    /// silently disappear past fail-closed (Codex/CodeAnt on PR #55).
    #[test]
    fn v2_manifest_fails_closed_on_unmatched_other_dtype() {
        let dir = scratch_dir("v2-fail-closed-other-input");
        write_npy_i8(
            &dir.join("blk__0__moe_gate__weight.npy"),
            &[4],
            &[1i8, -1, 0, 2],
        );
        let out = scratch_dir("v2-fail-closed-other-out").join("bad.goz1");

        let mut config = base_config(&dir, &out);
        config.manifest_path = Some(in_tree_structural_manifest());
        let err = run_quantization(&config)
            .expect_err("unmatched Other-dtype name under V2 must fail closed");
        match err {
            AiOzempicError::ManifestV2UnmatchedTensor { ref name } => {
                assert_eq!(name, "blk.0.moe_gate.weight");
            }
            other => panic!("expected ManifestV2UnmatchedTensor, got {other:?}"),
        }
    }

    // ---------- safetensors input path (GH #103) ----------
    //
    // Until #103 the safetensors half of `quantize-goz1` had zero coverage,
    // although it is one of the two documented production input formats. The
    // V2 fail-closed *raise* is shared with npy (`classify_and_decide`), but
    // the pre-skip call that applies it to unsupported dtypes before the
    // intentional `continue` is duplicated per format, and only the npy copy
    // was exercised.
    //
    // Lexical name ordering is part of the byte-reproducibility contract (GH #115).
    fn safetensors_config(dir: &std::path::Path, out: &std::path::Path) -> QuantizationConfig {
        let mut config = base_config(dir, out);
        config.input_format = QuantizationInputFormat::Safetensors;
        config
    }

    /// End-to-end twin of [`v2_structural_manifest_end_to_end_npy`]. One shard
    /// holds all four structural tensors, so unlike the npy fixture (one file
    /// per tensor) there is a single `ShardStats` carrying aggregate counts —
    /// which is order-independent, and the right shape of assertion here.
    #[test]
    fn v2_structural_manifest_end_to_end_safetensors() {
        let dir = scratch_dir("v2-st-e2e-input");
        write_safetensors_f32(
            &dir.join("shard.safetensors"),
            &[
                (
                    "block_000.slot_00.moe_expert.gate",
                    &[2, 2],
                    &[0.1f32, -0.2, 0.3, -0.4],
                ),
                (
                    "block_000.slot_07.block_norm",
                    &[2, 2],
                    &[1.0f32, -1.0, 0.5, -0.5],
                ),
                (
                    "block_000.slot_11.router",
                    &[2, 2],
                    &[0.05f32, 0.9, -0.05, -0.9],
                ),
                (
                    "embedding.slot_00.token_embedding",
                    &[2, 2],
                    &[0.3f32, -0.3, 0.01, -0.01],
                ),
            ],
        );
        let out = scratch_dir("v2-st-e2e-out").join("v2st.goz1");

        let mut config = safetensors_config(&dir, &out);
        config.manifest_path = Some(in_tree_structural_manifest());
        let stats = run_quantization(&config)
            .expect("V2 structural manifest must be accepted for safetensors");

        assert_eq!(stats.len(), 1, "one ShardStats per safetensors shard");
        // router + block_norm preserve (fp16-at-rest); gate + embedding ternary.
        assert_eq!(
            (stats[0].tensors_fp16, stats[0].tensors_ternary),
            (2, 2),
            "routers/norms preserved and candidates ternary, counted per shard"
        );
        assert!(out.exists(), "pack must be written");
    }

    /// Two runs over the same shard must produce byte-identical packs (GH #115).
    ///
    #[test]
    fn safetensors_packs_are_byte_reproducible() {
        let dir = scratch_dir("st-repro-input");
        let names = [
            "block_000.slot_00.moe_expert.gate",
            "block_000.slot_01.moe_expert.down",
            "block_000.slot_02.moe_expert.up",
            "block_000.slot_07.block_norm",
            "block_000.slot_08.block_norm",
            "block_000.slot_11.router",
            "embedding.slot_00.token_embedding",
            "final_norm.slot_00.final_norm",
        ];
        let payload = [0.1f32, -0.2, 0.3, -0.4];
        let rows: Vec<(&str, &[usize], &[f32])> = names
            .iter()
            .map(|n| (*n, &[2usize, 2][..], &payload[..]))
            .collect();
        write_safetensors_f32(&dir.join("shard.safetensors"), &rows);

        let out_a = scratch_dir("st-repro-a").join("a.goz1");
        let out_b = scratch_dir("st-repro-b").join("b.goz1");

        let mut cfg_a = safetensors_config(&dir, &out_a);
        cfg_a.manifest_path = Some(in_tree_structural_manifest());
        run_quantization(&cfg_a).expect("first pack");

        let mut cfg_b = safetensors_config(&dir, &out_b);
        cfg_b.manifest_path = Some(in_tree_structural_manifest());
        run_quantization(&cfg_b).expect("second pack");

        assert_eq!(
            goz1_bytes(&out_a),
            goz1_bytes(&out_b),
            "two runs over the same safetensors shard must produce identical packs; \
             tensor order must not depend on HashMap iteration order (GH #115)"
        );
    }

    /// Fail-closed on a supported dtype through the safetensors builder. Twin
    /// of [`v2_manifest_fails_closed_on_unmatched_name`].
    #[test]
    fn v2_manifest_fails_closed_on_unmatched_name_safetensors() {
        let dir = scratch_dir("v2-st-fail-closed-input");
        write_safetensors_f32(
            &dir.join("shard.safetensors"),
            &[("blk.0.moe_gate.weight", &[2, 2], &[0.1f32, -0.2, 0.3, -0.4])],
        );
        let out = scratch_dir("v2-st-fail-closed-out").join("bad.goz1");

        let mut config = safetensors_config(&dir, &out);
        config.manifest_path = Some(in_tree_structural_manifest());
        let err = run_quantization(&config)
            .expect_err("V1-named safetensors input under a V2 manifest must fail closed");
        match err {
            AiOzempicError::ManifestV2UnmatchedTensor { ref name } => {
                assert_eq!(name, "blk.0.moe_gate.weight");
            }
            other => panic!("expected ManifestV2UnmatchedTensor, got {other:?}"),
        }
    }

    /// The test this issue exists for: the Other-dtype pre-skip block in
    /// `build_manifest_safetensors` is the code that had no coverage. An I8
    /// tensor is skipped by the float stream, but under V2 its name must still
    /// be classified first, so a legacy stem cannot vanish past fail-closed.
    ///
    /// Deleting the `unmatched_tensors_fail_closed()` pre-check in the
    /// safetensors builder makes this test fail and leaves every other test green.
    #[test]
    fn v2_manifest_fails_closed_on_unmatched_other_dtype_safetensors() {
        let dir = scratch_dir("v2-st-fail-closed-other-input");
        write_safetensors_i8(
            &dir.join("shard.safetensors"),
            &[("blk.0.moe_gate.weight", &[4], &[1i8, -1, 0, 2])],
        );
        let out = scratch_dir("v2-st-fail-closed-other-out").join("bad.goz1");

        let mut config = safetensors_config(&dir, &out);
        config.manifest_path = Some(in_tree_structural_manifest());
        let err = run_quantization(&config)
            .expect_err("unmatched Other-dtype safetensors name under V2 must fail closed");
        match err {
            AiOzempicError::ManifestV2UnmatchedTensor { ref name } => {
                assert_eq!(name, "blk.0.moe_gate.weight");
            }
            other => panic!("expected ManifestV2UnmatchedTensor, got {other:?}"),
        }
    }

    /// Counterpart to the fail-closed pair: with **no** manifest there is no
    /// V2 rule to violate, so an unsupported dtype is silently dropped from the
    /// pack. This is deliberate (`.claude/rules/goz1-pipeline.md`: "V2
    /// fail-closed does not detect under-packing"), and pinning it keeps the
    /// two behaviours from being conflated — the guard is about
    /// *misclassification*, never about *absence*.
    #[test]
    fn safetensors_other_dtype_is_skipped_when_no_manifest_applies() {
        let dir = scratch_dir("st-other-skip-input");
        write_safetensors_i8(
            &dir.join("only-i8.safetensors"),
            &[("blk.0.moe_gate.weight", &[4], &[1i8, -1, 0, 2])],
        );
        let out = scratch_dir("st-other-skip-out").join("empty.goz1");

        let config = safetensors_config(&dir, &out);
        // Every tensor was skipped, so nothing is quantizable and the run
        // errors rather than emitting an empty pack. Match the variant only:
        // the message says "all skipped as unsupported dtype?", which is right
        // here but is a guess the code cannot actually make.
        let err = run_quantization(&config)
            .expect_err("a shard of only unsupported dtypes leaves nothing to pack");
        assert!(
            matches!(err, AiOzempicError::InvalidConfig(_)),
            "expected InvalidConfig for an all-skipped shard, got {err:?}"
        );
    }

    /// `collect_weights` filters on the extension only, so a
    /// directory containing no `*.safetensors` short-circuits before the
    /// builder runs. Mirrors the npy branch.
    #[test]
    fn safetensors_dir_without_shards_is_rejected() {
        let dir = scratch_dir("st-no-shards-input");
        write_npy_f32(&dir.join("stray.npy"), &[2], &[1.0f32, 2.0]);
        let out = scratch_dir("st-no-shards-out").join("none.goz1");

        let err = run_quantization(&safetensors_config(&dir, &out))
            .expect_err("a directory with no .safetensors must be rejected");
        match err {
            AiOzempicError::InvalidConfig(ref msg) => {
                assert!(
                    msg.contains("no .safetensors files found"),
                    "unexpected message: {msg}"
                );
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
    }

    /// The `AI_OZEMPIC_MANIFEST` env path accepts V2 structural
    /// manifests too (same policy as the explicit `manifest_path`).
    #[test]
    fn v2_manifest_accepted_via_env_var() {
        let dir = scratch_dir("v2-env-input");
        write_structural_fixture(&dir);
        let out = scratch_dir("v2-env-out").join("v2env.goz1");

        // Thread-local env override — no process set_var (Codacy/CodeRabbit).
        let _env = super::test_manifest_env::Guard::set(in_tree_structural_manifest());
        let config = base_config(&dir, &out);
        let stats = run_quantization(&config).expect("V2 manifest via env var must be accepted");
        assert_structural_fixture_stats(&stats);
    }

    /// The two shapes `AI_OZEMPIC_DISSECT_RUN` is written as in this repo.
    ///
    /// `scripts/block_pilot_goz1.sh:41`, `.claude/rules/goz1-pipeline.md` and
    /// `reports/grok-1-block-pilot/results.md:481` all export the **run root**
    /// (`.../LATEST_CORRECT_GROK1_RUN`), while this test historically joined
    /// `conversion-manifest.json` directly and therefore required the
    /// **resolved run3 dir** (`.../manifests/xai-grok-1-ckpt-0`). The justfile
    /// already probed both (`justfile:261-278`), which is how the ambiguity
    /// stayed invisible. Probe both here too, in the same order.
    fn resolve_run3_conversion_manifest(base: &std::path::Path) -> Option<std::path::PathBuf> {
        const RUN3_SUBDIR: &str = "manifests/xai-grok-1-ckpt-0";
        let direct = base.join("conversion-manifest.json");
        if direct.is_file() {
            return Some(direct);
        }
        let nested = base.join(RUN3_SUBDIR).join("conversion-manifest.json");
        if nested.is_file() {
            return Some(nested);
        }
        None
    }

    /// Both documented shapes of `AI_OZEMPIC_DISSECT_RUN` resolve, and a
    /// path that is neither resolves to `None` (which the oracle turns into a
    /// loud panic rather than a silent skip). Runs everywhere -- no mounted
    /// xai-dissect run required, which is the point: the resolution contract
    /// is testable even where the data is not.
    #[test]
    fn dissect_run_env_accepts_run_root_and_resolved_run3_dir() {
        let root = scratch_dir("dissect-run-shapes");

        // (a) already-resolved run3 dir: conversion-manifest.json sits directly
        //     under the given path. This is the shape stream.rs required before
        //     GH #102 -- the only one it accepted.
        let resolved = root.join("resolved");
        std::fs::create_dir_all(&resolved).unwrap();
        std::fs::write(resolved.join("conversion-manifest.json"), b"{}").unwrap();
        assert_eq!(
            resolve_run3_conversion_manifest(&resolved),
            Some(resolved.join("conversion-manifest.json")),
            "resolved run3 dir must be accepted"
        );

        // (b) run root: the manifest is nested under manifests/xai-grok-1-ckpt-0.
        //     This is the shape block_pilot_goz1.sh and the docs export, and the
        //     one that used to make the oracle skip while passing.
        let run_root = root.join("LATEST_CORRECT_GROK1_RUN");
        let nested = run_root.join("manifests/xai-grok-1-ckpt-0");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("conversion-manifest.json"), b"{}").unwrap();
        assert_eq!(
            resolve_run3_conversion_manifest(&run_root),
            Some(nested.join("conversion-manifest.json")),
            "run root must be accepted (the documented value)"
        );

        // (c) neither shape -> None, so the caller can fail loudly.
        let empty = root.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert_eq!(
            resolve_run3_conversion_manifest(&empty),
            None,
            "a directory with neither layout must not resolve"
        );

        // (d) direct hit wins over nested when both exist -- deterministic order.
        let both = root.join("both");
        let both_nested = both.join("manifests/xai-grok-1-ckpt-0");
        std::fs::create_dir_all(&both_nested).unwrap();
        std::fs::write(both.join("conversion-manifest.json"), b"{}").unwrap();
        std::fs::write(both_nested.join("conversion-manifest.json"), b"{}").unwrap();
        assert_eq!(
            resolve_run3_conversion_manifest(&both),
            Some(both.join("conversion-manifest.json")),
            "direct hit must win, matching the justfile probe order"
        );
    }

    /// Path-gated oracle against the latest authoritative xai-dissect run:
    /// every `structural_name` in run3's `conversion-manifest.json` must
    /// classify to an explicit rule of the in-tree structural manifest
    /// (routers/norms preserve, everything else ternary, zero Default).
    ///
    /// `AI_OZEMPIC_DISSECT_RUN` may be either the run root or the resolved
    /// run3 directory; both are accepted (GH #102).
    ///
    /// Skip policy, and the reason it is not uniform:
    ///
    /// - env **unset** and no usable default → skip. The run is multi-GiB and
    ///   not mounted in CI; that is the expected case, not a failure.
    /// - env **set but unresolvable** → **panic**. Before #102 this skipped,
    ///   so exporting the documented value (the run root) made this oracle
    ///   silently disable itself and report green. "You configured this and I
    ///   ignored you" must not look like "not configured".
    #[test]
    fn run3_conversion_manifest_names_fully_classified() {
        const RUN3_SUBDIR: &str = "manifests/xai-grok-1-ckpt-0";
        let conversion = match ["AI_OZEMPIC_DISSECT_RUN", "GROK_OZEMPIC_DISSECT_RUN"]
            .into_iter()
            .find_map(|key| {
                std::env::var_os(key)
                    .filter(|s| !s.is_empty())
                    .map(|value| (key, value))
            }) {
            Some((key, raw)) => {
                let base = std::path::PathBuf::from(raw);
                resolve_run3_conversion_manifest(&base).unwrap_or_else(|| {
                    panic!(
                        "{key}={} does not resolve to a run3 \
                         conversion-manifest.json.\n  probed: {}\n  probed: {}\n\
                         Set it to either the xai-dissect run root or the \
                         {RUN3_SUBDIR} directory. Unset it to skip this oracle.",
                        base.display(),
                        base.join("conversion-manifest.json").display(),
                        base.join(RUN3_SUBDIR)
                            .join("conversion-manifest.json")
                            .display(),
                    )
                })
            }
            // Unset or empty: fall back to the conventional
            // location under HOME and skip quietly if it is not mounted.
            _ => {
                let Some(home) = std::env::var("HOME").ok() else {
                    eprintln!("skip: no AI_OZEMPIC_DISSECT_RUN and no HOME");
                    return;
                };
                let base = std::path::PathBuf::from(home)
                    .join("rmems/grok-result/xai-dissect/LATEST_CORRECT_GROK1_RUN");
                match resolve_run3_conversion_manifest(&base) {
                    Some(p) => p,
                    None => {
                        eprintln!(
                            "skip: no conversion-manifest.json under {} (xai-dissect run not mounted)",
                            base.display()
                        );
                        return;
                    }
                }
            }
        };
        eprintln!("run3 oracle: using {}", conversion.display());

        let bytes = std::fs::read(&conversion).expect("read conversion manifest");
        let doc: serde_json::Value =
            serde_json::from_slice(&bytes).expect("conversion manifest JSON");
        let tensors = doc["tensors"].as_array().expect("tensors array");
        assert_eq!(tensors.len(), 770, "run3 must list all 770 tensors");

        let manifest = load_manifest(&in_tree_structural_manifest()).expect("structural manifest");
        assert!(manifest.is_structural_v2());

        for t in tensors {
            let name = t["structural_name"].as_str().expect("structural_name");
            let kind = t["kind"].as_str().expect("kind");
            let class = classify(name, Some(&manifest), &[]);
            match kind {
                "router" | "block_norm" | "final_norm" => assert!(
                    matches!(class, TensorClass::Preserve { .. }),
                    "{name} (kind {kind}) must be Preserve, got {class:?}"
                ),
                _ => assert!(
                    matches!(class, TensorClass::TernaryCandidate { .. }),
                    "{name} (kind {kind}) must be TernaryCandidate, got {class:?}"
                ),
            }
        }
    }
}
