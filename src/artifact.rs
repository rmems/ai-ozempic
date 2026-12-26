mod receipt;

pub use receipt::{
    ArtifactReceipt, ArtifactReceiptFile, ModelPayloadStatus, verify_artifact_receipt,
};

use crate::core::dry_run::OperationKind;
use crate::core::manifest::{DissectManifest, parse_manifest_bytes};
use crate::core::stream::{GROK1_BLOCK_COUNT, GROK1_EXPERT_COUNT};
use crate::error::{AiOzempicError, Result};
use crate::types::{
    GROK1_BLOCK_SLOTS, GROK1_HIDDEN_DIM, GROK1_TENSOR_TOTAL, GROK1_TENSOR_TOTAL_BYTES,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

pub const GROK1_ARTIFACT_FORMAT: &str = "saaq-g1-v0";
pub const GROK1_ROUTER_SHAPE: [usize; 2] = [GROK1_HIDDEN_DIM, GROK1_EXPERT_COUNT as usize];
pub const GROK1_ROUTER_ORIENTATION: &str = "d_model_to_experts";
pub const GROK1_EXPERT_FAMILIES_PER_BLOCK: usize = 3;
pub const GROK1_BLOCK_TENSORS: usize = 12;
pub const GROK1_NORMS_PER_BLOCK: usize = 4;
pub const GROK1_UNKNOWN_DENSE_PER_BLOCK: usize = 4;

// Wire identifier shared with artifacts produced before the package rename.
const ARTIFACT_INDEX_SCHEMA: &str = "grok-ozempic.artifact_index";
const EMBEDDING_BYTES: u64 = 3_221_225_472;
const FINAL_NORM_BYTES: u64 = 24_576;
const NORM_BYTES: u64 = 24_576;
const ROUTER_BYTES: u64 = 196_608;
const CHECKSUMS_FILE: &str = "checksums.json";
const PLAN_FINGERPRINTS_FILE: &str = "plan_fingerprints.json";
const SMOKE_PLAN_FINGERPRINTS_FILE: &str = "smoke.plan_fingerprints.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactIndex {
    pub schema: String,
    pub schema_version: u32,
    pub format: String,
    pub model_family: String,
    pub mode: String,
    pub dry_run: bool,
    pub tensor_count: usize,
    pub source_total_bytes: u64,
    pub artifact_total_bytes: u64,
    pub router_count: usize,
    pub entries: Vec<ArtifactIndexEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactIndexEntry {
    pub source_tensor_name: String,
    pub structural_name: String,
    pub block: Option<usize>,
    pub slot: Option<usize>,
    pub kind: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub byte_len: u64,
    pub source_checksum: Option<String>,
    /// Fingerprint of `source_tensor_name`, `byte_len`, and `quant_policy_applied`.
    /// Lowercase hex with no scheme prefix. This is not a payload sha256.
    pub plan_fingerprint: String,
    pub quant_policy_applied: String,
    pub artifact_path: String,
    pub artifact_offset: u64,
    pub protected: bool,
    pub protected_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarningRecord {
    pub category: String,
    pub tensor: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureRecord {
    pub category: String,
    pub tensor: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationReport {
    pub status: String,
    pub source_tensor_count: usize,
    pub artifact_tensor_count: usize,
    pub router_count: usize,
    pub protected_router_violations: usize,
    pub protected_norm_violations: usize,
    pub expert_association_count: usize,
    pub unknown_unresolved_warning_count: usize,
    /// Independently verified plan-fingerprint matches (name/length/policy).
    /// This is not payload-digest coverage.
    pub plan_fingerprint_coverage: String,
    pub source_total_bytes: u64,
    pub artifact_total_bytes: u64,
    pub byte_accounting_result: String,
    pub failures: Vec<FailureRecord>,
    pub warnings: Vec<WarningRecord>,
}

pub struct ConvertOptions<'a> {
    pub checkpoint: Option<&'a Path>,
    pub manifest: &'a Path,
    pub output_root: &'a Path,
    pub format: &'a str,
    pub protect_routers: bool,
    pub protect_norms: bool,
    pub dry_run: bool,
}

pub struct SmokeOptions<'a> {
    pub checkpoint: Option<&'a Path>,
    pub manifest: &'a Path,
    pub block: usize,
    pub include_embedding: bool,
    pub include_final_norm: bool,
    pub output_root: &'a Path,
    pub dry_run: bool,
}

pub fn validate_ingest_path(
    manifest_path: &Path,
    checkpoint: Option<&Path>,
) -> Result<DissectManifest> {
    let manifest_bytes = fs::read(manifest_path).map_err(|e| AiOzempicError::ManifestIo {
        path: manifest_path.display().to_string(),
        source: e,
    })?;
    let manifest = parse_manifest_bytes(&manifest_bytes, &manifest_path.display().to_string())?;
    validate_grok1_manifest_identity(&manifest)?;

    if let Some(checkpoint) = checkpoint {
        if !checkpoint.exists() {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "checkpoint path does not exist: {}",
                checkpoint.display()
            )));
        }
        if !checkpoint.is_dir() {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "checkpoint path is not a directory: {}",
                checkpoint.display()
            )));
        }
        validate_checkpoint_checksums(checkpoint)?;
    }

    Ok(manifest)
}

pub fn convert_grok1(options: ConvertOptions<'_>) -> Result<ArtifactIndex> {
    convert_grok1_inner(options, false)
}

/// Run the metadata emitter and write a byte receipt for this run's outputs.
pub fn convert_grok1_with_receipt(options: ConvertOptions<'_>) -> Result<ArtifactIndex> {
    convert_grok1_inner(options, true)
}

fn convert_grok1_inner(options: ConvertOptions<'_>, emit_receipt: bool) -> Result<ArtifactIndex> {
    validate_ingest_path(options.manifest, options.checkpoint)?;
    reject_manifest_alias(
        options.manifest,
        &options.output_root.join("artifact.receipt.json"),
        "receipt output",
    )?;
    if options.format != GROK1_ARTIFACT_FORMAT {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "unsupported Grok-1 artifact format: got {}, expected {}",
            options.format, GROK1_ARTIFACT_FORMAT
        )));
    }
    let warnings = planned_warnings();
    let entries = planned_grok1_entries(options.protect_routers, options.protect_norms, None)?;
    validate_full_expected_entries(&entries, options.protect_routers, options.protect_norms)?;
    let index = build_index("full", options.format, options.dry_run, entries);
    write_conversion_outputs(
        options.output_root,
        options.manifest,
        &index,
        &warnings,
        emit_receipt,
    )?;
    Ok(index)
}

pub fn smoke_grok1(options: SmokeOptions<'_>) -> Result<ArtifactIndex> {
    smoke_grok1_inner(options, false)
}

/// Run the metadata emitter and write a byte receipt for this run's outputs.
pub fn smoke_grok1_with_receipt(options: SmokeOptions<'_>) -> Result<ArtifactIndex> {
    smoke_grok1_inner(options, true)
}

fn smoke_grok1_inner(options: SmokeOptions<'_>, emit_receipt: bool) -> Result<ArtifactIndex> {
    validate_ingest_path(options.manifest, options.checkpoint)?;
    reject_manifest_alias(
        options.manifest,
        &options.output_root.join("smoke.receipt.json"),
        "receipt output",
    )?;
    if options.block >= GROK1_BLOCK_COUNT as usize {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "smoke block {} is outside Grok-1 range 0..{}",
            options.block, GROK1_BLOCK_COUNT
        )));
    }

    let selected = SmokeSelection {
        block: options.block,
        include_embedding: options.include_embedding,
        include_final_norm: options.include_final_norm,
    };
    let entries = planned_grok1_entries(true, true, Some(selected))?;
    validate_smoke_entries(
        &entries,
        options.block,
        options.include_embedding,
        options.include_final_norm,
    )?;
    let index = build_index("smoke", GROK1_ARTIFACT_FORMAT, options.dry_run, entries);
    write_smoke_outputs(
        options.output_root,
        &index,
        &planned_warnings(),
        emit_receipt,
    )?;
    Ok(index)
}

/// Validate a converted `saaq-g1-v0` index.
///
/// `plan_fingerprints` is an optional sidecar of name → plan fingerprint
/// (name/length/policy hex). Matching it is not payload-digest coverage.
pub fn validate_grok1_artifact(
    manifest: &Path,
    artifact_index: &Path,
    plan_fingerprints: Option<&Path>,
    output_root: Option<&Path>,
    strict_router_protection: bool,
) -> Result<ValidationReport> {
    let source_manifest = validate_ingest_path(manifest, None)?;
    validate_grok1_manifest_identity(&source_manifest)?;

    let index_bytes = fs::read(artifact_index)?;
    let index: ArtifactIndex = serde_json::from_slice(&index_bytes).map_err(|e| {
        AiOzempicError::ArtifactValidation(format!(
            "failed to parse artifact index {}: {e}",
            artifact_index.display()
        ))
    })?;

    let plan_fingerprint_map = if let Some(path) = plan_fingerprints {
        Some(load_checksums_file(path)?)
    } else {
        None
    };

    let expected_entries = expected_full_entry_map()?;
    let report = build_validation_report(
        &index,
        GROK1_ARTIFACT_FORMAT,
        strict_router_protection,
        true,
        Some(&expected_entries),
        plan_fingerprint_map.as_ref(),
    );
    if let Some(dir) = output_root {
        write_validation_outputs(dir, &report)?;
    }
    if report.status != "PASS" {
        let mut message = format!(
            "Grok-1 artifact validation failed with {} failure(s)",
            report.failures.len()
        );
        if output_root.is_some() {
            message.push_str("; see validation.report.json");
        } else if let Some(first) = report.failures.first() {
            message.push_str(&format!(
                "; first failure [{}] {}. rerun with --output-root to write validation.report.json",
                first.category, first.message
            ));
        }
        return Err(AiOzempicError::ArtifactValidation(message));
    }
    Ok(report)
}

fn reject_manifest_alias(manifest: &Path, output: &Path, description: &str) -> Result<()> {
    match output.canonicalize() {
        Ok(path) if path == manifest.canonicalize()? => {
            Err(AiOzempicError::ArtifactValidation(format!(
                "input manifest aliases the {description}: {}",
                output.display()
            )))
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn validate_grok1_manifest_identity(manifest: &DissectManifest) -> Result<()> {
    if manifest.model.family != "grok-1" {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "expected manifest model.family grok-1, got {}",
            manifest.model.family
        )));
    }
    Ok(())
}

fn validate_checkpoint_checksums(checkpoint: &Path) -> Result<()> {
    let checksums = checkpoint.join(CHECKSUMS_FILE);
    if !checksums.exists() {
        return Ok(());
    }
    let checkpoint_root = checkpoint.canonicalize().map_err(|e| {
        AiOzempicError::ArtifactValidation(format!(
            "failed to canonicalize checkpoint root {}: {e}",
            checkpoint.display()
        ))
    })?;
    let map = load_checksums_file(&checksums)?;
    for (relative, expected) in map {
        let path = resolve_checkpoint_checksum_entry_path(checkpoint, &relative)?;
        let canonical_path = path.canonicalize().map_err(|e| {
            AiOzempicError::ArtifactValidation(format!(
                "failed to canonicalize checksum entry {}: {e}",
                path.display()
            ))
        })?;
        if !canonical_path.starts_with(&checkpoint_root) {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "checksum entry resolves outside checkpoint root: {}",
                path.display()
            )));
        }
        if !canonical_path.is_file() {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "checksum entry references missing file: {}",
                path.display()
            )));
        }
        let actual = sha256_file(&canonical_path)?;
        if normalize_checksum(&expected) != actual {
            return Err(AiOzempicError::ArtifactValidation(format!(
                "checksum mismatch for {}: expected {}, got sha256:{}",
                path.display(),
                expected,
                actual
            )));
        }
    }
    Ok(())
}

fn load_checksums_file(path: &Path) -> Result<BTreeMap<String, String>> {
    let bytes = fs::read(path)?;
    serde_json::from_slice(&bytes).map_err(|e| {
        AiOzempicError::ArtifactValidation(format!(
            "failed to parse checksum map {}: {e}",
            path.display()
        ))
    })
}

fn sha256_file(path: &Path) -> Result<String> {
    Ok(file_digest(path)?.1)
}

fn file_digest(path: &Path) -> Result<(u64, String)> {
    let mut file = fs::File::open(path)?;
    let mut byte_count = 0;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        byte_count += read as u64;
        hasher.update(&buf[..read]);
    }
    Ok((byte_count, hex_lower(&hasher.finalize())))
}

/// Lowercase hex for a digest.
///
/// `sha2` 0.11 returns `hybrid_array::Array`, which does not implement
/// `LowerHex`, so the old `format!("{:x}", …)` no longer compiles. Formatting the
/// bytes directly keeps the output byte-for-byte identical to what 0.10 produced,
/// which matters because these strings are written into GOZ1 artifact indexes and
/// compared against previously recorded checksums.
fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        // Infallible for String; the Result exists only to satisfy the trait.
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn normalize_checksum(value: &str) -> String {
    let lower = value.to_ascii_lowercase();
    lower.strip_prefix("sha256:").unwrap_or(&lower).to_string()
}

/// True when a value is dressed as a content digest (`sha256:…`).
/// Plan fingerprints must not use that prefix; stripping it would restore
/// the self-compare-as-sha256 theater this field was renamed to end.
fn has_content_digest_prefix(value: &str) -> bool {
    let lower = value.trim().to_ascii_lowercase();
    lower.starts_with("sha256:") || lower.starts_with("sha-256:")
}

fn push_plan_fingerprint_failures(
    failures: &mut Vec<FailureRecord>,
    tensor: &str,
    actual: &str,
    expected: &str,
    context: &str,
) {
    if has_content_digest_prefix(actual) || has_content_digest_prefix(expected) {
        failures.push(failure(
            "plan_fingerprint_kind_mismatch",
            Some(tensor.to_string()),
            format!(
                "{context}: plan_fingerprint is a name/length/policy fingerprint, not a payload digest; refuse sha256: prefix (expected {expected}, got {actual})"
            ),
        ));
        return;
    }
    if !actual.eq_ignore_ascii_case(expected) {
        failures.push(failure(
            "plan_fingerprint_mismatch",
            Some(tensor.to_string()),
            format!("{context}: expected plan fingerprint {expected}, got {actual}"),
        ));
    }
}

fn resolve_checkpoint_checksum_entry_path(checkpoint: &Path, relative: &str) -> Result<PathBuf> {
    let relative_path = Path::new(relative);
    if relative_path.is_absolute()
        || relative_path
            .components()
            .any(|component| matches!(component, Component::ParentDir | Component::Prefix(_)))
    {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "illegal path traversal or absolute path in checksum relative path: {relative}"
        )));
    }
    Ok(checkpoint.join(relative_path))
}

#[derive(Clone, Copy)]
struct SmokeSelection {
    block: usize,
    include_embedding: bool,
    include_final_norm: bool,
}

fn planned_grok1_entries(
    protect_routers: bool,
    protect_norms: bool,
    selection: Option<SmokeSelection>,
) -> Result<Vec<ArtifactIndexEntry>> {
    let mut entries = Vec::new();
    let mut offset = 0u64;

    let include_embedding = selection.map(|s| s.include_embedding).unwrap_or(true);
    if include_embedding {
        push_entry(
            &mut entries,
            &mut offset,
            TensorPlan::new(
                "embedding.slot_00.token_embedding",
                "embedding.slot_00.token_embedding",
                None,
                Some(0),
                "token_embedding",
                "f32",
                vec![131_072, GROK1_HIDDEN_DIM],
                EMBEDDING_BYTES,
                "candidate_saaq_embedding",
                false,
                None,
            ),
        );
    }

    let block_range: Vec<usize> = if let Some(selection) = selection {
        vec![selection.block]
    } else {
        (0..GROK1_BLOCK_COUNT as usize).collect()
    };

    for block in block_range {
        push_block_entries(
            &mut entries,
            &mut offset,
            block,
            protect_routers,
            protect_norms,
        );
    }

    let include_final_norm = selection.map(|s| s.include_final_norm).unwrap_or(true);
    if include_final_norm {
        push_entry(
            &mut entries,
            &mut offset,
            TensorPlan::new(
                "final_norm.slot_00.final_norm",
                "final_norm.slot_00.final_norm",
                None,
                Some(0),
                "final_norm",
                "f32",
                vec![GROK1_HIDDEN_DIM],
                FINAL_NORM_BYTES,
                "passthrough_f32_norm",
                protect_norms,
                protect_norms.then_some("final norm protected by policy"),
            ),
        );
    }

    Ok(entries)
}

fn push_block_entries(
    entries: &mut Vec<ArtifactIndexEntry>,
    offset: &mut u64,
    block: usize,
    protect_routers: bool,
    protect_norms: bool,
) {
    let prefix = format!("block_{block:03}");
    // Slots 00..=06 come from the shared table (GH #106). This used to be a
    // hardcoded copy whose slots 00 and 02 read `moe_expert.unresolved`, while
    // the canonical structural manifest had already resolved them to `.gate`
    // and `.up`.
    for bs in GROK1_BLOCK_SLOTS.iter().filter(|s| s.is_int8) {
        let (slot, kind, shape, bytes) = (bs.slot, bs.kind, bs.shape.to_vec(), bs.bytes);
        let policy = OperationKind::for_ternary_source_dtype("int8")
            .expect("int8 expert/attn slots are already quantized")
            .as_str();
        push_entry(
            entries,
            offset,
            TensorPlan::new(
                &format!("{prefix}.slot_{slot:02}.{kind}"),
                &format!("{prefix}.slot_{slot:02}.{kind}"),
                Some(block),
                Some(slot),
                kind,
                "int8",
                shape,
                bytes,
                policy,
                false,
                None,
            ),
        );
    }

    for slot in 7..=10 {
        push_entry(
            entries,
            offset,
            TensorPlan::new(
                &format!("{prefix}.slot_{slot:02}.block_norm"),
                &format!("{prefix}.slot_{slot:02}.block_norm"),
                Some(block),
                Some(slot),
                "block_norm",
                "f32",
                vec![GROK1_HIDDEN_DIM],
                NORM_BYTES,
                "passthrough_f32_norm",
                protect_norms,
                protect_norms.then_some("block norm protected by policy"),
            ),
        );
    }

    push_entry(
        entries,
        offset,
        TensorPlan::new(
            &format!("{prefix}.slot_11.router"),
            &format!("{prefix}.slot_11.router"),
            Some(block),
            Some(11),
            "router",
            "f32",
            GROK1_ROUTER_SHAPE.to_vec(),
            ROUTER_BYTES,
            "passthrough_f32_router",
            protect_routers,
            protect_routers.then_some("router protected by policy"),
        ),
    );
}

struct TensorPlan<'a> {
    source_tensor_name: &'a str,
    structural_name: &'a str,
    block: Option<usize>,
    slot: Option<usize>,
    kind: &'a str,
    dtype: &'a str,
    shape: Vec<usize>,
    byte_len: u64,
    quant_policy_applied: &'a str,
    protected: bool,
    protected_reason: Option<&'a str>,
}

impl<'a> TensorPlan<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        source_tensor_name: &'a str,
        structural_name: &'a str,
        block: Option<usize>,
        slot: Option<usize>,
        kind: &'a str,
        dtype: &'a str,
        shape: Vec<usize>,
        byte_len: u64,
        quant_policy_applied: &'a str,
        protected: bool,
        protected_reason: Option<&'a str>,
    ) -> Self {
        Self {
            source_tensor_name,
            structural_name,
            block,
            slot,
            kind,
            dtype,
            shape,
            byte_len,
            quant_policy_applied,
            protected,
            protected_reason,
        }
    }
}

fn push_entry(entries: &mut Vec<ArtifactIndexEntry>, offset: &mut u64, plan: TensorPlan<'_>) {
    let plan_fingerprint = plan_fingerprint(
        plan.source_tensor_name,
        plan.byte_len,
        plan.quant_policy_applied,
    );
    entries.push(ArtifactIndexEntry {
        source_tensor_name: plan.source_tensor_name.to_string(),
        structural_name: plan.structural_name.to_string(),
        block: plan.block,
        slot: plan.slot,
        kind: plan.kind.to_string(),
        dtype: plan.dtype.to_string(),
        shape: plan.shape,
        byte_len: plan.byte_len,
        source_checksum: None,
        plan_fingerprint,
        quant_policy_applied: plan.quant_policy_applied.to_string(),
        artifact_path: "artifact.saaq-g1-v0.meta".to_string(),
        artifact_offset: *offset,
        protected: plan.protected,
        protected_reason: plan.protected_reason.map(str::to_string),
    });
    *offset += plan.byte_len;
}

/// Hash of name, planned byte length, and quant policy. Not a payload digest.
fn plan_fingerprint(name: &str, byte_len: u64, policy: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(name.as_bytes());
    hasher.update(byte_len.to_le_bytes());
    hasher.update(policy.as_bytes());
    hex_lower(&hasher.finalize())
}

fn build_index(
    mode: &str,
    format: &str,
    dry_run: bool,
    entries: Vec<ArtifactIndexEntry>,
) -> ArtifactIndex {
    let source_total_bytes = entries.iter().map(|entry| entry.byte_len).sum();
    let router_count = entries
        .iter()
        .filter(|entry| entry.kind == "router")
        .count();
    ArtifactIndex {
        schema: ARTIFACT_INDEX_SCHEMA.to_string(),
        schema_version: 1,
        format: format.to_string(),
        model_family: "grok-1".to_string(),
        mode: mode.to_string(),
        dry_run,
        tensor_count: entries.len(),
        source_total_bytes,
        artifact_total_bytes: source_total_bytes,
        router_count,
        entries,
    }
}

fn validate_full_expected_entries(
    entries: &[ArtifactIndexEntry],
    require_router_protection: bool,
    require_norm_protection: bool,
) -> Result<()> {
    if entries.len() != GROK1_TENSOR_TOTAL {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "expected {} tensors before writing final success, got {}",
            GROK1_TENSOR_TOTAL,
            entries.len()
        )));
    }
    let index = build_index("full", GROK1_ARTIFACT_FORMAT, true, entries.to_vec());
    let expected_entries = expected_full_entry_map()?;
    let report = build_validation_report(
        &index,
        GROK1_ARTIFACT_FORMAT,
        require_router_protection,
        require_norm_protection,
        Some(&expected_entries),
        None,
    );
    if report.status != "PASS" {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "planned full artifact failed internal validation: {:?}",
            report.failures
        )));
    }
    Ok(())
}

#[derive(Default)]
struct BlockCounts {
    tensors: usize,
    expert_families: usize,
    routers: usize,
    norms: usize,
    projections: usize,
}

impl BlockCounts {
    fn record(&mut self, entry: &ArtifactIndexEntry) {
        self.tensors += 1;
        self.expert_families += usize::from(entry.kind.starts_with("moe_expert"));
        self.routers += usize::from(entry.kind == "router");
        self.norms += usize::from(entry.kind == "block_norm");
        self.projections += usize::from(entry.kind.starts_with("attn_proj_i8"));
    }

    fn validate(&self, block: usize, failures: &mut Vec<FailureRecord>) {
        let mut check = |category: &str, label: &str, expected: usize, actual: usize| {
            if actual != expected {
                failures.push(failure(
                    category,
                    None,
                    format!("block_{block:03} expected {expected} {label}, got {actual}"),
                ));
            }
        };
        check(
            "missing_tensor",
            "tensors",
            GROK1_BLOCK_TENSORS,
            self.tensors,
        );
        check(
            "expert_family_missing",
            "expert families",
            GROK1_EXPERT_FAMILIES_PER_BLOCK,
            self.expert_families,
        );
        check("router_count_mismatch", "router", 1, self.routers);
        check(
            "missing_tensor",
            "block norms",
            GROK1_NORMS_PER_BLOCK,
            self.norms,
        );
        check(
            "missing_tensor",
            "attention projection (attn_proj_i8) tensors",
            GROK1_UNKNOWN_DENSE_PER_BLOCK,
            self.projections,
        );
    }
}

fn validate_smoke_entries(
    entries: &[ArtifactIndexEntry],
    block: usize,
    include_embedding: bool,
    include_final_norm: bool,
) -> Result<()> {
    let mut counts = BlockCounts::default();
    for entry in entries.iter().filter(|entry| entry.block == Some(block)) {
        counts.record(entry);
    }
    if counts.tensors != GROK1_BLOCK_TENSORS {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "smoke block_{block:03} tensor count mismatch: expected {}, got {}",
            GROK1_BLOCK_TENSORS, counts.tensors
        )));
    }
    if include_embedding
        && !entries
            .iter()
            .any(|entry| entry.source_tensor_name == "embedding.slot_00.token_embedding")
    {
        return Err(AiOzempicError::ArtifactValidation(
            "smoke run requested embedding but it is absent from smoke index".to_string(),
        ));
    }
    if include_final_norm
        && !entries
            .iter()
            .any(|entry| entry.source_tensor_name == "final_norm.slot_00.final_norm")
    {
        return Err(AiOzempicError::ArtifactValidation(
            "smoke run requested final norm but it is absent from smoke index".to_string(),
        ));
    }
    let router_count = counts.routers;
    if router_count != 1 {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "smoke block_{block:03} router count mismatch: expected 1, got {router_count}"
        )));
    }
    let expert_families = counts.expert_families;
    if expert_families != GROK1_EXPERT_FAMILIES_PER_BLOCK {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "smoke block_{block:03} expert family count mismatch: expected {}, got {}",
            GROK1_EXPERT_FAMILIES_PER_BLOCK, expert_families
        )));
    }
    Ok(())
}

fn build_validation_report(
    index: &ArtifactIndex,
    expected_format: &str,
    require_router_protection: bool,
    require_norm_protection: bool,
    expected_entries: Option<&BTreeMap<String, ArtifactIndexEntry>>,
    plan_fingerprints: Option<&BTreeMap<String, String>>,
) -> ValidationReport {
    let mut failures = Vec::new();
    let warnings = planned_warnings();
    let mut duplicates = BTreeSet::new();
    let mut actual_names = BTreeSet::new();

    // Full indexes must account for missing blocks. Smoke reports only
    // validate observed blocks. Keep both in ascending diagnostic order.
    let full = index.mode == "full";
    let mut blocks = BTreeMap::<usize, BlockCounts>::new();
    if full {
        for block in 0..GROK1_BLOCK_COUNT as usize {
            blocks.insert(block, BlockCounts::default());
        }
    }
    for entry in &index.entries {
        if let Some(block) = entry.block
            && (!full || block < GROK1_BLOCK_COUNT as usize)
        {
            blocks.entry(block).or_default().record(entry);
        }
        if !actual_names.insert(&entry.source_tensor_name) {
            duplicates.insert(entry.source_tensor_name.clone());
        }
    }
    for duplicate in duplicates {
        failures.push(failure(
            "duplicate_tensor",
            Some(duplicate),
            "artifact index contains duplicate tensor entry",
        ));
    }

    if index.schema != ARTIFACT_INDEX_SCHEMA {
        failures.push(failure(
            "schema_mismatch",
            None,
            format!(
                "artifact index schema must be {ARTIFACT_INDEX_SCHEMA}, got {}",
                index.schema
            ),
        ));
    }
    if index.schema_version != 1 {
        failures.push(failure(
            "schema_version_mismatch",
            None,
            format!(
                "artifact index schema_version must be 1, got {}",
                index.schema_version
            ),
        ));
    }
    if index.format != expected_format {
        failures.push(failure(
            "format_mismatch",
            None,
            format!(
                "artifact index format must be {expected_format}, got {}",
                index.format
            ),
        ));
    }
    if index.model_family != "grok-1" {
        failures.push(failure(
            "manifest_artifact_mismatch",
            None,
            "artifact index model_family is not grok-1",
        ));
    }
    if full && index.entries.len() != GROK1_TENSOR_TOTAL {
        failures.push(failure(
            "missing_tensor",
            None,
            format!(
                "full artifact must contain exactly {GROK1_TENSOR_TOTAL} tensors, got {}",
                index.entries.len()
            ),
        ));
    }
    match index.mode.as_str() {
        "full" | "smoke" => {}
        other => failures.push(failure(
            "mode_mismatch",
            None,
            format!("artifact index mode must be full or smoke, got {other}"),
        )),
    }
    if index.tensor_count != index.entries.len() {
        failures.push(failure(
            "count_mismatch",
            None,
            format!(
                "artifact index tensor_count {} does not match {} entries",
                index.tensor_count,
                index.entries.len()
            ),
        ));
    }
    if let Some(expected_entries) = expected_entries {
        let expected_names: BTreeSet<_> = expected_entries.keys().collect();
        for &missing in expected_names.difference(&actual_names) {
            failures.push(failure(
                "missing_tensor",
                Some(missing.clone()),
                "expected tensor is missing from artifact index",
            ));
        }
        for &unexpected in actual_names.difference(&expected_names) {
            failures.push(failure(
                "manifest_artifact_mismatch",
                Some(unexpected.clone()),
                "artifact index tensor is not part of the Grok-1 source inventory",
            ));
        }
        for entry in &index.entries {
            let Some(expected) = expected_entries.get(&entry.source_tensor_name) else {
                continue;
            };
            if entry.structural_name != expected.structural_name
                || entry.block != expected.block
                || entry.slot != expected.slot
                || entry.kind != expected.kind
                || entry.quant_policy_applied != expected.quant_policy_applied
            {
                failures.push(failure(
                    "manifest_artifact_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!(
                        "expected structural_name {} block {:?} slot {:?} kind {} policy {}, got structural_name {} block {:?} slot {:?} kind {} policy {}",
                        expected.structural_name,
                        expected.block,
                        expected.slot,
                        expected.kind,
                        expected.quant_policy_applied,
                        entry.structural_name,
                        entry.block,
                        entry.slot,
                        entry.kind,
                        entry.quant_policy_applied
                    ),
                ));
            }
            if entry.dtype != expected.dtype {
                failures.push(failure(
                    "dtype_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!("expected dtype {}, got {}", expected.dtype, entry.dtype),
                ));
            }
            if entry.shape != expected.shape {
                failures.push(failure(
                    "shape_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!("expected shape {:?}, got {:?}", expected.shape, entry.shape),
                ));
            }
            if entry.byte_len != expected.byte_len {
                failures.push(failure(
                    "byte_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!(
                        "expected byte length {}, got {}",
                        expected.byte_len, entry.byte_len
                    ),
                ));
            }
            if entry.artifact_path != expected.artifact_path {
                failures.push(failure(
                    "artifact_location_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!(
                        "expected artifact_path {}, got {}",
                        expected.artifact_path, entry.artifact_path
                    ),
                ));
            }
            if entry.artifact_offset != expected.artifact_offset {
                failures.push(failure(
                    "artifact_location_mismatch",
                    Some(entry.source_tensor_name.clone()),
                    format!(
                        "expected artifact_offset {}, got {}",
                        expected.artifact_offset, entry.artifact_offset
                    ),
                ));
            }
            push_plan_fingerprint_failures(
                &mut failures,
                &entry.source_tensor_name,
                &entry.plan_fingerprint,
                &expected.plan_fingerprint,
                "artifact index",
            );
        }
    }

    let routers: Vec<_> = index
        .entries
        .iter()
        .filter(|entry| entry.kind == "router")
        .collect();
    let expected_routers = if index.mode == "smoke" {
        1
    } else {
        GROK1_BLOCK_COUNT as usize
    };
    if routers.len() != expected_routers {
        failures.push(failure(
            "router_count_mismatch",
            None,
            format!("expected {expected_routers} routers, got {}", routers.len()),
        ));
    }
    if index.router_count != routers.len() {
        failures.push(failure(
            "count_mismatch",
            None,
            format!(
                "artifact index router_count {} does not match {} router entries",
                index.router_count,
                routers.len()
            ),
        ));
    }
    let mut protected_router_violations = 0usize;
    for router in &routers {
        if router.dtype != "f32" {
            failures.push(failure(
                "dtype_mismatch",
                Some(router.source_tensor_name.clone()),
                "router must remain f32",
            ));
        }
        if router.shape != GROK1_ROUTER_SHAPE {
            failures.push(failure(
                "shape_mismatch",
                Some(router.source_tensor_name.clone()),
                "router must remain shape (6144, 8)",
            ));
        }
        if router.quant_policy_applied != "passthrough_f32_router" {
            protected_router_violations += 1;
            failures.push(failure(
                "router_policy_violation",
                Some(router.source_tensor_name.clone()),
                "router must remain pass-through/f32",
            ));
        } else if require_router_protection && !router.protected {
            protected_router_violations += 1;
            failures.push(failure(
                "router_policy_violation",
                Some(router.source_tensor_name.clone()),
                "router must be protected when strict router protection is enabled",
            ));
        }
    }

    let mut protected_norm_violations = 0usize;
    for norm in index
        .entries
        .iter()
        .filter(|entry| entry.kind == "block_norm" || entry.kind == "final_norm")
    {
        if norm.dtype != "f32" {
            failures.push(failure(
                "dtype_mismatch",
                Some(norm.source_tensor_name.clone()),
                "norm tensors must remain f32",
            ));
        }
        if norm.quant_policy_applied != "passthrough_f32_norm" {
            protected_norm_violations += 1;
            failures.push(failure(
                "norm_policy_violation",
                Some(norm.source_tensor_name.clone()),
                "norm tensors must remain pass-through/f32",
            ));
        } else if require_norm_protection && !norm.protected {
            protected_norm_violations += 1;
            failures.push(failure(
                "norm_policy_violation",
                Some(norm.source_tensor_name.clone()),
                "norm tensors must be protected when strict norm protection is enabled",
            ));
        }
    }

    let mut expert_association_count = 0;
    for (block, counts) in blocks {
        counts.validate(block, &mut failures);
        expert_association_count += counts.expert_families * GROK1_EXPERT_COUNT as usize;
    }

    let source_total_bytes: u64 = index.entries.iter().map(|entry| entry.byte_len).sum();
    if index.source_total_bytes != source_total_bytes {
        failures.push(failure(
            "count_mismatch",
            None,
            format!(
                "artifact index source_total_bytes {} does not match recomputed {}",
                index.source_total_bytes, source_total_bytes
            ),
        ));
    }
    if source_total_bytes != index.artifact_total_bytes {
        failures.push(failure(
            "byte_mismatch",
            None,
            format!(
                "source byte accounting {source_total_bytes} != artifact byte accounting {}",
                index.artifact_total_bytes
            ),
        ));
    }
    if full && source_total_bytes != GROK1_TENSOR_TOTAL_BYTES {
        failures.push(failure(
            "byte_mismatch",
            None,
            format!(
                "full raw source bytes must be {GROK1_TENSOR_TOTAL_BYTES}, got {source_total_bytes}"
            ),
        ));
    }

    let independent_covered = match expected_entries {
        Some(expected_entries) => index
            .entries
            .iter()
            .filter(|entry| {
                expected_entries
                    .get(&entry.source_tensor_name)
                    .is_some_and(|expected| {
                        !has_content_digest_prefix(&entry.plan_fingerprint)
                            && !has_content_digest_prefix(&expected.plan_fingerprint)
                            && entry
                                .plan_fingerprint
                                .eq_ignore_ascii_case(&expected.plan_fingerprint)
                    })
            })
            .count(),
        None => index
            .entries
            .iter()
            .filter(|entry| {
                !entry.plan_fingerprint.is_empty()
                    && !has_content_digest_prefix(&entry.plan_fingerprint)
            })
            .count(),
    };
    if let Some(sidecar) = plan_fingerprints {
        for entry in &index.entries {
            match sidecar.get(&entry.source_tensor_name) {
                Some(expected) => {
                    push_plan_fingerprint_failures(
                        &mut failures,
                        &entry.source_tensor_name,
                        &entry.plan_fingerprint,
                        expected,
                        "plan_fingerprints sidecar",
                    );
                }
                None => failures.push(failure(
                    "plan_fingerprint_missing",
                    Some(entry.source_tensor_name.clone()),
                    "plan_fingerprints file is missing this tensor entry",
                )),
            }
        }
        for unexpected in sidecar.keys().filter(|name| !actual_names.contains(*name)) {
            failures.push(failure(
                "plan_fingerprint_mismatch",
                Some(unexpected.clone()),
                "plan_fingerprints file contains a tensor not present in artifact index",
            ));
        }
    }
    let plan_fingerprint_coverage = format!(
        "{independent_covered}/{} plan fingerprints (name/length/policy; not a payload digest)",
        index.entries.len()
    );

    ValidationReport {
        status: if failures.is_empty() { "PASS" } else { "FAIL" }.to_string(),
        source_tensor_count: if full {
            GROK1_TENSOR_TOTAL
        } else {
            index.entries.len()
        },
        artifact_tensor_count: index.entries.len(),
        router_count: routers.len(),
        protected_router_violations,
        protected_norm_violations,
        expert_association_count,
        unknown_unresolved_warning_count: warnings.len(),
        plan_fingerprint_coverage,
        source_total_bytes,
        artifact_total_bytes: index.artifact_total_bytes,
        byte_accounting_result: if source_total_bytes == index.artifact_total_bytes {
            "match"
        } else {
            "mismatch"
        }
        .to_string(),
        failures,
        warnings,
    }
}

fn failure(category: &str, tensor: Option<String>, message: impl Into<String>) -> FailureRecord {
    FailureRecord {
        category: category.to_string(),
        tensor,
        message: message.into(),
    }
}

fn planned_warnings() -> Vec<WarningRecord> {
    vec![
        WarningRecord {
            category: "attn_proj_i8_slot".to_string(),
            tensor: Some("*.slot_03/04/05/06".to_string()),
            message: "attention projection slots (attn_proj_i8.*) are wrapped as existing int8 payloads unless shape/dtype/count drift occurs".to_string(),
        },
    ]
}

const ARTIFACT_META_FILE: &str = "artifact.saaq-g1-v0.meta";

fn preflight_receipted_writes(
    output_root: &Path,
    receipt_path: &Path,
    emit_receipt: bool,
    dry_run: bool,
    files: &[&str],
) -> Result<()> {
    if !emit_receipt && !receipt_path.try_exists()? {
        return Ok(());
    }
    let shared_metadata = (!dry_run).then_some(ARTIFACT_META_FILE);
    for name in files.iter().copied().chain(shared_metadata) {
        preflight_existing_destination(&output_root.join(name))?;
    }
    Ok(())
}

fn preflight_existing_destination(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => receipt::check_write_destination(path, &metadata),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn write_conversion_outputs(
    output_root: &Path,
    manifest_path: &Path,
    index: &ArtifactIndex,
    warnings: &[WarningRecord],
    emit_receipt: bool,
) -> Result<()> {
    fs::create_dir_all(output_root)?;
    receipt::guard_shared_metadata(index.dry_run, &output_root.join("smoke.receipt.json"))?;
    let receipt_path = output_root.join("artifact.receipt.json");
    let manifest = "manifest.used.json";
    let manifest_copy = output_root.join(manifest);
    reject_manifest_alias(manifest_path, &manifest_copy, "manifest copy")?;
    let index_path = "artifact.index.json";
    let warning_path = "warnings.json";
    let emitted = [manifest, index_path, PLAN_FINGERPRINTS_FILE, warning_path];
    preflight_receipted_writes(
        output_root,
        &receipt_path,
        emit_receipt,
        index.dry_run,
        &emitted,
    )?;
    let summary = "conversion.summary.md";
    let summary_text = conversion_summary(index);
    let index_file = output_root.join(index_path);
    let permissions = receipt::clear_previous_output(
        &receipt_path,
        &output_root.join(summary),
        &index_file,
        &emitted,
        |path| {
            recognize_previous_summary(
                path,
                &index_file,
                &receipt_path,
                &summary_text,
                conversion_summary,
            )
        },
    )?;

    fs::copy(manifest_path, manifest_copy)?;
    write_json(index_file, index)?;
    write_json(
        output_root.join(PLAN_FINGERPRINTS_FILE),
        &plan_fingerprint_map(index),
    )?;
    write_json(output_root.join(warning_path), warnings)?;
    finish_metadata_outputs(
        output_root,
        index,
        emit_receipt.then_some(receipt_path),
        (summary, summary_text),
        permissions,
        emitted.to_vec(),
    )
}

fn write_smoke_outputs(
    output_root: &Path,
    index: &ArtifactIndex,
    warnings: &[WarningRecord],
    emit_receipt: bool,
) -> Result<()> {
    fs::create_dir_all(output_root)?;
    receipt::guard_shared_metadata(index.dry_run, &output_root.join("artifact.receipt.json"))?;
    let receipt_path = output_root.join("smoke.receipt.json");
    let index_path = "smoke.index.json";
    let warning_path = "smoke.warnings.json";
    let emitted = [index_path, SMOKE_PLAN_FINGERPRINTS_FILE, warning_path];
    preflight_receipted_writes(
        output_root,
        &receipt_path,
        emit_receipt,
        index.dry_run,
        &emitted,
    )?;
    let summary = "smoke.summary.md";
    let summary_text = smoke_summary(index);
    let index_file = output_root.join(index_path);
    let permissions = receipt::clear_previous_output(
        &receipt_path,
        &output_root.join(summary),
        &index_file,
        &emitted,
        |path| {
            recognize_previous_summary(
                path,
                &index_file,
                &receipt_path,
                &summary_text,
                smoke_summary,
            )
        },
    )?;

    write_json(index_file, index)?;
    write_json(
        output_root.join(SMOKE_PLAN_FINGERPRINTS_FILE),
        &plan_fingerprint_map(index),
    )?;
    write_json(output_root.join(warning_path), warnings)?;
    finish_metadata_outputs(
        output_root,
        index,
        emit_receipt.then_some(receipt_path),
        (summary, summary_text),
        permissions,
        emitted.to_vec(),
    )
}

fn recognize_previous_summary(
    path: &Path,
    index_path: &Path,
    receipt_path: &Path,
    incoming_summary: &str,
    render: fn(&ArtifactIndex) -> String,
) -> Result<()> {
    let existing = fs::read(path)?;
    let matches_summary = match read_previous_index(index_path)? {
        Some(index) => existing == render(&index).as_bytes(),
        None => existing == incoming_summary.as_bytes(),
    };
    if !matches_summary && !receipt::records_file(receipt_path, path)? {
        return Err(AiOzempicError::ArtifactValidation(format!(
            "existing file does not match the previous generated summary: {}; restore {} or use another output directory",
            path.display(),
            index_path.display()
        )));
    }
    Ok(())
}

fn read_previous_index(path: &Path) -> Result<Option<ArtifactIndex>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() => {
            Ok(serde_json::from_slice(&fs::read(path)?).ok())
        }
        Ok(_) => Err(AiOzempicError::ArtifactValidation(format!(
            "previous index is not a regular file: {}",
            path.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn finish_metadata_outputs(
    output_root: &Path,
    index: &ArtifactIndex,
    receipt_path: Option<PathBuf>,
    (summary_path, summary): (&'static str, String),
    permissions: receipt::OutputPermissions,
    mut emitted: Vec<&str>,
) -> Result<()> {
    if !index.dry_run {
        let meta = ARTIFACT_META_FILE;
        let meta_path = output_root.join(meta);
        fs::write(&meta_path, artifact_meta(index)).map_err(|error| {
            AiOzempicError::ArtifactValidation(format!(
                "could not write metadata {}: {error}",
                meta_path.display()
            ))
        })?;
        emitted.push(meta);
    }
    receipt::publish_summary(
        &output_root.join(summary_path),
        &summary,
        permissions.summary,
    )?;
    emitted.push(summary_path);
    if let Some(path) = receipt_path {
        let result = receipt::build(output_root, index.dry_run, &emitted)
            .and_then(|receipt| receipt::publish(&path, &receipt, permissions.receipt));
        if let Err(error) = result {
            fs::remove_file(output_root.join(summary_path)).map_err(|cleanup| {
                AiOzempicError::ArtifactValidation(format!(
                    "{error}; failed to remove incomplete run summary: {cleanup}"
                ))
            })?;
            return Err(error);
        }
    }
    Ok(())
}

fn write_validation_outputs(output_root: &Path, report: &ValidationReport) -> Result<()> {
    fs::create_dir_all(output_root)?;
    fs::write(
        output_root.join("validation.summary.md"),
        validation_summary(report),
    )?;
    write_json(output_root.join("validation.report.json"), report)?;
    write_json(
        output_root.join("validation.failures.json"),
        &report.failures,
    )?;
    write_json(
        output_root.join("validation.warnings.json"),
        &report.warnings,
    )?;
    Ok(())
}

fn plan_fingerprint_map(index: &ArtifactIndex) -> BTreeMap<String, String> {
    index
        .entries
        .iter()
        .map(|entry| {
            (
                entry.source_tensor_name.clone(),
                entry.plan_fingerprint.clone(),
            )
        })
        .collect()
}

fn expected_full_entry_map() -> Result<BTreeMap<String, ArtifactIndexEntry>> {
    Ok(planned_grok1_entries(false, false, None)?
        .into_iter()
        .map(|entry| (entry.source_tensor_name.clone(), entry))
        .collect())
}

fn write_json<T: Serialize + ?Sized>(path: PathBuf, value: &T) -> Result<()> {
    let body = serde_json::to_string_pretty(value).map_err(|e| {
        AiOzempicError::ArtifactValidation(format!("failed to serialize {}: {e}", path.display()))
    })?;
    fs::write(path, format!("{body}\n"))?;
    Ok(())
}

fn artifact_meta(index: &ArtifactIndex) -> String {
    let mut body = String::from("# ai-ozempic metadata-only artifact\n");
    for entry in &index.entries {
        body.push_str(&format!(
            "{}\t{}\t{}\t{}\n",
            entry.artifact_offset, entry.byte_len, entry.dtype, entry.source_tensor_name
        ));
    }
    body
}

fn conversion_summary(index: &ArtifactIndex) -> String {
    let router_total = index
        .entries
        .iter()
        .filter(|entry| entry.kind == "router")
        .count();
    let protected_routers = index
        .entries
        .iter()
        .filter(|entry| entry.kind == "router" && entry.protected)
        .count();
    let norm_total = index
        .entries
        .iter()
        .filter(|entry| entry.kind == "block_norm" || entry.kind == "final_norm")
        .count();
    let protected_norms = index
        .entries
        .iter()
        .filter(|entry| {
            (entry.kind == "block_norm" || entry.kind == "final_norm") && entry.protected
        })
        .count();
    format!(
        "# Grok-1 conversion summary\n\n- status: PASS\n- mode: {}\n- dry_run: {}\n- format: {}\n- tensor_count: {}\n- router_count: {}\n- source_total_bytes: {}\n- artifact_total_bytes: {}\n- f32_tensors: {}\n- int8_tensors: {}\n- protected routers: {protected_routers}/{router_total}\n- protected norms: {protected_norms}/{norm_total}\n- int8 wrapping policy: expert and unknown tensors are wrapped with metadata.\n",
        index.mode,
        index.dry_run,
        index.format,
        index.tensor_count,
        index.router_count,
        index.source_total_bytes,
        index.artifact_total_bytes,
        index
            .entries
            .iter()
            .filter(|entry| entry.dtype == "f32")
            .count(),
        index
            .entries
            .iter()
            .filter(|entry| entry.dtype == "int8")
            .count(),
    )
}

fn smoke_summary(index: &ArtifactIndex) -> String {
    let block = index
        .entries
        .iter()
        .find_map(|entry| entry.block)
        .unwrap_or(0);
    format!(
        "# Grok-1 smoke summary\n\n- status: PASS\n- block: block_{block:03}\n- dry_run: {}\n- tensor_count: {}\n- block_tensor_count: {}\n- router_count: {}\n- expert_families: {}\n- warnings: {}\n",
        index.dry_run,
        index.tensor_count,
        index
            .entries
            .iter()
            .filter(|entry| entry.block == Some(block))
            .count(),
        index.router_count,
        index
            .entries
            .iter()
            .filter(|entry| entry.kind.starts_with("moe_expert"))
            .count(),
        planned_warnings().len(),
    )
}

fn validation_summary(report: &ValidationReport) -> String {
    format!(
        "# Grok-1 artifact validation summary\n\n- status: {}\n- source tensor count: {}\n- artifact tensor count: {}\n- router count: {}\n- protected router violations: {}\n- protected norm violations: {}\n- expert association count: {}\n- unknown/unresolved warning count: {}\n- plan fingerprint coverage: {}\n- byte accounting result: {}\n- source total bytes: {}\n- artifact total bytes: {}\n- failure count: {}\n",
        report.status,
        report.source_tensor_count,
        report.artifact_tensor_count,
        report.router_count,
        report.protected_router_violations,
        report.protected_norm_violations,
        report.expert_association_count,
        report.unknown_unresolved_warning_count,
        report.plan_fingerprint_coverage,
        report.byte_accounting_result,
        report.source_total_bytes,
        report.artifact_total_bytes,
        report.failures.len(),
    )
}

#[cfg(test)]
mod receipt_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::manifest::GROK1_BASELINE_JSON;
    use serde_json::json;

    pub(super) fn temp_dir(name: &str) -> PathBuf {
        tempfile::Builder::new()
            .prefix(name)
            .tempdir()
            .expect("temporary artifact test directory")
            .keep()
    }

    pub(super) fn write_manifest(dir: &Path) -> PathBuf {
        let path = dir.join("manifest.json");
        fs::write(&path, GROK1_BASELINE_JSON).expect("manifest write");
        path
    }

    fn dry_convert(name: &str) -> (PathBuf, ArtifactIndex) {
        let dir = temp_dir(name);
        let manifest = write_manifest(&dir);
        let out = dir.join("out");
        let index = convert_grok1(ConvertOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: &out,
            format: GROK1_ARTIFACT_FORMAT,
            protect_routers: true,
            protect_norms: true,
            dry_run: true,
        })
        .expect("convert");
        (out, index)
    }

    fn full_validation_report(
        index: &ArtifactIndex,
        sidecar: Option<&BTreeMap<String, String>>,
    ) -> ValidationReport {
        let expected_entries = expected_full_entry_map().expect("expected entries");
        build_validation_report(
            index,
            GROK1_ARTIFACT_FORMAT,
            true,
            true,
            Some(&expected_entries),
            sidecar,
        )
    }

    #[test]
    fn hex_lower_matches_known_sha256_vectors() {
        // Guards the sha2 0.10 -> 0.11 migration: `{:x}` on the digest no longer
        // compiles, and these strings land in GOZ1 artifact indexes that get
        // compared against previously recorded checksums, so the encoding must
        // stay byte-identical.
        let mut h = Sha256::new();
        h.update(b"");
        assert_eq!(
            hex_lower(&h.finalize()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            hex_lower(&h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // Leading zero must be preserved as "0f", not truncated to "f".
        assert_eq!(hex_lower(&[0x0f, 0x00, 0xff]), "0f00ff");
    }

    #[test]
    fn ingest_rejects_version_mismatch() {
        let dir = temp_dir("bad_version");
        let path = dir.join("manifest.json");
        fs::write(
            &path,
            GROK1_BASELINE_JSON.replace("\"schema_version\": 1", "\"schema_version\": 99"),
        )
        .expect("manifest write");
        let err = validate_ingest_path(&path, None).expect_err("bad version must fail");
        assert!(err.to_string().contains("schema_version"));
    }

    #[test]
    fn convert_writes_deterministic_full_index() {
        let dir = temp_dir("convert");
        let manifest = write_manifest(&dir);
        let out = dir.join("out");
        let index = convert_grok1(ConvertOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: &out,
            format: GROK1_ARTIFACT_FORMAT,
            protect_routers: true,
            protect_norms: true,
            dry_run: true,
        })
        .expect("convert");
        assert_eq!(index.tensor_count, GROK1_TENSOR_TOTAL);
        assert_eq!(index.router_count, GROK1_BLOCK_COUNT as usize);
        assert_eq!(index.source_total_bytes, GROK1_TENSOR_TOTAL_BYTES);
        assert!(out.join("artifact.index.json").is_file());
        assert!(out.join("conversion.summary.md").is_file());
        assert!(out.join("plan_fingerprints.json").is_file());
        assert!(!out.join("checksums.json").exists());
        assert!(out.join("warnings.json").is_file());
        assert!(!out.join("artifact.saaq-g1-v0.meta").exists());
    }

    #[test]
    fn plan_fingerprint_is_not_emitted_as_sha256_content_digest() {
        let (out, index) = dry_convert("plan_fingerprint_emit");
        let entry = index.entries.first().expect("entry");
        assert!(
            !entry.plan_fingerprint.starts_with("sha256:"),
            "plan_fingerprint must not use a sha256: prefix: {}",
            entry.plan_fingerprint
        );
        assert_eq!(
            entry.plan_fingerprint,
            plan_fingerprint(
                &entry.source_tensor_name,
                entry.byte_len,
                &entry.quant_policy_applied
            )
        );
        let raw = fs::read_to_string(out.join("artifact.index.json")).expect("index json");
        assert!(raw.contains("\"plan_fingerprint\""));
        assert!(!raw.contains("\"output_checksum\""));
        let parsed: serde_json::Value = serde_json::from_str(&raw).expect("index parse");
        let fp = parsed["entries"][0]["plan_fingerprint"]
            .as_str()
            .expect("plan_fingerprint string");
        assert!(!fp.to_ascii_lowercase().starts_with("sha256:"));
        let sidecar = fs::read_to_string(out.join(PLAN_FINGERPRINTS_FILE)).expect("sidecar");
        assert!(!sidecar.to_ascii_lowercase().contains("sha256:"));
    }

    #[test]
    fn validation_reports_plan_fingerprint_coverage_not_checksum() {
        let (_out, index) = dry_convert("plan_fingerprint_coverage");
        let sidecar = plan_fingerprint_map(&index);
        let report = full_validation_report(&index, Some(&sidecar));
        assert_eq!(report.status, "PASS");
        assert!(
            report
                .plan_fingerprint_coverage
                .contains("plan fingerprints (name/length/policy; not a payload digest)")
        );
        assert!(
            !report
                .plan_fingerprint_coverage
                .to_ascii_lowercase()
                .contains("sha256")
        );
        let report_json = serde_json::to_string(&report).expect("report json");
        assert!(report_json.contains("\"plan_fingerprint_coverage\""));
        assert!(!report_json.contains("\"checksum_coverage\""));
    }

    #[test]
    fn validation_rejects_sha256_prefix_as_kind_mismatch() {
        let (_out, mut theater) = dry_convert("plan_fingerprint_kind");
        let sidecar = plan_fingerprint_map(&theater);
        if let Some(entry) = theater.entries.first_mut() {
            entry.plan_fingerprint = format!("sha256:{}", entry.plan_fingerprint);
        }
        let report = full_validation_report(&theater, Some(&sidecar));
        assert_eq!(report.status, "FAIL");
        assert!(report.failures.iter().any(|failure| {
            failure.category == "plan_fingerprint_kind_mismatch"
                && failure.message.contains("not a payload digest")
        }));
        assert!(
            !report
                .failures
                .iter()
                .any(|failure| failure.category == "checksum_mismatch")
        );
    }

    #[test]
    fn smoke_selects_one_block_with_embedding_and_final_norm() {
        let dir = temp_dir("smoke");
        let manifest = write_manifest(&dir);
        let out = dir.join("smoke-out");
        let index = smoke_grok1(SmokeOptions {
            checkpoint: None,
            manifest: &manifest,
            block: 0,
            include_embedding: true,
            include_final_norm: true,
            output_root: &out,
            dry_run: true,
        })
        .expect("smoke");
        assert_eq!(index.tensor_count, GROK1_BLOCK_TENSORS + 2);
        assert_eq!(index.router_count, 1);
        assert_eq!(
            index
                .entries
                .iter()
                .filter(|entry| entry.block == Some(0))
                .count(),
            GROK1_BLOCK_TENSORS
        );
        assert!(out.join("smoke.index.json").is_file());
        assert!(out.join("smoke.summary.md").is_file());
        assert!(out.join("smoke.plan_fingerprints.json").is_file());
        assert!(!out.join("smoke.checksums.json").exists());
    }

    #[test]
    fn convert_allows_unprotected_routers_and_norms() {
        let dir = temp_dir("convert_unprotected");
        let manifest = write_manifest(&dir);
        let out = dir.join("out");
        let index = convert_grok1(ConvertOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: &out,
            format: GROK1_ARTIFACT_FORMAT,
            protect_routers: false,
            protect_norms: false,
            dry_run: true,
        })
        .expect("convert");
        assert!(
            index
                .entries
                .iter()
                .filter(|entry| entry.kind == "router")
                .all(|entry| !entry.protected)
        );
        assert!(
            index
                .entries
                .iter()
                .filter(|entry| entry.kind == "block_norm" || entry.kind == "final_norm")
                .all(|entry| !entry.protected)
        );
        let summary = fs::read_to_string(out.join("conversion.summary.md")).expect("summary");
        assert!(summary.contains("- protected routers: 0/64"));
        assert!(summary.contains("- protected norms: 0/257"));
    }

    #[test]
    fn checkpoint_checksums_reject_escape_paths() {
        let dir = temp_dir("checkpoint_escape");
        let checkpoint = dir.join("ckpt");
        fs::create_dir_all(&checkpoint).expect("checkpoint dir");
        fs::write(
            checkpoint.join("checksums.json"),
            serde_json::to_vec_pretty(&json!({
                "../escape.bin": "sha256:deadbeef",
            }))
            .expect("checksums json"),
        )
        .expect("checksums write");
        let err = validate_checkpoint_checksums(&checkpoint).expect_err("escape must fail");
        assert!(
            err.to_string()
                .contains("illegal path traversal or absolute path")
        );
    }

    #[test]
    fn checkpoint_checksums_accept_uppercase_sha_prefix() {
        let dir = temp_dir("checkpoint_sha_prefix");
        let checkpoint = dir.join("ckpt");
        fs::create_dir_all(&checkpoint).expect("checkpoint dir");
        let payload = checkpoint.join("payload.bin");
        fs::write(&payload, b"ai-ozempic").expect("payload write");
        let digest = sha256_file(&payload).expect("digest");
        fs::write(
            checkpoint.join("checksums.json"),
            serde_json::to_vec_pretty(&json!({
                "payload.bin": format!("SHA256:{digest}"),
            }))
            .expect("checksums json"),
        )
        .expect("checksums write");
        validate_checkpoint_checksums(&checkpoint).expect("uppercase prefix should normalize");
    }

    #[cfg(unix)]
    #[test]
    fn checkpoint_checksums_reject_symlink_escape() {
        use std::os::unix::fs::symlink;

        let dir = temp_dir("checkpoint_symlink_escape");
        let checkpoint = dir.join("ckpt");
        let outside = dir.join("outside");
        fs::create_dir_all(&checkpoint).expect("checkpoint dir");
        fs::create_dir_all(&outside).expect("outside dir");
        let target = outside.join("payload.bin");
        fs::write(&target, b"ai-ozempic").expect("payload write");
        symlink(&target, checkpoint.join("payload-link.bin")).expect("symlink");
        let digest = sha256_file(&target).expect("digest");
        fs::write(
            checkpoint.join("checksums.json"),
            serde_json::to_vec_pretty(&json!({
                "payload-link.bin": format!("sha256:{digest}"),
            }))
            .expect("checksums json"),
        )
        .expect("checksums write");
        let err = validate_checkpoint_checksums(&checkpoint).expect_err("symlink escape must fail");
        assert!(err.to_string().contains("resolves outside checkpoint root"));
    }

    #[test]
    fn block_diagnostics_distinguish_full_and_observed_blocks() {
        let mut entries = planned_grok1_entries(true, true, None).unwrap();
        // Move one whole block outside the inventory, then drop its router.
        let extra = GROK1_BLOCK_COUNT as usize;
        for entry in &mut entries {
            if entry.block == Some(2) {
                entry.block = Some(extra);
            }
        }
        entries.retain(|entry| !(entry.block == Some(extra) && entry.kind == "router"));
        let mut index = build_index("full", GROK1_ARTIFACT_FORMAT, true, entries);
        let diagnostics = |index: &ArtifactIndex| {
            let report =
                build_validation_report(index, GROK1_ARTIFACT_FORMAT, true, true, None, None);
            let messages = report
                .failures
                .into_iter()
                .map(|f| f.message)
                .filter(|m| m.starts_with("block_"))
                .collect::<Vec<_>>();
            (messages, report.expert_association_count)
        };
        let (full, associations) = diagnostics(&index);
        assert_eq!(
            full,
            [
                "block_002 expected 12 tensors, got 0",
                "block_002 expected 3 expert families, got 0",
                "block_002 expected 1 router, got 0",
                "block_002 expected 4 block norms, got 0",
                "block_002 expected 4 attention projection (attn_proj_i8) tensors, got 0",
            ]
        );
        let per_block = GROK1_EXPERT_FAMILIES_PER_BLOCK * GROK1_EXPERT_COUNT as usize;
        assert_eq!(associations, (extra - 1) * per_block);

        index.mode = "smoke".into();
        let (smoke, associations) = diagnostics(&index);
        assert_eq!(
            smoke,
            [
                format!("block_{extra:03} expected 12 tensors, got 11"),
                format!("block_{extra:03} expected 1 router, got 0"),
            ]
        );
        assert_eq!(associations, extra * per_block);
    }

    #[test]
    fn validator_reports_negative_cases() {
        let dir = temp_dir("validate_neg");
        let manifest = write_manifest(&dir);
        let out = dir.join("out");
        let mut index = convert_grok1(ConvertOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: &out,
            format: GROK1_ARTIFACT_FORMAT,
            protect_routers: true,
            protect_norms: true,
            dry_run: true,
        })
        .expect("convert");
        index
            .entries
            .retain(|entry| entry.source_tensor_name != "block_000.slot_11.router");
        if let Some(router) = index
            .entries
            .iter_mut()
            .find(|entry| entry.kind == "router")
        {
            router.dtype = "int8".to_string();
        }
        index.entries.push(index.entries[0].clone());
        if let Some(expert) = index
            .entries
            .iter_mut()
            .find(|entry| entry.block == Some(1) && entry.kind.starts_with("moe_expert"))
        {
            expert.kind = "removed_expert".to_string();
        }
        index.artifact_total_bytes += 1;
        let expected_entries = expected_full_entry_map().expect("expected entries");
        let report = build_validation_report(
            &index,
            GROK1_ARTIFACT_FORMAT,
            true,
            true,
            Some(&expected_entries),
            None,
        );
        for category in [
            "router_count_mismatch",
            "dtype_mismatch",
            "duplicate_tensor",
            "expert_family_missing",
            "byte_mismatch",
        ] {
            assert!(
                report
                    .failures
                    .iter()
                    .any(|failure| failure.category == category),
                "missing failure category {category}: {:?}",
                report.failures
            );
        }
    }

    #[test]
    fn validator_enforces_format_inventory_and_supplied_checksums() {
        let dir = temp_dir("validate_contract");
        let manifest = write_manifest(&dir);
        let out = dir.join("out");
        let mut index = convert_grok1(ConvertOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: &out,
            format: GROK1_ARTIFACT_FORMAT,
            protect_routers: true,
            protect_norms: true,
            dry_run: true,
        })
        .expect("convert");
        let fingerprints = plan_fingerprint_map(&index);
        index.format = "custom-grok1".to_string();
        index.schema = "foreign.artifact_index".to_string();
        index.schema_version = 9;
        index.mode = "surprise".to_string();
        index.tensor_count -= 1;
        index.router_count -= 1;
        index.source_total_bytes -= 1;
        if let Some(router) = index
            .entries
            .iter_mut()
            .find(|entry| entry.source_tensor_name == "block_000.slot_11.router")
        {
            router.block = Some(1);
        }
        if let Some(entry) = index
            .entries
            .iter_mut()
            .find(|entry| entry.source_tensor_name == "block_002.slot_03.attn_proj_i8.narrow")
        {
            entry.structural_name = "block_002.slot_03.tampered".to_string();
        }
        if let Some(entry) = index
            .entries
            .iter_mut()
            .find(|entry| entry.source_tensor_name == "block_001.slot_00.moe_expert.gate")
        {
            entry.artifact_path = "tampered.meta".to_string();
            entry.artifact_offset += 123;
        }
        if let Some(final_norm) = index
            .entries
            .iter_mut()
            .find(|entry| entry.source_tensor_name == "final_norm.slot_00.final_norm")
        {
            final_norm.source_tensor_name = "final_norm.slot_00.renamed".to_string();
        }
        if let Some(entry) = index.entries.first_mut() {
            entry.plan_fingerprint = format!("sha256:{}", entry.plan_fingerprint);
        }
        let expected_entries = expected_full_entry_map().expect("expected entries");
        let report = build_validation_report(
            &index,
            GROK1_ARTIFACT_FORMAT,
            true,
            true,
            Some(&expected_entries),
            Some(&fingerprints),
        );
        for category in [
            "schema_mismatch",
            "schema_version_mismatch",
            "format_mismatch",
            "mode_mismatch",
            "count_mismatch",
            "missing_tensor",
            "manifest_artifact_mismatch",
            "artifact_location_mismatch",
            "plan_fingerprint_kind_mismatch",
            "plan_fingerprint_missing",
            "router_count_mismatch",
        ] {
            assert!(
                report
                    .failures
                    .iter()
                    .any(|failure| failure.category == category),
                "missing failure category {category}: {:?}",
                report.failures
            );
        }
        // Target the specific tampered entry, not just any mismatch.
        //
        // `manifest_artifact_mismatch` is raised by a compound OR over
        // structural_name / block / slot / kind / policy, and every branch emits
        // the same message prefix. Asserting only `contains("expected
        // structural_name")` was therefore satisfied by the *router* mutation
        // above (which trips the `block` branch), so the structural_name branch
        // itself was never actually pinned -- and until this commit the entry
        // this block tampers with was looked up under a name the code never
        // produces, so the mutation did not even happen. Both halves are fixed:
        // the lookup uses the real name, and the assertion names the entry and
        // the tampered value.
        assert!(
            report.failures.iter().any(|failure| {
                failure.category == "manifest_artifact_mismatch"
                    && failure.tensor.as_deref() == Some("block_002.slot_03.attn_proj_i8.narrow")
                    && failure
                        .message
                        .contains("got structural_name block_002.slot_03.tampered")
            }),
            "missing structural_name mismatch for the tampered attn_proj_i8.narrow entry: {:?}",
            report.failures
        );
    }

    #[test]
    fn validate_artifact_without_output_root_returns_inline_hint() {
        let dir = temp_dir("validate_inline_hint");
        let manifest = write_manifest(&dir);
        let out = dir.join("out");
        let mut index = convert_grok1(ConvertOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: &out,
            format: GROK1_ARTIFACT_FORMAT,
            protect_routers: true,
            protect_norms: true,
            dry_run: true,
        })
        .expect("convert");
        index.format = "bad-format".to_string();
        let artifact_index = dir.join("artifact.index.json");
        write_json(artifact_index.clone(), &index).expect("artifact index write");
        let err = validate_grok1_artifact(&manifest, &artifact_index, None, None, true)
            .expect_err("validation should fail");
        let message = err.to_string();
        assert!(message.contains("first failure ["));
        assert!(message.contains("rerun with --output-root"));
    }
}
