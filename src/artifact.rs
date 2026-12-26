mod checksums;
mod output;
mod planning;
mod receipt;
mod validation;

use checksums::{
    file_digest, has_content_digest_prefix, hex_lower, load_checksums_file,
    validate_checkpoint_checksums,
};
#[cfg(test)]
use output::write_json;
use output::{
    planned_warnings, write_conversion_outputs, write_smoke_outputs, write_validation_outputs,
};
use planning::{
    SmokeSelection, build_index, expected_full_entry_map, planned_grok1_entries,
    validate_full_expected_entries, validate_smoke_entries,
};
use validation::build_validation_report;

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

// Wire identifier shared with artifacts produced before the package rename.
const ARTIFACT_INDEX_SCHEMA: &str = "grok-ozempic.artifact_index";

pub const GROK1_ARTIFACT_FORMAT: &str = "saaq-g1-v0";
pub const GROK1_ROUTER_SHAPE: [usize; 2] = [GROK1_HIDDEN_DIM, GROK1_EXPERT_COUNT as usize];
pub const GROK1_ROUTER_ORIENTATION: &str = "d_model_to_experts";
pub const GROK1_EXPERT_FAMILIES_PER_BLOCK: usize = 3;
pub const GROK1_BLOCK_TENSORS: usize = 12;
pub const GROK1_NORMS_PER_BLOCK: usize = 4;
pub const GROK1_UNKNOWN_DENSE_PER_BLOCK: usize = 4;

const EMBEDDING_BYTES: u64 = 3_221_225_472;
const FINAL_NORM_BYTES: u64 = 24_576;
const NORM_BYTES: u64 = 24_576;
const ROUTER_BYTES: u64 = 196_608;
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

fn reject_manifest_alias(manifest: &Path, receipt_path: &Path) -> Result<()> {
    match receipt_path.canonicalize() {
        Ok(path) if path == manifest.canonicalize()? => {
            Err(AiOzempicError::ArtifactValidation(format!(
                "input manifest aliases the receipt output: {}",
                receipt_path.display()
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

#[cfg(test)]
mod receipt_tests;

#[cfg(test)]
mod tests;
