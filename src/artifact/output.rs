use super::*;

pub(super) fn planned_warnings() -> Vec<WarningRecord> {
    vec![
        WarningRecord {
            category: "attn_proj_i8_slot".to_string(),
            tensor: Some("*.slot_03/04/05/06".to_string()),
            message: "attention projection slots (attn_proj_i8.*) are wrapped as existing int8 payloads unless shape/dtype/count drift occurs".to_string(),
        },
    ]
}

const ARTIFACT_META_FILE: &str = "artifact.saaq-g1-v0.meta";

fn preflight_receipted_writes(output_root: &Path, dry_run: bool, files: &[&str]) -> Result<()> {
    let shared_metadata = (!dry_run).then_some(ARTIFACT_META_FILE);
    for name in files.iter().copied().chain(shared_metadata) {
        let path = output_root.join(name);
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(GrokOzempicError::ArtifactValidation(format!(
                    "receipt output destination is a symlink: {}",
                    path.display()
                )));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

pub(super) fn write_conversion_outputs(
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
    let index_path = "artifact.index.json";
    let warning_path = "warnings.json";
    let emitted = [manifest, index_path, PLAN_FINGERPRINTS_FILE, warning_path];
    if emit_receipt {
        preflight_receipted_writes(output_root, index.dry_run, &emitted)?;
    }
    let summary = "conversion.summary.md";
    let summary_text = conversion_summary(index);
    let index_file = output_root.join(index_path);
    let permissions = receipt::clear_previous_output(
        &receipt_path,
        &output_root.join(summary),
        &index_file,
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

    fs::copy(manifest_path, output_root.join(manifest))?;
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

pub(super) fn write_smoke_outputs(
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
    if emit_receipt {
        preflight_receipted_writes(output_root, index.dry_run, &emitted)?;
    }
    let summary = "smoke.summary.md";
    let summary_text = smoke_summary(index);
    let index_file = output_root.join(index_path);
    let permissions = receipt::clear_previous_output(
        &receipt_path,
        &output_root.join(summary),
        &index_file,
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
        return Err(GrokOzempicError::ArtifactValidation(format!(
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
        Ok(_) => Err(GrokOzempicError::ArtifactValidation(format!(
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
            GrokOzempicError::ArtifactValidation(format!(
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
                GrokOzempicError::ArtifactValidation(format!(
                    "{error}; failed to remove incomplete run summary: {cleanup}"
                ))
            })?;
            return Err(error);
        }
    }
    Ok(())
}

pub(super) fn write_validation_outputs(
    output_root: &Path,
    report: &ValidationReport,
) -> Result<()> {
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

pub(super) fn plan_fingerprint_map(index: &ArtifactIndex) -> BTreeMap<String, String> {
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

pub(super) fn write_json<T: Serialize + ?Sized>(path: PathBuf, value: &T) -> Result<()> {
    let body = serde_json::to_string_pretty(value).map_err(|e| {
        GrokOzempicError::ArtifactValidation(format!("failed to serialize {}: {e}", path.display()))
    })?;
    fs::write(path, format!("{body}\n"))?;
    Ok(())
}

fn artifact_meta(index: &ArtifactIndex) -> String {
    let mut body = String::from("# grok-ozempic metadata-only artifact\n");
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
