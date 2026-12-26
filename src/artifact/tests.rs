use super::*;
use super::{checksums::sha256_file, output::plan_fingerprint_map, planning::plan_fingerprint};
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
    fs::write(&payload, b"grok-ozempic").expect("payload write");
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
    fs::write(&target, b"grok-ozempic").expect("payload write");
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
        let report = build_validation_report(index, GROK1_ARTIFACT_FORMAT, true, true, None, None);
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
