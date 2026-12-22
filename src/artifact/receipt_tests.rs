use super::tests::{temp_dir, write_manifest};
use super::*;
use serde_json::json;

#[test]
fn portable_artifact_receipt_survives_move_and_rejects_same_size_tampering() {
    let dir = temp_dir("portable_receipt");
    let manifest = write_manifest(&dir);
    let output = dir.join("output");
    fs::create_dir_all(&output).expect("output dir");
    fs::write(output.join("stale-weights.bin"), b"old weights").expect("stale weights");
    fs::write(output.join("artifact.saaq-g1-v0.meta"), b"old metadata").expect("stale metadata");
    let options = ConvertOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: &output,
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: true,
    };
    convert_grok1_with_receipt(options).expect("dry-run receipt");

    let moved = dir.join("relocated");
    fs::rename(output, &moved).expect("relocate output");
    let path = moved.join("artifact.receipt.json");
    let receipt = verify_artifact_receipt(&path).expect("verify at new location");
    assert!(receipt.dry_run);
    assert_eq!(receipt.model_payload, ModelPayloadStatus::Absent);
    assert_eq!(
        receipt
            .files
            .iter()
            .map(|file| file.path.as_str())
            .collect::<Vec<_>>(),
        [
            "manifest.used.json",
            "artifact.index.json",
            "plan_fingerprints.json",
            "warnings.json",
            "conversion.summary.md"
        ]
    );
    let summary = moved.join("conversion.summary.md");
    let mut bytes = fs::read(&summary).expect("read summary");
    bytes[0] ^= 1;
    fs::write(summary, bytes).expect("alter summary without changing size");
    let error = verify_artifact_receipt(&path).expect_err("reject altered output");
    assert!(
        error
            .to_string()
            .contains("receipt mismatch for conversion.summary.md")
    );
}

#[test]
fn portable_artifact_receipt_smoke_labels_metadata_only_output() {
    let dir = temp_dir("smoke_receipt");
    let manifest = write_manifest(&dir);
    let options = || SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        block: 0,
        include_embedding: false,
        include_final_norm: false,
        output_root: &dir,
        dry_run: false,
    };
    let path = dir.join("smoke.receipt.json");
    smoke_grok1(options()).expect("ordinary smoke output");
    assert!(!path.exists());
    smoke_grok1_with_receipt(options()).expect("smoke receipt");
    let receipt = verify_artifact_receipt(&path).expect("verify smoke outputs");
    assert!(!receipt.dry_run);
    assert_eq!(receipt.model_payload, ModelPayloadStatus::Absent);
    let meta = receipt
        .files
        .iter()
        .find(|file| file.path == "artifact.saaq-g1-v0.meta")
        .expect("receipt includes actual .meta output");
    assert!(meta.byte_count > 0);
    let error = convert_grok1_with_receipt(ConvertOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: &dir,
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: false,
    })
    .expect_err("conversion would overwrite smoke metadata");
    assert!(
        error
            .to_string()
            .contains("writing shared metadata would invalidate")
    );
    verify_artifact_receipt(&path).expect("existing receipt survives rejected conversion");
    fs::remove_file(dir.join(&meta.path)).expect("remove metadata output");
    assert!(verify_artifact_receipt(&path).is_err());
    smoke_grok1(options()).expect("rerun with receipt disabled");
    assert!(
        !path.exists(),
        "ordinary reruns invalidate the prior receipt"
    );
}

#[test]
fn portable_artifact_receipt_reports_how_to_recover_from_invalid_receipts() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    let manifest = write_manifest(dir);
    let options = || SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        block: 0,
        include_embedding: false,
        include_final_norm: false,
        output_root: dir,
        dry_run: true,
    };
    let receipt = dir.join("smoke.receipt.json");
    let summary = dir.join("smoke.summary.md");
    smoke_grok1_with_receipt(options()).unwrap();
    let previous_summary = fs::read(&summary).unwrap();
    let valid: serde_json::Value = serde_json::from_slice(&fs::read(&receipt).unwrap()).unwrap();
    let mut unsupported = valid.clone();
    unsupported["schema_version"] = json!(0);
    let mut empty = valid;
    empty["files"] = json!([]);

    for (bytes, reason) in [
        (b"{".to_vec(), "failed to parse JSON"),
        (
            serde_json::to_vec(&unsupported).unwrap(),
            "unsupported artifact receipt schema",
        ),
        (
            serde_json::to_vec(&empty).unwrap(),
            "artifact receipt lists no emitted files",
        ),
    ] {
        fs::write(&receipt, &bytes).unwrap();
        for result in [smoke_grok1_with_receipt(options()), smoke_grok1(options())] {
            let error = result.expect_err("reject the invalid receipt").to_string();
            assert!(error.contains(reason), "{error}");
            assert!(error.contains(receipt.to_str().unwrap()), "{error}");
            assert!(error.contains("move it aside"), "{error}");
            assert!(error.contains("use a fresh output directory"), "{error}");
        }
        assert_eq!(fs::read(&receipt).unwrap(), bytes);
        assert_eq!(fs::read(&summary).unwrap(), previous_summary);
    }

    fs::rename(&receipt, dir.join("smoke.receipt.damaged.json")).unwrap();
    smoke_grok1_with_receipt(options()).unwrap();
    verify_artifact_receipt(&receipt).unwrap();
}

#[test]
fn portable_artifact_receipt_rejects_invalid_entries() {
    let dir = temp_dir("invalid_receipts");
    let path = dir.join("artifact.receipt.json");
    fs::write(dir.join("valid.json"), b"{}").expect("fixture file");
    fs::create_dir(dir.join("directory")).expect("fixture directory");
    let valid = serde_json::to_value(receipt::build(&dir, true, &["valid.json"]).unwrap()).unwrap();
    let cases = [
        ("/schema_version", json!(999), "unsupported"),
        ("/files", json!([]), "no emitted files"),
        (
            "/files",
            json!([valid["files"][0], valid["files"][0]]),
            "duplicate",
        ),
        ("/files/0/path", json!("../escaped"), "invalid receipt path"),
        ("/files/0/path", json!("nUl.json"), "invalid receipt path"),
        ("/files/0/path", json!("directory"), "not a regular file"),
    ];
    for (pointer, replacement, expected) in cases {
        let mut input = valid.clone();
        *input.pointer_mut(pointer).expect("field present") = replacement;
        write_json(path.clone(), &input).unwrap();
        let error = verify_artifact_receipt(&path).expect_err("reject invalid receipt");
        assert!(error.to_string().contains(expected), "{error}");
    }
    #[cfg(unix)]
    {
        let outside = dir.with_extension("outside.json");
        fs::write(&outside, b"{}").expect("outside fixture");
        std::os::unix::fs::symlink(outside, dir.join("link.json")).expect("fixture symlink");
        let mut input = valid;
        input["files"][0]["path"] = json!("link.json");
        write_json(path.clone(), &input).unwrap();
        let error = verify_artifact_receipt(&path).expect_err("reject symlink");
        assert!(error.to_string().contains("not a regular file"));
    }
}

#[test]
fn portable_artifact_receipt_metadata_failure_leaves_no_pass_summary() {
    let dir = temp_dir("receipt_meta_failure");
    let manifest = write_manifest(&dir);
    let conversion = |dry_run| {
        convert_grok1_with_receipt(ConvertOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: &dir,
            format: GROK1_ARTIFACT_FORMAT,
            protect_routers: true,
            protect_norms: true,
            dry_run,
        })
    };
    let smoke = |dry_run| {
        smoke_grok1_with_receipt(SmokeOptions {
            checkpoint: None,
            manifest: &manifest,
            block: 0,
            include_embedding: false,
            include_final_norm: false,
            output_root: &dir,
            dry_run,
        })
    };

    conversion(true).unwrap();
    smoke(true).unwrap();
    fs::create_dir(dir.join("artifact.saaq-g1-v0.meta")).unwrap();
    for (result, summary, receipt) in [
        (
            conversion(false),
            "conversion.summary.md",
            "artifact.receipt.json",
        ),
        (smoke(false), "smoke.summary.md", "smoke.receipt.json"),
    ] {
        let error = result
            .expect_err("metadata path is a directory")
            .to_string();
        assert!(
            error.contains("could not write metadata")
                && error.contains("artifact.saaq-g1-v0.meta"),
            "{error}"
        );
        assert!(!dir.join(summary).exists());
        assert!(!dir.join(receipt).exists());
    }
}

#[test]
fn portable_artifact_receipt_recovers_missing_index_and_preserves_edited_summary() {
    let dir = temp_dir("receipt_missing_index");
    let manifest = write_manifest(&dir);
    let smoke = |block| {
        smoke_grok1_with_receipt(SmokeOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: &dir,
            block,
            include_embedding: false,
            include_final_norm: false,
            dry_run: true,
        })
    };
    let index = dir.join("smoke.index.json");
    let receipt_path = dir.join("smoke.receipt.json");
    smoke(0).unwrap();
    fs::remove_file(&index).unwrap();
    smoke(1).expect("recognize the previous block summary from its receipt");
    verify_artifact_receipt(&receipt_path).unwrap();
    let mut edited: ArtifactIndex = serde_json::from_slice(&fs::read(&index).unwrap()).unwrap();
    edited.tensor_count += 1;
    write_json(index.clone(), &edited).unwrap();
    smoke(0).expect("use the receipt when a parseable prior index was edited");
    verify_artifact_receipt(&receipt_path).unwrap();
    fs::write(&index, b"{").unwrap();
    smoke(2).expect("recognize the previous summary despite an incomplete index");
    verify_artifact_receipt(&receipt_path).unwrap();
    fs::remove_file(&index).unwrap();
    fs::remove_file(&receipt_path).unwrap();
    smoke(2).expect("recognize an identical incoming summary without a receipt");
    fs::remove_file(&index).unwrap();
    let summary = dir.join("smoke.summary.md");
    let manual = b"# Grok-1 smoke summary\n\nManual notes.\n";
    fs::write(&summary, manual).unwrap();
    let error = smoke(1).expect_err("manual summary collision").to_string();
    assert!(
        error.contains("does not match the previous generated summary"),
        "{error}"
    );
    assert_eq!(fs::read(summary).unwrap(), manual);
    assert!(dir.join("smoke.receipt.json").exists());
}

#[cfg(unix)]
#[test]
fn portable_artifact_receipt_rerun_keeps_private_files_private() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let smoke = || {
        smoke_grok1_with_receipt(SmokeOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: dir.path(),
            block: 0,
            include_embedding: false,
            include_final_norm: false,
            dry_run: true,
        })
    };
    smoke().unwrap();
    let paths = [
        dir.path().join("smoke.summary.md"),
        dir.path().join("smoke.receipt.json"),
    ];
    for path in &paths {
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
    }
    smoke().unwrap();
    verify_artifact_receipt(&paths[1]).unwrap();
    let check_modes = || {
        for path in &paths {
            assert_eq!(
                fs::metadata(path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    };
    check_modes();
    fs::remove_file(&paths[1]).unwrap();
    smoke().unwrap();
    check_modes();
    let warnings = dir.path().join("smoke.warnings.json");
    fs::remove_file(&warnings).unwrap();
    fs::create_dir(&warnings).unwrap();
    smoke().expect_err("failure after clearing the previous outputs");
    assert!(paths.iter().all(|path| !path.exists()));
    fs::remove_dir(&warnings).unwrap();
    smoke().unwrap();
    verify_artifact_receipt(&paths[1]).unwrap();
    check_modes();
}

#[test]
fn portable_artifact_receipt_guard_uses_only_published_receipts() {
    let dir = temp_dir("receipt_publication");
    let path = dir.join("artifact.receipt.json");
    fs::write(dir.join("index.json"), b"{}").unwrap();

    fs::create_dir(&path).unwrap();
    let error = receipt::guard_shared_metadata(false, &path).expect_err("reject directory");
    assert!(error.to_string().contains("not a regular file"), "{error}");
    fs::remove_dir(&path).unwrap();

    let error = receipt::publish_file(&path, None, |staged| {
        use std::io::Write;
        staged.write_all(b"{")?;
        assert!(!path.exists());
        receipt::guard_shared_metadata(false, &path)?;
        Err(std::io::Error::other("interrupted write").into())
    })
    .unwrap_err();
    assert!(error.to_string().contains("interrupted write"));
    assert!(!path.exists());

    fs::write(&path, b"{").unwrap();
    assert!(receipt::guard_shared_metadata(false, &path).is_err());

    let dry_run = receipt::build(&dir, true, &["index.json"]).unwrap();
    receipt::publish(&path, &dry_run, None).unwrap();
    receipt::guard_shared_metadata(false, &path).expect("published dry-run receipt allows writes");
    verify_artifact_receipt(&path).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let receipt_mode = fs::metadata(&path).unwrap().permissions().mode();
        let output_mode = fs::metadata(dir.join("index.json"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(receipt_mode, output_mode);
    }
}

#[test]
fn portable_artifact_receipt_preserves_manifest_at_receipt_path() {
    let dir = temp_dir("receipt_collision");
    let source = write_manifest(&dir);
    let path = dir.join("smoke.receipt.json");
    let original = fs::read(source).unwrap();
    fs::write(&path, &original).unwrap();
    let result = smoke_grok1(SmokeOptions {
        checkpoint: None,
        manifest: &path,
        output_root: &dir,
        block: 0,
        include_embedding: false,
        include_final_norm: false,
        dry_run: true,
    });
    let error = result.expect_err("reject a manifest where a receipt is expected");
    assert!(
        error
            .to_string()
            .contains("input manifest aliases the receipt output"),
        "{error}"
    );
    assert_eq!(fs::read(&path).unwrap(), original);
    assert!(!dir.join("smoke.index.json").exists());
}

#[cfg(unix)]
#[test]
fn portable_artifact_receipt_rejects_symlink_destinations_before_writing() {
    let dir = temp_dir("receipt_symlink_destination");
    let manifest = write_manifest(&dir);
    let target = dir.join("preserve.json");
    let original = b"{\"preserve\":true}";
    fs::write(&target, original).unwrap();
    let smoke = || {
        smoke_grok1_with_receipt(SmokeOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: &dir,
            block: 0,
            include_embedding: false,
            include_final_norm: false,
            dry_run: true,
        })
    };
    smoke().unwrap();
    let receipt = dir.join("smoke.receipt.json");
    let summary = dir.join("smoke.summary.md");
    let previous_receipt = fs::read(&receipt).unwrap();
    let previous_summary = fs::read(&summary).unwrap();
    let warnings = dir.join("smoke.warnings.json");
    fs::remove_file(&warnings).unwrap();
    std::os::unix::fs::symlink(&target, &warnings).unwrap();
    let error = smoke().expect_err("reject a symlinked smoke output");
    assert!(error.to_string().contains("smoke.warnings.json"));
    assert_eq!(fs::read(&receipt).unwrap(), previous_receipt);
    assert_eq!(fs::read(&summary).unwrap(), previous_summary);
    assert_eq!(fs::read(&target).unwrap(), original);

    std::os::unix::fs::symlink(&target, dir.join(PLAN_FINGERPRINTS_FILE)).unwrap();
    let error = convert_grok1_with_receipt(ConvertOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: &dir,
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: true,
    })
    .expect_err("reject a symlinked conversion output");
    assert!(error.to_string().contains(PLAN_FINGERPRINTS_FILE));
    assert_eq!(fs::read(&target).unwrap(), original);
    assert!(!dir.join("manifest.used.json").exists());
    assert!(!dir.join("artifact.index.json").exists());
}

#[cfg(windows)]
#[test]
fn portable_artifact_receipt_preserves_custom_windows_acl() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let run = || {
        smoke_grok1_with_receipt(SmokeOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: dir.path(),
            block: 0,
            include_embedding: false,
            include_final_norm: false,
            dry_run: true,
        })
    };
    run().unwrap();
    run().expect("ordinary inherited permissions");
    let receipt = dir.path().join("smoke.receipt.json");
    let summary = dir.path().join("smoke.summary.md");
    // Convert inherited entries to explicit entries without granting new access.
    let result = std::process::Command::new("icacls.exe")
        .arg(&summary)
        .arg("/inheritance:d")
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    let error = run().expect_err("preserve explicit ACL").to_string();
    assert!(error.contains("Windows access permissions"), "{error}");
    verify_artifact_receipt(&receipt).unwrap();
}
