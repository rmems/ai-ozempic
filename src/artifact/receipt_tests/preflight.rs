use super::*;

#[test]
fn portable_artifact_receipt_guards_shared_metadata_in_both_directions() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let smoke = || SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        block: 0,
        include_embedding: false,
        include_final_norm: false,
        dry_run: false,
    };
    let convert = || ConvertOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: false,
    };

    smoke_grok1_with_receipt(smoke()).unwrap();
    let smoke_receipt = dir.path().join("smoke.receipt.json");
    for run in [convert_grok1, convert_grok1_with_receipt] {
        let error = run(convert()).expect_err("conversion would overwrite smoke metadata");
        assert!(
            error
                .to_string()
                .contains("writing shared metadata would invalidate")
        );
        verify_artifact_receipt(&smoke_receipt).unwrap();
    }
    fs::remove_file(smoke_receipt).unwrap();

    convert_grok1_with_receipt(convert()).unwrap();
    let conversion_receipt = dir.path().join("artifact.receipt.json");
    for run in [smoke_grok1, smoke_grok1_with_receipt] {
        let error = run(smoke()).expect_err("smoke would overwrite conversion metadata");
        assert!(
            error
                .to_string()
                .contains("writing shared metadata would invalidate")
        );
        verify_artifact_receipt(&conversion_receipt).unwrap();
    }
}

#[test]
fn portable_artifact_receipt_preserves_foreign_receipt_and_hard_link_target() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let manifest = write_manifest(root);
    let smoke = || SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: root,
        block: 0,
        include_embedding: false,
        include_final_norm: false,
        dry_run: true,
    };
    let convert = || ConvertOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: root,
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: true,
    };
    convert_grok1_with_receipt(convert()).unwrap();
    let receipt = root.join("artifact.receipt.json");
    let original = fs::read(&receipt).unwrap();
    let foreign = root.join("smoke.receipt.json");
    fs::copy(&receipt, &foreign).unwrap();
    let error = smoke_grok1(smoke()).expect_err("reject receipt from another emitter");
    assert!(
        error
            .to_string()
            .contains("expected files for this command")
    );
    assert_eq!(fs::read(&foreign).unwrap(), original);

    let warnings = root.join("warnings.json");
    let target = root.join("untouched.json");
    fs::remove_file(&warnings).unwrap();
    fs::write(&target, b"untouched").unwrap();
    fs::hard_link(&target, &warnings).unwrap();
    let error = convert_grok1_with_receipt(convert()).expect_err("reject hard-linked metadata");
    assert!(error.to_string().contains("multiple hard links"));
    assert_eq!(fs::read(&target).unwrap(), b"untouched");
    assert_eq!(fs::read(&receipt).unwrap(), original);
}

#[cfg(windows)]
#[test]
fn portable_artifact_receipt_preserves_prior_receipt_when_summary_is_readonly() {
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
    let receipt = dir.path().join("smoke.receipt.json");
    let summary = dir.path().join("smoke.summary.md");
    let original = fs::metadata(&summary).unwrap().permissions();
    let mut readonly = original.clone();
    readonly.set_readonly(true);
    fs::set_permissions(&summary, readonly).unwrap();
    let result = smoke();
    fs::set_permissions(&summary, original).unwrap();
    let error = result.expect_err("refuse a read-only summary");
    assert!(error.to_string().contains("is read-only"));
    verify_artifact_receipt(&receipt).unwrap();
}
