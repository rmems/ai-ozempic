use super::*;

fn create_test_link(source: &Path, link: &Path) -> bool {
    match fs::hard_link(source, link) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::Unsupported => false,
        #[cfg(windows)]
        Err(error) if matches!(error.raw_os_error(), Some(1 | 50)) => false,
        Err(error) => panic!("cannot create hard-link fixture: {error}"),
    }
}

#[cfg(target_os = "linux")]
#[test]
fn portable_artifact_receipt_allows_fresh_plain_outputs_with_default_acl() {
    use rustix::fs::{XattrFlags, getxattr, setxattr};
    use rustix::io::Errno;

    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    for use_smoke in [false, true] {
        let root = tempfile::tempdir_in(dir.path()).unwrap();
        // Linux POSIX ACL xattr v2: owner, named user, group, mask, other.
        let mut acl = 2u32.to_le_bytes().to_vec();
        for (tag, permissions, id) in [
            (1u16, 7u16, u32::MAX),
            (2, 5, 65534),
            (4, 0, u32::MAX),
            (16, 5, u32::MAX),
            (32, 0, u32::MAX),
        ] {
            acl.extend(tag.to_le_bytes());
            acl.extend(permissions.to_le_bytes());
            acl.extend(id.to_le_bytes());
        }
        match setxattr(
            root.path(),
            "system.posix_acl_default",
            &acl,
            XattrFlags::empty(),
        ) {
            Ok(()) => {}
            Err(Errno::NOTSUP) => return,
            Err(error) => panic!("cannot set default ACL: {error}"),
        }

        let run = |emit_receipt| {
            if use_smoke {
                let options = SmokeOptions {
                    checkpoint: None,
                    manifest: &manifest,
                    output_root: root.path(),
                    block: 0,
                    include_embedding: false,
                    include_final_norm: false,
                    dry_run: true,
                };
                if emit_receipt {
                    smoke_grok1_with_receipt(options)
                } else {
                    smoke_grok1(options)
                }
            } else {
                let options = ConvertOptions {
                    checkpoint: None,
                    manifest: &manifest,
                    output_root: root.path(),
                    format: GROK1_ARTIFACT_FORMAT,
                    protect_routers: true,
                    protect_norms: true,
                    dry_run: true,
                };
                if emit_receipt {
                    convert_grok1_with_receipt(options)
                } else {
                    convert_grok1(options)
                }
            }
        };

        let error = run(true).unwrap_err().to_string();
        assert!(error.contains("system.posix_acl_default"), "{error}");
        assert!(fs::read_dir(root.path()).unwrap().next().is_none());
        run(false).unwrap();
        let summary = if use_smoke {
            "smoke.summary.md"
        } else {
            "conversion.summary.md"
        };
        let mut inherited = [0u8; 64];
        assert!(
            getxattr(
                root.path().join(summary),
                "system.posix_acl_access",
                &mut inherited[..],
            )
            .unwrap()
                > 0
        );
    }
}

#[test]
fn portable_artifact_receipt_guards_shared_metadata_in_both_directions() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let smoke = |dry_run| SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        block: 0,
        include_embedding: false,
        include_final_norm: false,
        dry_run,
    };
    let convert = |dry_run| ConvertOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run,
    };

    let smoke_receipt = dir.path().join("smoke.receipt.json");
    let conversion_receipt = dir.path().join("artifact.receipt.json");
    let smoke_summary = dir.path().join("smoke.summary.md");
    let conversion_summary = dir.path().join("conversion.summary.md");

    convert_grok1_with_receipt(convert(true)).unwrap();
    smoke_grok1_with_receipt(smoke(false)).unwrap();
    let saved = fs::read(&conversion_summary).unwrap();
    for run in [convert_grok1, convert_grok1_with_receipt] {
        assert_shared_metadata_rejected(
            run(convert(false)),
            "conversion would overwrite smoke metadata",
        );
        assert_eq!(fs::read(&conversion_summary).unwrap(), saved);
        verify_shared_receipts(&smoke_receipt, &conversion_receipt);
    }
    smoke_grok1_with_receipt(smoke(true)).unwrap();

    convert_grok1_with_receipt(convert(false)).unwrap();
    let saved = fs::read(&smoke_summary).unwrap();
    for run in [smoke_grok1, smoke_grok1_with_receipt] {
        assert_shared_metadata_rejected(
            run(smoke(false)),
            "smoke would overwrite conversion metadata",
        );
        assert_eq!(fs::read(&smoke_summary).unwrap(), saved);
        verify_shared_receipts(&smoke_receipt, &conversion_receipt);
    }
}

fn assert_shared_metadata_rejected(result: Result<ArtifactIndex>, context: &str) {
    let error = result.expect_err(context).to_string();
    assert!(
        error.contains("writing shared metadata would invalidate"),
        "{error}"
    );
}

fn verify_shared_receipts(smoke: &Path, conversion: &Path) {
    verify_artifact_receipt(smoke).expect("preserve smoke receipt");
    verify_artifact_receipt(conversion).expect("preserve conversion receipt");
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
    if !create_test_link(&target, &warnings) {
        return;
    }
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

#[test]
fn portable_artifact_receipt_preserves_outputs_when_index_is_readonly() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let options = || SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        block: 0,
        include_embedding: false,
        include_final_norm: false,
        dry_run: true,
    };
    smoke_grok1_with_receipt(options()).unwrap();
    let receipt = dir.path().join("smoke.receipt.json");
    let index = dir.path().join("smoke.index.json");
    let summary = dir.path().join("smoke.summary.md");
    let saved = fs::read(&summary).unwrap();
    let original = fs::metadata(&index).unwrap().permissions();
    let mut readonly = original.clone();
    readonly.set_readonly(true);
    fs::set_permissions(&index, readonly).unwrap();
    let results = [smoke_grok1_with_receipt(options()), smoke_grok1(options())];
    fs::set_permissions(&index, original).unwrap();

    for result in results {
        let error = result.expect_err("refuse a read-only metadata index");
        assert!(error.to_string().contains("is read-only"));
    }
    assert_eq!(fs::read(&summary).unwrap(), saved);
    verify_artifact_receipt(&receipt).unwrap();
}

#[test]
fn portable_artifact_receipt_rejects_wrong_recorded_size() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let payload = root.join("payload.json");
    let path = root.join("smoke.receipt.json");
    fs::write(&payload, b"{}").unwrap();
    let mut receipt = receipt::build(root, true, &["payload.json"]).unwrap();
    receipt.files[0].byte_count += 1;
    write_json(path.clone(), &receipt).unwrap();
    let error = verify_artifact_receipt(&path).expect_err("reject a wrong recorded size");
    assert!(
        error
            .to_string()
            .contains("receipt mismatch for payload.json")
    );
}

#[cfg(windows)]
#[test]
fn portable_artifact_receipt_preserves_outputs_when_windows_sharing_blocks_rerun() {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };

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
    let summary = dir.path().join("smoke.summary.md");
    let saved = fs::read(&summary).unwrap();
    for (name, share, expected) in [
        (
            "smoke.summary.md",
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            "cannot replace output",
        ),
        (
            "smoke.index.json",
            FILE_SHARE_READ | FILE_SHARE_DELETE,
            "cannot open receipt output for writing",
        ),
    ] {
        let handle = fs::OpenOptions::new()
            .read(true)
            .share_mode(share)
            .open(dir.path().join(name))
            .unwrap();
        let error = smoke().expect_err("refuse an output with conflicting Windows sharing");
        assert!(error.to_string().contains(expected), "{error}");
        drop(handle);
        assert_eq!(fs::read(&summary).unwrap(), saved);
        verify_artifact_receipt(&dir.path().join("smoke.receipt.json")).unwrap();
    }
}

#[test]
fn portable_artifact_receipt_preserves_manifest_that_aliases_copy() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let convert = |manifest| ConvertOptions {
        checkpoint: None,
        manifest,
        output_root: dir.path(),
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: true,
    };
    convert_grok1_with_receipt(convert(&manifest)).unwrap();
    let copy = dir.path().join("manifest.used.json");
    let receipt = dir.path().join("artifact.receipt.json");
    let original_copy = fs::read(&copy).unwrap();
    let original_receipt = fs::read(&receipt).unwrap();

    for run in [convert_grok1, convert_grok1_with_receipt] {
        let error = run(convert(&copy)).expect_err("reject copying a manifest over itself");
        assert!(
            error
                .to_string()
                .contains("input manifest aliases the manifest copy"),
            "{error}"
        );
        assert_eq!(fs::read(&copy).unwrap(), original_copy);
        assert_eq!(fs::read(&receipt).unwrap(), original_receipt);
        verify_artifact_receipt(&receipt).unwrap();
    }
}

#[test]
fn conversions_can_reuse_a_read_only_source_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let original = fs::metadata(&manifest).unwrap().permissions();
    let mut locked = original.clone();
    locked.set_readonly(true);
    fs::set_permissions(&manifest, locked).unwrap();
    let options = || ConvertOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: true,
    };
    let copy = dir.path().join("manifest.used.json");
    let receipt_path = dir.path().join("artifact.receipt.json");
    for _ in 0..2 {
        convert_grok1_with_receipt(options()).unwrap();
        verify_artifact_receipt(&receipt_path).unwrap();
        assert!(!fs::metadata(&copy).unwrap().permissions().readonly());
    }
    convert_grok1(options()).unwrap();
    assert_eq!(fs::read(&manifest).unwrap(), fs::read(copy).unwrap());
    assert!(fs::metadata(&manifest).unwrap().permissions().readonly());
    fs::set_permissions(manifest, original).unwrap();
}

#[cfg(any(unix, windows))]
#[test]
fn plain_conversion_rejects_a_hard_link_to_the_input_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let original = fs::read(&manifest).unwrap();
    if !create_test_link(&manifest, &dir.path().join("manifest.used.json")) {
        return;
    }
    let error = convert_grok1(ConvertOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: true,
    })
    .expect_err("reject a hard-linked output before copying");
    assert!(error.to_string().contains("hard links"), "{error}");
    assert_eq!(fs::read(&manifest).unwrap(), original);
    assert!(!dir.path().join("artifact.index.json").exists());
}

#[test]
fn plain_smoke_rerun_preserves_a_read_only_summary_and_index() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let smoke = |block| {
        smoke_grok1(SmokeOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: dir.path(),
            block,
            include_embedding: false,
            include_final_norm: false,
            dry_run: true,
        })
    };
    smoke(0).unwrap();
    let summary = dir.path().join("smoke.summary.md");
    let index = dir.path().join("smoke.index.json");
    let saved = fs::read(&summary).unwrap();
    let saved_index = fs::read(&index).unwrap();
    let original = fs::metadata(&summary).unwrap().permissions();
    let mut locked = original.clone();
    locked.set_readonly(true);
    fs::set_permissions(&summary, locked).unwrap();
    let result = smoke(1);
    fs::set_permissions(&summary, original).unwrap();
    let error = result.expect_err("reject replacing a protected summary");
    assert!(error.to_string().contains("read-only"), "{error}");
    assert_eq!(fs::read(summary).unwrap(), saved);
    assert_eq!(fs::read(index).unwrap(), saved_index);
}

#[cfg(unix)]
#[test]
fn private_manifest_stays_private_on_creation_and_overwrite() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let copy = dir.path().join("manifest.used.json");
    fs::set_permissions(&manifest, fs::Permissions::from_mode(0o400)).unwrap();
    for run in [convert_grok1, convert_grok1_with_receipt] {
        run(ConvertOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: dir.path(),
            format: GROK1_ARTIFACT_FORMAT,
            protect_routers: true,
            protect_norms: true,
            dry_run: true,
        })
        .unwrap();
        assert_eq!(
            fs::metadata(&copy).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(fs::read(&manifest).unwrap(), fs::read(&copy).unwrap());
        fs::set_permissions(&copy, fs::Permissions::from_mode(0o644)).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn only_receipt_emission_needs_readable_sidecars() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let options = |block| SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        block,
        include_embedding: false,
        include_final_norm: false,
        dry_run: true,
    };
    smoke_grok1_with_receipt(options(0)).unwrap();
    let receipt = dir.path().join("smoke.receipt.json");
    let warnings = dir.path().join("smoke.warnings.json");
    let summary = dir.path().join("smoke.summary.md");
    let saved = fs::read(&summary).unwrap();
    let original = fs::metadata(&warnings).unwrap().permissions();
    fs::set_permissions(&warnings, fs::Permissions::from_mode(0o200)).unwrap();
    // Privileged test runners may still be able to read an owner-write-only file.
    if fs::File::open(&warnings).is_err() {
        let error = smoke_grok1_with_receipt(options(1)).unwrap_err();
        assert!(error.to_string().contains("hashing"));
        assert_eq!(fs::read(&summary).unwrap(), saved);
        fs::set_permissions(&warnings, original).unwrap();
        verify_artifact_receipt(&receipt).unwrap();
        fs::set_permissions(&warnings, fs::Permissions::from_mode(0o200)).unwrap();
    }
    smoke_grok1(options(1)).unwrap();
    assert!(!receipt.exists());
    assert_ne!(fs::read(summary).unwrap(), saved);
}

#[cfg(any(unix, windows))]
#[test]
fn prior_summary_and_receipt_reject_hard_link_aliases() {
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
    let receipt = dir.path().join("smoke.receipt.json");
    let summary = dir.path().join("smoke.summary.md");
    let alias = dir.path().join("alias");
    for path in [&summary, &receipt] {
        if !create_test_link(path, &alias) {
            return;
        }
        let error = run().unwrap_err().to_string();
        assert!(error.contains("multiple hard links"), "{error}");
        assert_eq!(fs::read(&alias).unwrap(), fs::read(path).unwrap());
        verify_artifact_receipt(&receipt).unwrap();
        fs::remove_file(&alias).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn plain_smoke_reuses_summary_in_a_nonwritable_directory() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let run = |block, dry_run| {
        smoke_grok1(SmokeOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: dir.path(),
            block,
            include_embedding: false,
            include_final_norm: false,
            dry_run,
        })
    };
    run(0, true).unwrap();
    let summary = dir.path().join("smoke.summary.md");
    let before = fs::metadata(&summary).unwrap();
    let original = fs::metadata(dir.path()).unwrap().permissions();
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o555)).unwrap();
    let restricted = tempfile::NamedTempFile::new_in(dir.path()).is_err();
    let rerun = run(1, true);
    fs::set_permissions(dir.path(), original).unwrap();
    assert_eq!(
        fs::read_to_string(&summary).unwrap(),
        smoke_summary(&rerun.unwrap())
    );
    if restricted {
        assert_eq!(fs::metadata(&summary).unwrap().ino(), before.ino());
        let index = dir.path().join("smoke.index.json");
        let saved = (fs::read(&summary).unwrap(), fs::read(&index).unwrap());
        for dry_run in [false, true] {
            if dry_run {
                fs::remove_file(dir.path().join("smoke.warnings.json")).unwrap();
            }
            let mode = fs::metadata(dir.path()).unwrap().permissions();
            fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o555)).unwrap();
            let failed = run(2, dry_run);
            fs::set_permissions(dir.path(), mode).unwrap();
            assert!(failed.is_err());
            assert_eq!(fs::read(&summary).unwrap(), saved.0);
            assert_eq!(fs::read(&index).unwrap(), saved.1);
        }
    }
    let retry = run(2, true).unwrap();
    assert_eq!(fs::read_to_string(summary).unwrap(), smoke_summary(&retry));
}
