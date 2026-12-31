use super::*;

#[cfg(unix)]
#[test]
fn in_place_copy_rejects_identical_open_files() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    fs::set_permissions(&manifest, fs::Permissions::from_mode(0o600)).unwrap();
    let original = fs::read(&manifest).unwrap();
    let result = output::prepare_copy(&manifest, &manifest);
    assert!(
        matches!(result, Err(error) if error.to_string().contains("aliases the manifest copy"))
    );
    assert_eq!(fs::read(manifest).unwrap(), original);
}

#[cfg(unix)]
#[test]
fn unpublished_copy_preserves_the_previous_bundle_on_cleanup_failure() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let copy = dir.path().join("manifest.used.json");
    let receipt_path = dir.path().join("artifact.receipt.json");
    convert_grok1_with_receipt(ConvertOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: true,
    })
    .unwrap();
    fs::set_permissions(&copy, fs::Permissions::from_mode(0o644)).unwrap();
    fs::set_permissions(&manifest, fs::Permissions::from_mode(0o600)).unwrap();
    let staged = output::prepare_copy(&manifest, &copy).unwrap();
    let previous = receipt::OutputPermissions {
        receipt: Some(fs::metadata(&receipt_path).unwrap().permissions()),
        summary: None,
    };
    // A directory cannot be unlinked as a file. Simulate failure on the first removal.
    let result = output::invalidate_then_publish(Some(staged), || {
        receipt::clear_previous_output(
            previous,
            dir.path(),
            &dir.path().join("conversion.summary.md"),
        )
    });
    assert!(result.is_err());
    assert_eq!(fs::metadata(&copy).unwrap().mode() & 0o777, 0o644);
    verify_artifact_receipt(&receipt_path).unwrap();
}

#[test]
fn malformed_digest_preserves_the_prior_receipt() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let smoke = || SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        block: 0,
        include_embedding: false,
        include_final_norm: false,
        dry_run: true,
    };
    smoke_grok1_with_receipt(smoke()).unwrap();
    let path = dir.path().join("smoke.receipt.json");
    let mut receipt = verify_artifact_receipt(&path).unwrap();
    for digest in ["damaged".to_owned(), "A".repeat(64), "x".repeat(64)] {
        receipt.files[0].sha256 = digest;
        let bytes = serde_json::to_vec(&receipt).unwrap();
        fs::write(&path, &bytes).unwrap();
        for run in [smoke_grok1, smoke_grok1_with_receipt] {
            let error = run(smoke()).unwrap_err().to_string();
            assert!(error.contains("invalid SHA-256 digest"), "{error}");
            assert!(error.contains("move it aside"));
            assert_eq!(fs::read(&path).unwrap(), bytes);
        }
    }
}

#[cfg(unix)]
#[test]
fn plain_conversion_can_tighten_a_write_only_copy() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let root = tempfile::tempdir().unwrap();
    let input = write_manifest(root.path());
    let copy = root.path().join("manifest.used.json");
    fs::write(&copy, b"old").unwrap();
    fs::set_permissions(&input, fs::Permissions::from_mode(0o600)).unwrap();
    fs::set_permissions(&copy, fs::Permissions::from_mode(0o204)).unwrap();
    convert_grok1(ConvertOptions {
        checkpoint: None,
        manifest: &input,
        output_root: root.path(),
        format: GROK1_ARTIFACT_FORMAT,
        protect_routers: true,
        protect_norms: true,
        dry_run: true,
    })
    .unwrap();
    assert_eq!(fs::metadata(&copy).unwrap().mode() & 0o777, 0o200);
    fs::set_permissions(&copy, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(fs::read(copy).unwrap(), fs::read(input).unwrap());
}

#[cfg(target_os = "linux")]
#[test]
fn mount_check_distinguishes_a_same_directory_file_from_a_mount_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("receipt.json");
    fs::write(&file, b"{}").unwrap();
    receipt::reject_file_mount(&file).unwrap();
    // procfs exposes a mount boundary without requiring mount privileges.
    let procfs = Path::new("/proc");
    if procfs.join("self/mountinfo").exists() {
        let error = receipt::reject_file_mount(procfs).unwrap_err();
        assert!(error.to_string().contains("mounted output"));
    }
}

#[test]
fn interrupted_summary_transitions_allow_retry_at_every_byte() {
    let marker = output::INCOMPLETE;
    let summary = b"# Grok-1 smoke summary\n\n- status: PASS\n- block: block_001\n";
    let mut bytes = summary.to_vec();
    for (i, byte) in marker.iter().enumerate() {
        bytes[i] = *byte;
        assert!(output::recognized_bytes(&bytes, summary));
    }
    bytes.truncate(marker.len());
    for byte in &summary[marker.len()..] {
        bytes.push(*byte);
        assert!(output::recognized_bytes(&bytes, summary));
    }
    for i in 0..marker.len() {
        bytes[i] = summary[i];
        assert!(output::recognized_bytes(&bytes, summary));
        // Interrupt invalidation again after every possible prefix.
        let mut retry = bytes.clone();
        for (j, byte) in marker.iter().enumerate() {
            retry[j] = *byte;
            assert!(output::recognized_bytes(&retry, summary));
        }
    }
    bytes.push(b'!');
    assert!(!output::recognized_bytes(&bytes, summary));
}

struct InterruptedFile {
    file: fs::File,
    remaining: usize,
}

impl std::io::Write for InterruptedFile {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = self.file.write(&bytes[..bytes.len().min(self.remaining)])?;
        self.remaining -= n;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

impl std::io::Seek for InterruptedFile {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.file.seek(pos)
    }
}

#[test]
fn plain_retry_recovers_short_body_and_header_writes() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let run = || {
        smoke_grok1(SmokeOptions {
            checkpoint: None,
            manifest: &manifest,
            output_root: dir.path(),
            block: 1,
            include_embedding: false,
            include_final_norm: false,
            dry_run: true,
        })
    };
    let expected = smoke_summary(&run().unwrap());
    let path = dir.path().join("smoke.summary.md");
    let body_len = expected.len() - output::INCOMPLETE.len();
    for remaining in [0, 3, body_len + 12] {
        let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        output::mark_incomplete(&file).unwrap();
        let err = output::write_in_place(InterruptedFile { file, remaining }, expected.as_bytes())
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::WriteZero);
        run().unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), expected);
    }
}

#[cfg(unix)]
#[test]
fn interrupted_summary_retries_with_a_write_only_index() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    let run = |block| {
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
    run(0).unwrap();
    let path = dir.path().join("smoke.summary.md");
    fs::write(&path, output::INCOMPLETE).unwrap();
    let index = dir.path().join("smoke.index.json");
    fs::set_permissions(&index, fs::Permissions::from_mode(0o200)).unwrap();
    let expected = smoke_summary(&run(1).unwrap());
    let body = expected.len() - output::INCOMPLETE.len();
    for remaining in [3, body + 5] {
        let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        output::mark_incomplete(&file).unwrap();
        let writer = InterruptedFile { file, remaining };
        output::write_in_place(writer, expected.as_bytes()).unwrap_err();
        run(1).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), expected);
    }
    fs::write(&path, b"unrelated").unwrap();
    assert!(run(1).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"unrelated");
}

#[test]
fn failed_summary_removal_keeps_receipt_evidence() {
    let root = tempfile::tempdir().unwrap();
    let receipt = root.path().join("smoke.receipt.json");
    fs::write(&receipt, b"evidence").unwrap();
    let permissions = fs::metadata(&receipt).unwrap().permissions();
    let previous = receipt::OutputPermissions {
        receipt: Some(permissions.clone()),
        summary: Some(permissions),
    };
    // A directory makes removal fail on privileged and unprivileged runners.
    receipt::clear_previous_output(previous, &receipt, root.path()).unwrap_err();
    assert_eq!(fs::read(receipt).unwrap(), b"evidence");
}

#[test]
fn receipt_removal_failure_restores_the_verified_summary() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = write_manifest(dir.path());
    smoke_grok1_with_receipt(SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        block: 0,
        include_embedding: false,
        include_final_norm: false,
        dry_run: true,
    })
    .unwrap();
    let summary = dir.path().join("smoke.summary.md");
    let receipt = dir.path().join("smoke.receipt.json");
    let before = fs::read(&summary).unwrap();
    let err = output::remove_pair_with(
        &summary,
        || {
            assert!(!summary.try_exists()?);
            Err(std::io::Error::other("injected receipt failure"))
        },
        |_| panic!("no disposal on rollback"),
        &mut std::io::sink(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("injected receipt failure"));
    assert_eq!(fs::read(&summary).unwrap(), before);
    verify_artifact_receipt(&receipt).unwrap();
}

#[test]
fn backup_cleanup_failure_does_not_abort_publication() {
    let dir = tempfile::tempdir().unwrap();
    let summary = dir.path().join("smoke.summary.md");
    let receipt = dir.path().join("smoke.receipt.json");
    fs::write(&summary, b"old").unwrap();
    fs::write(&receipt, b"receipt").unwrap();
    let mut leftover = None;
    output::remove_pair_with(
        &summary,
        || fs::remove_file(&receipt),
        |mut backup| {
            assert!(!receipt.try_exists()?);
            leftover = Some(backup.to_path_buf());
            backup.disable_cleanup(true);
            Err(std::io::ErrorKind::PermissionDenied.into())
        },
        // An empty slice rejects the diagnostic with WriteZero.
        &mut &mut [][..],
    )
    .unwrap();
    let backup = leftover.expect("backup disposal was attempted");
    assert_eq!(fs::read(backup).unwrap(), b"old");
    let manifest = write_manifest(dir.path());
    smoke_grok1_with_receipt(SmokeOptions {
        checkpoint: None,
        manifest: &manifest,
        output_root: dir.path(),
        block: 1,
        include_embedding: false,
        include_final_norm: false,
        dry_run: true,
    })
    .unwrap();
    verify_artifact_receipt(&receipt).unwrap();
}

#[test]
fn missing_sidecars_require_creation_even_for_privileged_runners() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let manifest = write_manifest(root);
    let index = root.join("smoke.index.json");
    let summary = root.join("smoke.summary.md");
    fs::write(&index, b"old index").unwrap();
    fs::write(&summary, b"old summary").unwrap();
    for missing in [ARTIFACT_META_FILE, "smoke.warnings.json"] {
        let result = output::check_destinations(
            root,
            &manifest,
            false,
            ["smoke.index.json", missing].into_iter(),
            |_| Err(std::io::ErrorKind::PermissionDenied.into()),
        );
        assert!(result.is_err());
        assert_eq!(fs::read(&index).unwrap(), b"old index");
        assert_eq!(fs::read(&summary).unwrap(), b"old summary");
    }
}
