#![cfg(feature = "cli")]

use std::process::Command;

#[test]
fn cli_uses_renamed_binary() {
    let help = Command::new(env!("CARGO_BIN_EXE_ai-ozempic"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("Usage: ai-ozempic"));
}

#[test]
fn manifest_precedence_matches_output_protection() {
    // Only the child process sees these paths. No weights or output files are needed.
    for (new, expected) in [
        ("Cargo.toml/primary.json", "Cargo.toml/primary.json"),
        ("", "Cargo.toml/legacy.json"),
    ] {
        for (output, error, diagnostic_path) in [
            (expected, "collides with classification manifest", expected),
            ("Cargo.toml/unused.goz1", "manifest I/O error", expected),
        ] {
            let result = Command::new(env!("CARGO_BIN_EXE_ai-ozempic"))
                .env("AI_OZEMPIC_MANIFEST", new)
                .env("GROK_OZEMPIC_MANIFEST", "Cargo.toml/legacy.json")
                .args(["quantize-goz1", "--input-dir", "src", "--output", output])
                .output()
                .unwrap();
            let message = String::from_utf8_lossy(&result.stderr);
            assert!(!result.status.success());
            assert!(
                message.contains(error) && message.contains(diagnostic_path),
                "{message}"
            );
        }
    }
}

#[test]
fn inactive_manifest_is_reserved_before_first_write_and_on_retry() {
    let dir = tempfile::tempdir().unwrap();
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_ai-ozempic"))
            .current_dir(dir.path())
            .env("AI_OZEMPIC_MANIFEST", "primary.json")
            .env("GROK_OZEMPIC_MANIFEST", "backup.json")
            .args([
                "quantize-goz1",
                "--input-dir",
                ".",
                "--output",
                "backup.json",
            ])
            .output()
            .unwrap()
    };
    let backup = dir.path().join("backup.json");
    for _ in 0..2 {
        let missing = run();
        assert!(!missing.status.success());
        assert!(String::from_utf8_lossy(&missing.stderr).contains("configured fallback manifest"));
        assert!(!backup.exists());
    }
    std::fs::write(&backup, b"saved").unwrap();
    let existing = run();
    assert!(!existing.status.success());
    assert!(String::from_utf8_lossy(&existing.stderr).contains("configured fallback manifest"));
    assert_eq!(std::fs::read(backup).unwrap(), b"saved");
}

#[cfg(unix)]
#[test]
fn missing_fallback_beneath_a_directory_alias_is_reserved_on_both_runs() {
    let dir = tempfile::tempdir().unwrap();
    let real = dir.path().join("real");
    std::fs::create_dir(&real).unwrap();
    std::os::unix::fs::symlink(&real, dir.path().join("alias")).unwrap();

    let output = real.join("pack.goz1");
    for name in ["alias/pack.goz1/", "alias/pack.goz1/."] {
        ai_ozempic::core::stream::reject_manifest_collisions(&output, Some(&dir.path().join(name)))
            .unwrap();
    }
    for _ in 0..2 {
        let result = Command::new(env!("CARGO_BIN_EXE_ai-ozempic"))
            .current_dir(dir.path())
            .env_remove("AI_OZEMPIC_MANIFEST")
            .env("GROK_OZEMPIC_MANIFEST", "alias/pack.goz1")
            .args([
                "quantize-goz1",
                "--input-dir",
                ".",
                "--manifest",
                "explicit.json",
                "--output",
                "real/pack.goz1",
            ])
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success());
        assert!(error.contains("configured fallback manifest"), "{error}");
        assert!(!real.join("pack.goz1").exists());
    }
}

#[test]
fn explicit_manifest_preserves_both_environment_backups() {
    let dir = tempfile::tempdir().unwrap();
    for output in ["primary.json", "legacy.json"] {
        let path = dir.path().join(output);
        std::fs::write(&path, b"saved manifest").unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_ai-ozempic"))
            .current_dir(dir.path())
            .env("AI_OZEMPIC_MANIFEST", "primary.json")
            .env("GROK_OZEMPIC_MANIFEST", "legacy.json")
            .args([
                "quantize-goz1",
                "--input-dir",
                ".",
                "--manifest",
                "explicit.json",
                "--output",
                output,
            ])
            .output()
            .unwrap();
        assert!(!result.status.success());
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(
            error.contains("configured fallback manifest") && error.contains(output),
            "{error}"
        );
        assert_eq!(std::fs::read(path).unwrap(), b"saved manifest");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn non_utf8_primary_manifest_is_used_and_protected() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let dir = tempfile::tempdir().unwrap();
    let manifest = OsStr::from_bytes(b"manifest-\xff.json");
    std::fs::write(dir.path().join(manifest), b"invalid manifest JSON").unwrap();
    for (output, expected) in [
        (manifest, "collides with classification manifest"),
        (OsStr::new("output.goz1"), "manifest parse error"),
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_ai-ozempic"))
            .current_dir(dir.path())
            .env("AI_OZEMPIC_MANIFEST", manifest)
            .env("GROK_OZEMPIC_MANIFEST", "legacy.json")
            .args(["quantize-goz1", "--input-dir", ".", "--output"])
            .arg(output)
            .output()
            .unwrap();
        let message = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success());
        assert!(message.contains(expected), "{message}");
    }
    assert_eq!(
        std::fs::read(dir.path().join(manifest)).unwrap(),
        b"invalid manifest JSON"
    );
}

#[test]
fn renamed_router_api_reports_bad_shapes_and_expert_indices() {
    use ai_ozempic::{OzempicMoE, error::AiOzempicError};
    let mut router = OzempicMoE::new(2, 1, 3);
    assert!(matches!(
        router.set_expert_weights(2, vec![0.; 3]),
        Err(AiOzempicError::ExpertOutOfRange {
            index: 2,
            num_experts: 2
        })
    ));
    assert!(matches!(
        router.set_expert_weights(0, vec![1.]),
        Err(AiOzempicError::DimensionMismatch {
            expected: 3,
            got: 1
        })
    ));
    assert!(matches!(
        router.route(&[]),
        Err(AiOzempicError::DimensionMismatch {
            expected: 3,
            got: 0
        })
    ));
    assert!(matches!(
        router.load_gates_from_fp16_stacked_experts(&[0; 6]),
        Err(AiOzempicError::DimensionMismatch {
            expected: 12,
            got: 6
        })
    ));
    router.set_expert_weights(1, vec![1., 0., 0.]).unwrap();
    assert_eq!(router.route(&[1., 0., 0.]).unwrap().0, vec![1]);
}
