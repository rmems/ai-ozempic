#![cfg(target_os = "linux")]
//! Keep this test in its own process. The umask affects every thread.

use ai_ozempic::artifact::{SmokeOptions, smoke_grok1_with_receipt, verify_artifact_receipt};
use rustix::{fs::Mode, process::umask};
use std::{fs, path::Path};

struct RestoreMask(Mode);

impl Drop for RestoreMask {
    fn drop(&mut self) {
        umask(self.0);
    }
}

#[test]
fn unreadable_staged_summary_preserves_the_previous_bundle() {
    let dir = tempfile::tempdir().unwrap();
    let run = |block| {
        smoke_grok1_with_receipt(SmokeOptions {
            checkpoint: None,
            manifest: Path::new("dissect/grok-1/baseline.json"),
            block,
            include_embedding: false,
            include_final_norm: false,
            output_root: dir.path(),
            dry_run: true,
        })
    };
    run(0).unwrap();
    let receipt = dir.path().join("smoke.receipt.json");
    {
        // Removing directory search bits must not affect file-only rollback.
        let _restore = RestoreMask(umask(Mode::XUSR));
        run(1).unwrap();
        verify_artifact_receipt(&receipt).unwrap();
    }
    let saved = fs::read(&receipt).unwrap();
    let retry = {
        // Restore before the test harness and coverage runtime flush files.
        let _restore = RestoreMask(umask(Mode::RUSR));
        run(2)
    };
    if !rustix::process::geteuid().is_root() {
        let err = retry.as_ref().unwrap_err();
        assert!(err.to_string().contains("Permission denied"), "{err}");
    }
    assert_eq!(fs::read(&receipt).unwrap() == saved, retry.is_err());
    verify_artifact_receipt(&receipt).unwrap();
    check_probe_under_restrictive_mask(dir.path());
    check_plain_reruns(0o477);
    if !rustix::process::geteuid().is_root() {
        check_plain_reruns(0o277);
    }
}

fn check_plain_reruns(mask: u32) {
    let dir = tempfile::tempdir().unwrap();
    let _restore = RestoreMask(umask(Mode::from_bits_truncate(mask)));
    for block in [0, 1] {
        let result = ai_ozempic::artifact::smoke_grok1(SmokeOptions {
            checkpoint: None,
            manifest: Path::new("dissect/grok-1/baseline.json"),
            block,
            include_embedding: false,
            include_final_norm: false,
            output_root: dir.path(),
            dry_run: true,
        });
        if rustix::process::geteuid().is_root() {
            result.unwrap();
        } else {
            let err = result.unwrap_err();
            assert!(err.to_string().contains("Permission denied"), "{err}");
            assert!(!dir.path().join("smoke.summary.md").exists());
            assert!(!dir.path().join("smoke.index.json").exists());
        }
    }
}

fn check_probe_under_restrictive_mask(root: &Path) {
    let left = root.join("Case.json");
    let right = root.join("case.json");
    fs::write(&left, b"fixture").unwrap();
    let aliases = right.try_exists().unwrap();
    fs::remove_file(&left).unwrap();
    let _restore = RestoreMask(umask(Mode::from_bits_truncate(0o177)));
    let result = ai_ozempic::core::stream::reject_manifest_collisions(&right, Some(&left));
    if aliases {
        assert!(result.unwrap_err().to_string().contains("collides"));
    } else {
        result.unwrap();
    }
}
