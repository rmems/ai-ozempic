#![cfg(all(target_os = "linux", feature = "cli"))]

use std::fs;
use std::process::Command;

const CLI: &str = env!(concat!("CARGO_BIN_EXE_", env!("CARGO_PKG_NAME")));
const MANIFEST: &str = "dissect/grok-1/baseline.json";

fn namespace_unavailable(stderr: &str) -> bool {
    stderr.starts_with("unshare: unshare failed: Operation not permitted")
        || stderr.starts_with("unshare: write failed /proc/self/uid_map: Operation not permitted")
        || stderr.starts_with("unshare: write failed /proc/self/gid_map: Operation not permitted")
}

const MOUNT_CHECKS: &str = r#"
cli=$1
root=$2
out="$root/bundle"
mount --bind "$root/copy" "$out/smoke.summary.md" || exit 77
if "$cli" smoke-grok1 --manifest "$3" --output-root "$out" \
    --block 1 --dry-run --emit-receipt > "$root/log" 2>&1; then exit 1; fi
grep -q 'cannot replace mounted output' "$root/log"
umount "$out/smoke.summary.md"
cp "$3" "$root/input.json"
mount --bind "$root/input.json" "$out/smoke.warnings.json"
if "$cli" smoke-grok1 --manifest "$root/input.json" --output-root "$out" \
    --block 1 --dry-run --emit-receipt > "$root/log" 2>&1; then exit 1; fi
grep -q 'cannot replace mounted output.*smoke.warnings.json' "$root/log"
cmp "$3" "$root/input.json"
umount "$out/smoke.warnings.json"
touch "$out/manifest.used.json"
mount --bind "$root/input.json" "$out/manifest.used.json"
if "$cli" convert-grok1 --manifest "$root/input.json" --output-root "$out" \
    --dry-run --emit-receipt > "$root/conversion.log" 2>&1; then exit 1; fi
grep -q 'cannot replace mounted output.*manifest.used.json' "$root/conversion.log"
cmp "$3" "$root/input.json"
"#;

fn check_mounted_rerun(root: &std::path::Path) {
    let output = Command::new("unshare")
        .args([
            "--user",
            "--map-root-user",
            "--mount",
            "--propagation",
            "private",
        ])
        .args(["sh", "-eu", "-c", MOUNT_CHECKS, "receipt-mount"])
        .arg(CLI)
        .arg(root)
        .arg(MANIFEST)
        .env("LC_ALL", "C")
        .output();
    let output = match output {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        result => result.unwrap(),
    };
    let stderr = String::from_utf8_lossy(&output.stderr);
    if output.status.code() == Some(77) || namespace_unavailable(&stderr) {
        eprintln!("mount namespace unavailable: {stderr}");
        return;
    }
    assert!(output.status.success(), "{stderr}");
}

/// Always generate and verify a real bundle. Exercise the bind mount inside
/// a private child namespace where the host allows unprivileged mounts.
#[test]
fn smoke_rejects_same_filesystem_bind_mount_before_cleanup() {
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("bundle");
    let created = Command::new(CLI)
        .args(["smoke-grok1", "--manifest", MANIFEST, "--output-root"])
        .arg(&out)
        .args(["--block", "0", "--dry-run", "--emit-receipt"])
        .status()
        .unwrap();
    assert!(created.success());
    let summary = out.join("smoke.summary.md");
    let receipt = out.join("smoke.receipt.json");
    let original = fs::read(&receipt).unwrap();
    let saved = fs::read(&summary).unwrap();
    fs::write(root.path().join("copy"), &saved).unwrap();

    check_mounted_rerun(root.path());

    assert_eq!(fs::read(&receipt).unwrap(), original);
    assert_eq!(fs::read(&summary).unwrap(), saved);
    let verified = Command::new(CLI)
        .args(["verify-artifact-receipt", "--receipt"])
        .arg(receipt)
        .status()
        .unwrap();
    assert!(verified.success());
}

#[test]
fn restricted_runner_only_skips_known_namespace_setup_errors() {
    assert!(namespace_unavailable(
        "unshare: write failed /proc/self/uid_map: Operation not permitted"
    ));
    assert!(!namespace_unavailable(
        "smoke-grok1: Operation not permitted"
    ));
}
