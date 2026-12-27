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
log="$root/log"
trap 'if [ "$?" -ne 0 ] && [ -f "$log" ]; then cat "$log" >&2; fi' EXIT
mount --bind "$root/copy" "$out/smoke.summary.md"
if "$cli" smoke-grok1 --manifest "$3" --output-root "$out" \
    --block 1 --dry-run --emit-receipt > "$log" 2>&1; then exit 1; fi
grep -q 'cannot replace mounted output' "$log"
umount "$out/smoke.summary.md"
cp "$3" "$root/input.json"
mount --bind "$root/input.json" "$out/smoke.warnings.json"
if "$cli" smoke-grok1 --manifest "$root/input.json" --output-root "$out" \
    --block 1 --dry-run --emit-receipt > "$log" 2>&1; then exit 1; fi
grep -q 'cannot replace mounted output.*smoke.warnings.json' "$log"
cmp "$3" "$root/input.json"
umount "$out/smoke.warnings.json"
touch "$out/manifest.used.json"
mount --bind "$root/input.json" "$out/manifest.used.json"
if "$cli" convert-grok1 --manifest "$root/input.json" --output-root "$out" \
    --dry-run --emit-receipt > "$log" 2>&1; then exit 1; fi
grep -q 'cannot replace mounted output.*manifest.used.json' "$log"
cmp "$3" "$root/input.json"
umount "$out/manifest.used.json"

cp "$3" "$out/manifest.used.json"
mount --bind "$out/manifest.used.json" "$root/input.json"
if "$cli" convert-grok1 --manifest "$root/input.json" --output-root "$out" \
    --dry-run --emit-receipt > "$log" 2>&1; then exit 1; fi
grep -q 'input manifest aliases the manifest copy' "$log"
cmp "$3" "$out/manifest.used.json"
umount "$root/input.json"

mkdir "$root/alias"
mount --bind "$out" "$root/alias"
cp "$3" "$out/warnings.json"
if "$cli" convert-grok1 --manifest "$root/alias/warnings.json" --output-root "$out" \
    --dry-run > "$log" 2>&1; then exit 1; fi
grep -q 'input manifest aliases the metadata output' "$log"
cmp "$3" "$out/warnings.json"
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
    if namespace_unavailable(&stderr) {
        eprintln!("mount namespace unavailable: {stderr}");
        return;
    }
    assert!(
        output.status.success(),
        "mount checks failed: {}\n{stderr}",
        String::from_utf8_lossy(&output.stdout)
    );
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

#[test]
fn unreadable_staged_summary_preserves_the_previous_bundle() {
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("bundle");
    let args = [
        "smoke-grok1",
        "--manifest",
        MANIFEST,
        "--dry-run",
        "--emit-receipt",
        "--block",
    ];
    let first = Command::new(CLI)
        .args(args)
        .args(["0", "--output-root"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(first.status.success());
    let receipt = out.join("smoke.receipt.json");
    let saved = fs::read(&receipt).unwrap();
    let retry = Command::new("sh")
        .args(["-c", r#"umask 0400; exec "$@""#, "masked"])
        .arg(CLI)
        .args(args)
        .args(["1", "--output-root"])
        .arg(&out)
        .output()
        .unwrap();
    // Privileged processes can still reopen a mode-0200 file.
    if !retry.status.success() {
        assert!(String::from_utf8_lossy(&retry.stderr).contains("Permission denied"));
        assert_eq!(fs::read(&receipt).unwrap(), saved);
    }
    let verified = Command::new(CLI)
        .args(["verify-artifact-receipt", "--receipt"])
        .arg(receipt)
        .output()
        .unwrap();
    assert!(verified.status.success());
}
