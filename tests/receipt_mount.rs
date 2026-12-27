#![cfg(all(target_os = "linux", feature = "cli"))]

use std::process::Command;

/// Requires util-linux and unprivileged user namespaces. The bind mount lives
/// only in the child namespace and disappears when the child exits.
#[test]
fn smoke_rejects_same_filesystem_bind_mount_before_cleanup() {
    let root = tempfile::tempdir().unwrap();
    let output = Command::new("unshare")
        .args([
            "--user",
            "--map-root-user",
            "--mount",
            "--propagation",
            "private",
        ])
        .args([
            "sh",
            "-eu",
            "-c",
            r#"
            cli=$1
            root=$2
            out="$root/bundle"
            smoke() {
                "$cli" smoke-grok1 --manifest dissect/grok-1/baseline.json --output-root "$out" \
                    --block "$1" --dry-run --emit-receipt
            }
            smoke 0
            cp "$out/smoke.summary.md" "$root/copy"
            cp "$out/smoke.receipt.json" "$root/receipt"
            mount --bind "$root/copy" "$out/smoke.summary.md" || exit 77
            if smoke 1 > "$root/log" 2>&1; then exit 1; fi
            grep -q 'cannot replace mounted output' "$root/log"
            cmp "$root/receipt" "$out/smoke.receipt.json"
            "$cli" verify-artifact-receipt --receipt "$out/smoke.receipt.json"
        "#,
            "receipt-mount",
        ])
        .arg(env!(concat!("CARGO_BIN_EXE_", env!("CARGO_PKG_NAME"))))
        .arg(root.path())
        .env("LC_ALL", "C")
        .output();
    let output = match output {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        result => result.unwrap(),
    };
    let stderr = String::from_utf8_lossy(&output.stderr);
    if output.status.code() == Some(77)
        || stderr.starts_with("unshare: unshare failed: Operation not permitted")
    {
        eprintln!("mount namespace unavailable: {stderr}");
        return;
    }
    assert!(output.status.success(), "{stderr}");
}
