use super::*;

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
