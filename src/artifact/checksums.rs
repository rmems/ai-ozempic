use super::*;

const CHECKSUMS_FILE: &str = "checksums.json";

pub(super) fn validate_checkpoint_checksums(checkpoint: &Path) -> Result<()> {
    let checksums = checkpoint.join(CHECKSUMS_FILE);
    if !checksums.exists() {
        return Ok(());
    }
    let checkpoint_root = checkpoint.canonicalize().map_err(|e| {
        GrokOzempicError::ArtifactValidation(format!(
            "failed to canonicalize checkpoint root {}: {e}",
            checkpoint.display()
        ))
    })?;
    let map = load_checksums_file(&checksums)?;
    for (relative, expected) in map {
        let path = resolve_checkpoint_checksum_entry_path(checkpoint, &relative)?;
        let canonical_path = path.canonicalize().map_err(|e| {
            GrokOzempicError::ArtifactValidation(format!(
                "failed to canonicalize checksum entry {}: {e}",
                path.display()
            ))
        })?;
        if !canonical_path.starts_with(&checkpoint_root) {
            return Err(GrokOzempicError::ArtifactValidation(format!(
                "checksum entry resolves outside checkpoint root: {}",
                path.display()
            )));
        }
        if !canonical_path.is_file() {
            return Err(GrokOzempicError::ArtifactValidation(format!(
                "checksum entry references missing file: {}",
                path.display()
            )));
        }
        let actual = sha256_file(&canonical_path)?;
        if normalize_checksum(&expected) != actual {
            return Err(GrokOzempicError::ArtifactValidation(format!(
                "checksum mismatch for {}: expected {}, got sha256:{}",
                path.display(),
                expected,
                actual
            )));
        }
    }
    Ok(())
}

pub(super) fn load_checksums_file(path: &Path) -> Result<BTreeMap<String, String>> {
    let bytes = fs::read(path)?;
    serde_json::from_slice(&bytes).map_err(|e| {
        GrokOzempicError::ArtifactValidation(format!(
            "failed to parse checksum map {}: {e}",
            path.display()
        ))
    })
}

pub(super) fn sha256_file(path: &Path) -> Result<String> {
    Ok(file_digest(path)?.1)
}

pub(super) fn file_digest(path: &Path) -> Result<(u64, String)> {
    let mut file = fs::File::open(path)?;
    let mut byte_count = 0;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        byte_count += read as u64;
        hasher.update(&buf[..read]);
    }
    Ok((byte_count, hex_lower(&hasher.finalize())))
}

/// Lowercase hex for a digest.
///
/// `sha2` 0.11 returns `hybrid_array::Array`, which does not implement
/// `LowerHex`, so the old `format!("{:x}", …)` no longer compiles. Formatting the
/// bytes directly keeps the output byte-for-byte identical to what 0.10 produced,
/// which matters because these strings are written into GOZ1 artifact indexes and
/// compared against previously recorded checksums.
pub(super) fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        // Infallible for String; the Result exists only to satisfy the trait.
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn normalize_checksum(value: &str) -> String {
    let lower = value.to_ascii_lowercase();
    lower.strip_prefix("sha256:").unwrap_or(&lower).to_string()
}

/// True when a value is dressed as a content digest (`sha256:…`).
/// Plan fingerprints must not use that prefix; stripping it would restore
/// the self-compare-as-sha256 theater this field was renamed to end.
pub(super) fn has_content_digest_prefix(value: &str) -> bool {
    let lower = value.trim().to_ascii_lowercase();
    lower.starts_with("sha256:") || lower.starts_with("sha-256:")
}

fn resolve_checkpoint_checksum_entry_path(checkpoint: &Path, relative: &str) -> Result<PathBuf> {
    let relative_path = Path::new(relative);
    if relative_path.is_absolute()
        || relative_path
            .components()
            .any(|component| matches!(component, Component::ParentDir | Component::Prefix(_)))
    {
        return Err(GrokOzempicError::ArtifactValidation(format!(
            "illegal path traversal or absolute path in checksum relative path: {relative}"
        )));
    }
    Ok(checkpoint.join(relative_path))
}
