//! Input and output collision checks shared by the CLI and library.
use super::manifest_env_paths;
use crate::error::{AiOzempicError, Result};
use std::path::{Path, PathBuf};

/// Absolute path key for collision checks (canonicalize when possible).
fn path_key(path: &Path) -> PathBuf {
    if let Ok(c) = path.canonicalize() {
        return c;
    }
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

/// True when `a` and `b` name the same file identity (hard links included).
///
/// Pathname equality alone misses hard-linked aliases on Unix: two distinct
/// paths can share an inode, and `File::create` would truncate the shared data.
fn same_file_identity(a: &Path, b: &Path) -> bool {
    if path_key(a) == path_key(b) {
        return true;
    }
    same_inode_if_both_exist(a, b)
}

#[cfg(unix)]
fn same_inode_if_both_exist(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
        _ => false,
    }
}

#[cfg(windows)]
fn same_inode_if_both_exist(a: &Path, b: &Path) -> bool {
    fn identity(path: &Path) -> std::io::Result<(u64, u64)> {
        use std::os::windows::fs::OpenOptionsExt;
        let handle = std::fs::OpenOptions::new().access_mode(0).open(path)?;
        let info = winapi_util::file::information(&handle)?;
        Ok((info.volume_serial_number(), info.file_index()))
    }
    matches!((identity(a), identity(b)), (Ok(a), Ok(b)) if a == b)
}

#[cfg(not(any(unix, windows)))]
fn same_inode_if_both_exist(_a: &Path, _b: &Path) -> bool {
    false
}

fn is_quantize_weight_file(path: &Path) -> bool {
    // Use OsStr extension (not full file_name UTF-8) so non-UTF-8 basenames with
    // ASCII ".npy"/".safetensors" still participate in collision checks — matching
    // stream::collect_*_shards which filter via Path::extension.
    match path.extension().and_then(|ext| ext.to_str()) {
        Some(ext) => {
            let ext = ext.to_ascii_lowercase();
            ext == "npy" || ext == "safetensors"
        }
        None => false,
    }
}

fn reject_manifest_collision(output: &Path, manifest: &Path) -> Result<()> {
    if same_file_identity(manifest, output) {
        return Err(AiOzempicError::InvalidConfig(format!(
            "--output collides with classification manifest ({}); refuse to overwrite",
            manifest.display()
        )));
    }
    Ok(())
}

fn weight_collides_with_output(path: &Path, output: &Path) -> bool {
    path.is_file() && is_quantize_weight_file(path) && same_file_identity(path, output)
}

fn reject_input_weight_collisions(input_dir: &Path, output: &Path) -> Result<()> {
    for entry in std::fs::read_dir(input_dir)? {
        let path = entry?.path();
        if weight_collides_with_output(&path, output) {
            return Err(AiOzempicError::InvalidConfig(format!(
                "--output collides with input weight file {}; refuse to truncate quantization input",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Reject `--output` when it would overwrite an input weight file or a configured manifest.
pub fn reject_output_path_collisions(
    input_dir: &Path,
    output: &Path,
    manifest: Option<&Path>,
) -> Result<()> {
    if let Some(path) = manifest {
        reject_manifest_collision(output, path)?;
    }
    for path in manifest_env_paths() {
        reject_manifest_collision(output, &path)?;
    }
    reject_input_weight_collisions(input_dir, output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn path_key_matches_on_canonical_paths() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let a = dir.join("w.npy");
        fs::write(&a, b"x").unwrap();
        assert!(same_file_identity(&a, &a));
    }

    #[cfg(any(unix, windows))]
    fn create_test_link(source: &Path, link: &Path) -> bool {
        match fs::hard_link(source, link) {
            Ok(()) => true,
            Err(error) if error.kind() == std::io::ErrorKind::Unsupported => false,
            #[cfg(windows)]
            Err(error) if matches!(error.raw_os_error(), Some(1 | 50)) => false,
            Err(error) => panic!("cannot create hard-link fixture: {error}"),
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn hard_link_alias_detected() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let weight = dir.join("w.npy");
        let alias = dir.join("alias_out.goz1");
        fs::write(&weight, b"payload").unwrap();
        if !create_test_link(&weight, &alias) {
            return;
        }
        assert!(same_file_identity(&weight, &alias));
        let err = reject_input_weight_collisions(dir, &alias).unwrap_err();
        assert!(
            err.to_string().contains("collides"),
            "expected collision, got {err}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn non_utf8_weight_basename_still_checked() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let mut name = b"\xff\xfe_shard".to_vec();
        name.extend_from_slice(b".safetensors");
        let weight = dir.join(OsString::from_vec(name));
        fs::write(&weight, b"payload").unwrap();
        assert!(
            is_quantize_weight_file(&weight),
            "ASCII extension must match even when basename is non-UTF-8"
        );
        let alias = dir.join("out.goz1");
        if !create_test_link(&weight, &alias) {
            return;
        }
        let err = reject_input_weight_collisions(dir, &alias).unwrap_err();
        assert!(
            err.to_string().contains("collides"),
            "expected collision for non-UTF-8 weight hard-link, got {err}"
        );
    }

    #[test]
    fn cli_manifest_collision_detected() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let manifest = dir.join("m.json");
        fs::write(&manifest, b"{}").unwrap();
        let abs = manifest.canonicalize().unwrap();
        let err = reject_output_path_collisions(dir, &abs, Some(&abs)).unwrap_err();
        assert!(
            err.to_string().contains("collides"),
            "expected cli manifest collision, got {err}"
        );
    }

    /// Both explicit and environment manifest paths use this file identity check.
    #[test]
    fn resolved_manifest_path_collides_with_output() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let manifest = dir.join("env-or-cli.json");
        fs::write(&manifest, b"{}").unwrap();
        let abs = manifest.canonicalize().unwrap();

        let err = reject_manifest_collision(&abs, &abs).unwrap_err();
        assert!(
            err.to_string().contains("collides"),
            "expected manifest/output identity collision, got {err}"
        );
    }
}
