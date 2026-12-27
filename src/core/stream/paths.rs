//! Input and output collision checks shared by the CLI and library.
use super::manifest_env_paths;
use crate::error::{AiOzempicError, Result};
use std::path::{Path, PathBuf};

/// Absolute path key for collision checks (canonicalize when possible).
fn path_key(path: &Path) -> PathBuf {
    #[cfg(unix)]
    if directory_only(path) {
        // absolute() strips a terminal "/." even when the leaf is missing.
        return path.to_owned();
    }
    if let Ok(c) = path.canonicalize() {
        return c;
    }
    let mut current = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    // A dangling link can become valid when the output is created.
    // Resolve relative targets from the link's actual parent, bounding cycles.
    for depth in 0..=40 {
        let Some((parent, name)) = current.parent().zip(current.file_name()) else {
            break;
        };
        #[cfg(unix)]
        if directory_only(&current) {
            break;
        }
        let directory = parent.canonicalize().unwrap_or_else(|_| parent.to_owned());
        let leaf = directory.join(name);
        // Normalize the final parent after traversing the last allowed link.
        if depth == 40 {
            return leaf;
        }
        match leaf.read_link() {
            Ok(target) => current = directory.join(target),
            Err(_) => return leaf,
        }
    }
    current
}

#[cfg(unix)]
fn directory_only(path: &Path) -> bool {
    let bytes = path.as_os_str().as_encoded_bytes();
    bytes.ends_with(b"/") || bytes.ends_with(b"/.")
}

fn same_key(a: &Path, b: &Path) -> std::io::Result<bool> {
    if a.as_os_str() == b.as_os_str() {
        return Ok(true);
    }
    #[cfg(unix)]
    if directory_only(a) || directory_only(b) {
        return Ok(false);
    }
    let Some((left, right)) = a.file_name().zip(b.file_name()) else {
        return Ok(false);
    };
    if left.is_ascii() && right.is_ascii() && !left.eq_ignore_ascii_case(right) {
        return Ok(false);
    }
    missing_alias(a, b, left, right)
}

fn missing_alias(
    a: &Path,
    b: &Path,
    left: &std::ffi::OsStr,
    right: &std::ffi::OsStr,
) -> std::io::Result<bool> {
    // Existing paths are checked by file ID. Ask the actual destination
    // directory how it compares ambiguous missing names, including Unicode.
    if a.exists() || b.exists() {
        return Ok(false);
    }
    let Some((parent, root)) = a.parent().zip(b.parent()) else {
        return Ok(false);
    };
    if parent != root && !same_inode_if_both_exist(parent, root) {
        return Ok(false);
    }
    probe_names(root, left, right)
}

fn probe_names(
    root: &Path,
    left: &std::ffi::OsStr,
    right: &std::ffi::OsStr,
) -> std::io::Result<bool> {
    #[cfg(target_os = "linux")]
    let handle = directory_handle(root, left.len().max(right.len()))?;
    #[cfg(target_os = "linux")]
    let root = handle.as_ref().map_or(root, |(_, path)| path.as_path());
    let probe = private_probe(root)?;
    std::fs::File::create_new(probe.path().join(left))?;
    let matches = probe.path().join(right).try_exists()?;
    probe.close()?;
    Ok(matches)
}

#[cfg(target_os = "linux")]
fn directory_handle(
    root: &Path,
    leaf_len: usize,
) -> std::io::Result<Option<(std::os::fd::OwnedFd, PathBuf)>> {
    use rustix::fs::{Mode, OFlags, open};
    use std::os::fd::AsRawFd;
    // Leave space for the temporary directory without extending a near-PATH_MAX path.
    if root.as_os_str().len() + leaf_len + 32 < 4096 {
        return Ok(None);
    }
    let fd = open(
        root,
        OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    let short = PathBuf::from(format!("/proc/self/fd/{}", fd.as_raw_fd()));
    Ok(Some((fd, short)))
}

fn private_probe(root: &Path) -> std::io::Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let owner = std::fs::Permissions::from_mode(0o700);
        builder.permissions(owner.clone());
        let probe = builder.tempdir_in(root)?;
        // Restore only the private probe's owner bits removed by umask.
        std::fs::set_permissions(probe.path(), owner)?;
        Ok(probe)
    }
    #[cfg(not(unix))]
    builder.prefix(".probe").tempdir_in(root)
}

/// True when `a` and `b` name the same file identity (hard links included).
///
/// Pathname equality alone misses hard-linked aliases on Unix: two distinct
/// paths can share an inode, and `File::create` would truncate the shared data.
fn same_file_identity(a: &Path, b: &Path) -> std::io::Result<bool> {
    Ok(same_key(&path_key(a), &path_key(b))? || same_inode_if_both_exist(a, b))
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
    // Prefer FileIdInfo's 128-bit identifier (including ReFS). The library
    // falls back to a legacy ID on file systems without FileIdInfo support.
    matches!((file_id::get_file_id(a), file_id::get_file_id(b)), (Ok(a), Ok(b)) if a == b)
}

#[cfg(not(any(unix, windows)))]
fn same_inode_if_both_exist(_a: &Path, _b: &Path) -> bool {
    false
}

fn reject_manifest_collision(output: &Path, manifest: &Path) -> Result<()> {
    if same_file_identity(manifest, output)? {
        return Err(AiOzempicError::InvalidConfig(format!(
            "--output collides with classification manifest ({}); refuse to overwrite",
            manifest.display()
        )));
    }
    Ok(())
}

pub(super) fn reject_input_weight_collisions(inputs: &[PathBuf], output: &Path) -> Result<()> {
    let key = path_key(output);
    let exists = output.try_exists()?;
    for path in inputs {
        if same_key(&path_key(path), &key)? || (exists && same_inode_if_both_exist(path, output)) {
            return Err(AiOzempicError::InvalidConfig(format!(
                "--output collides with input weight file {}; refuse to truncate quantization input",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Protect both configured manifest paths during migration, including the legacy fallback.
pub fn reject_manifest_collisions(output: &Path, manifest: Option<&Path>) -> Result<()> {
    let mut configured = manifest
        .into_iter()
        .map(Path::to_owned)
        .chain(manifest_env_paths());
    if let Some(selected) = configured.next() {
        reject_manifest_collision(output, &selected)?;
    }
    // Reserve inactive paths before the first write too, so subsequent
    // runs cannot mistake a prior output for a fallback manifest.
    for backup in configured {
        if same_file_identity(&backup, output)? {
            return Err(AiOzempicError::InvalidConfig(format!(
                "--output collides with a configured fallback manifest ({})",
                backup.display()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn missing_manifest_names_follow_the_destination_filesystem() {
        let dir = tempfile::tempdir().unwrap();
        for (left, right) in [
            ("Model.json", "model.JSON"),
            ("straße.json", "STRASSE.json"),
        ] {
            let configured = dir.path().join(left);
            let output = dir.path().join(right);
            let reserved = same_file_identity(&output, &configured).unwrap();
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
            fs::write(&configured, b"manifest").unwrap();
            assert_eq!(reserved, output.try_exists().unwrap());
            fs::remove_file(&configured).unwrap();
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn compare_maximum_length_leaves_without_extending_them() {
        let dir = tempfile::tempdir().unwrap();
        let left = dir.path().join("a".repeat(255));
        let right = dir.path().join("A".repeat(255));
        if let Err(error) = fs::write(&left, b"sentinel") {
            if error.raw_os_error() == Some(rustix::io::Errno::NAMETOOLONG.raw_os_error()) {
                return;
            }
            panic!("cannot create long-name fixture: {error}");
        }
        fs::remove_file(&left).unwrap();
        let reserved = same_file_identity(&left, &right).unwrap();
        fs::write(&left, b"sentinel").unwrap();
        assert_eq!(reserved, right.try_exists().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn last_link_target_normalizes_the_parent() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join("real")).unwrap();
        for i in 0..39 {
            std::os::unix::fs::symlink(format!("link{}", i + 1), root.join(format!("link{i}")))
                .unwrap();
        }
        std::os::unix::fs::symlink("real/../real/out.goz1", root.join("link39")).unwrap();
        assert!(same_file_identity(&root.join("link0"), &root.join("real/out.goz1")).unwrap());
    }

    #[test]
    fn path_key_matches_on_canonical_paths() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let a = dir.join("w.npy");
        fs::write(&a, b"x").unwrap();
        assert!(same_file_identity(&a, &a).unwrap());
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
        let other = dir.join("other.npy");
        fs::write(&other, b"payload").unwrap();
        assert!(!same_file_identity(&weight, &other).unwrap());
        assert!(same_file_identity(&weight, &alias).unwrap());
        let err = reject_input_weight_collisions(&[weight], &alias).unwrap_err();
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
        let collected = super::super::collect_weights(dir).unwrap();
        assert_eq!(collected, std::slice::from_ref(&weight));
        let alias = dir.join("out.goz1");
        if !create_test_link(&weight, &alias) {
            return;
        }
        let err = reject_input_weight_collisions(&collected, &alias).unwrap_err();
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
        let err = reject_manifest_collisions(&abs, Some(&abs)).unwrap_err();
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
