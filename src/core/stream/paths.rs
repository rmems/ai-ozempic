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

/// Check the actual directory entry before writing. A new file can acquire
/// aliases (including an NTFS short name) that do not exist at preflight.
pub(super) fn open_output(
    output: &Path,
    manifest: Option<&Path>,
    weights: &[PathBuf],
    extension: &str,
) -> Result<std::fs::File> {
    if output.is_symlink() && !output.try_exists()? {
        #[cfg(unix)]
        let target = dangling_output_target(output)?;
        #[cfg(not(unix))]
        let target = path_key(output);
        return open_target(&target, manifest, weights, extension);
    }
    open_target(output, manifest, weights, extension)
}

/// Keep the caller's spelling for I/O. A relative path can be usable even
/// when its absolute spelling exceeds the kernel's path-length limit.
#[cfg(unix)]
fn dangling_output_target(output: &Path) -> std::io::Result<PathBuf> {
    use std::io::ErrorKind;
    let mut path = output.to_owned();
    for _ in 0..=40 {
        match path.read_link() {
            Ok(target) => path = path.with_file_name(target),
            Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::InvalidInput) => {
                return Ok(path);
            }
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::from_raw_os_error(
        rustix::io::Errno::LOOP.raw_os_error(),
    ))
}

fn open_target(
    output: &Path,
    manifest: Option<&Path>,
    weights: &[PathBuf],
    extension: &str,
) -> Result<std::fs::File> {
    let (file, created) = open_without_truncation(output)?;
    let check = reject_manifest_collisions(output, manifest)
        .and_then(|_| check_open_file(&file, manifest, weights, extension));
    if let Err(error) = check {
        if created {
            rollback_empty_output(&file, output, &error)?;
        }
        return Err(error);
    }
    if !created {
        truncate_regular(&file)?;
    }
    Ok(file)
}

fn truncate_regular(file: &std::fs::File) -> std::io::Result<()> {
    if file.metadata()?.is_file() {
        file.set_len(0)?;
    }
    Ok(())
}

fn open_without_truncation(output: &Path) -> std::io::Result<(std::fs::File, bool)> {
    use std::fs::OpenOptions;
    match OpenOptions::new().write(true).create_new(true).open(output) {
        Ok(file) => Ok((file, true)),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            Ok((OpenOptions::new().write(true).open(output)?, false))
        }
        Err(e) => Err(e),
    }
}

fn rollback_empty_output(
    file: &std::fs::File,
    path: &Path,
    collision: &AiOzempicError,
) -> Result<()> {
    let remove = || -> std::io::Result<()> {
        if file.metadata()?.len() != 0 || !matches_handle(file, path)? {
            return Err(std::io::Error::other("destination changed"));
        }
        std::fs::remove_file(path)
    };
    remove().map_err(|e| {
        AiOzempicError::InvalidConfig(format!(
            "{collision}; could not remove empty output {}: {e}",
            path.display()
        ))
    })
}

fn check_open_file(
    file: &std::fs::File,
    manifest: Option<&Path>,
    weights: &[PathBuf],
    extension: &str,
) -> Result<()> {
    let mut manifests = manifest
        .into_iter()
        .map(Path::to_owned)
        .chain(manifest_env_paths());
    if let Some(selected) = manifests.next() {
        reject_open_alias(file, &selected, "classification manifest", false)?;
    }
    for path in manifests {
        reject_open_alias(file, &path, "classification manifest", true)?;
    }
    for path in weights {
        let unselected = path.extension().is_none_or(|ext| ext != extension);
        reject_open_alias(file, path, "input weight file", unselected)?;
    }
    Ok(())
}

fn reject_open_alias(file: &std::fs::File, path: &Path, kind: &str, inactive: bool) -> Result<()> {
    #[cfg(not(unix))]
    let _ = inactive;
    match matches_handle(file, path) {
        Ok(true) => Err(AiOzempicError::InvalidConfig(format!(
            "--output collides with {kind} ({})",
            path.display()
        ))),
        Ok(false) => Ok(()),
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(())
        }
        #[cfg(unix)]
        Err(e) if inactive && cannot_resolve_alias(&e) => Ok(()),
        Err(e) => Err(e.into()),
    }
}

#[cfg(unix)]
fn cannot_resolve_alias(error: &std::io::Error) -> bool {
    use rustix::io::Errno;
    let code = error.raw_os_error();
    // A loop or a path that exceeds filesystem limits cannot resolve just
    // because the output was created. Dangling links can, so keep checking them.
    code == Some(Errno::LOOP.raw_os_error()) || code == Some(Errno::NAMETOOLONG.raw_os_error())
}

#[cfg(unix)]
fn matches_handle(file: &std::fs::File, path: &Path) -> std::io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let output = file.metadata()?;
    let input = std::fs::metadata(path)?;
    Ok((output.dev(), output.ino()) == (input.dev(), input.ino()))
}

#[cfg(windows)]
fn matches_handle(file: &std::fs::File, path: &Path) -> std::io::Result<bool> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_BACKUP_SEMANTICS;
    let input = std::fs::OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)?;
    let info = winapi_util::file::information(file)?;
    let other = winapi_util::file::information(&input)?;
    Ok(info.volume_serial_number() == other.volume_serial_number()
        && info.file_index() == other.file_index())
}

#[cfg(not(any(unix, windows)))]
fn matches_handle(_file: &std::fs::File, _path: &Path) -> std::io::Result<bool> {
    Ok(false)
}

/// True when `a` and `b` name the same file identity (hard links included).
///
/// Pathname equality alone misses hard-linked aliases on Unix: two distinct
/// paths can share an inode, and `File::create` would truncate the shared data.
fn same_file_identity(a: &Path, b: &Path) -> bool {
    path_key(a).as_os_str() == path_key(b).as_os_str() || same_inode_if_both_exist(a, b)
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
    if same_file_identity(manifest, output) {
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
        if path_key(path).as_os_str() == key.as_os_str()
            || (exists && same_inode_if_both_exist(path, output))
        {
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
        if same_file_identity(&backup, output) {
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

    #[cfg(unix)]
    #[test]
    fn dangling_output_and_device_preserve_stream_semantics() {
        let dir = tempfile::tempdir().unwrap();
        let link = dir.path().join("latest.goz1");
        std::os::unix::fs::symlink("run.goz1", &link).unwrap();
        drop(open_output(&link, None, &[], "npy").unwrap());
        assert!(link.is_symlink());
        assert!(dir.path().join("run.goz1").is_file());
        drop(open_output(Path::new("/dev/null"), None, &[], "npy").unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn held_output_is_checked_even_if_its_name_changes() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out");
        let manifest = dir.path().join("manifest");
        fs::write(&output, b"policy").unwrap();
        let file = fs::OpenOptions::new().write(true).open(&output).unwrap();
        fs::rename(&output, &manifest).unwrap();
        fs::write(&output, b"new").unwrap();
        assert!(check_open_file(&file, Some(&manifest), &[], "npy").is_err());
        assert_eq!(fs::read(manifest).unwrap(), b"policy");
    }

    #[cfg(unix)]
    #[test]
    fn output_creation_rechecks_dangling_weight_links() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out");
        let weight = dir.path().join("backup.NPY");
        std::os::unix::fs::symlink("out", &weight).unwrap();
        let err = open_output(&output, None, &[weight], "npy").unwrap_err();
        assert!(err.to_string().contains("input weight file"));
        assert!(!output.exists());
    }

    fn check_new_name(configured: &Path, output: &Path) {
        fs::write(output, b"sentinel").unwrap();
        let aliases = configured.try_exists().unwrap();
        fs::remove_file(output).unwrap();
        for _ in 0..2 {
            let result = open_output(output, Some(configured), &[], "npy");
            if aliases {
                assert!(result.unwrap_err().to_string().contains("collides"));
                assert!(!output.exists());
            } else {
                drop(result.unwrap());
                fs::remove_file(output).unwrap();
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn short_name_assignment_is_checked_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        check_new_name(
            &dir.path().join("ARCHIV~1.GOZ"),
            &dir.path().join("archivedmodel.goz"),
        );
    }

    #[cfg(windows)]
    #[test]
    fn win32_dot_alias_follows_actual_file_creation() {
        let dir = tempfile::tempdir().unwrap();
        check_new_name(
            &dir.path().join("backup.json"),
            &dir.path().join("backup.json."),
        );
    }

    #[test]
    fn missing_manifest_names_follow_the_destination_filesystem() {
        let dir = tempfile::tempdir().unwrap();
        for (left, right) in [
            ("Model.json", "model.JSON"),
            ("straße.json", "STRASSE.json"),
        ] {
            let configured = dir.path().join(left);
            let output = dir.path().join(right);
            check_new_name(&configured, &output);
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
        check_new_name(&left, &right);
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
        assert!(same_file_identity(
            &root.join("link0"),
            &root.join("real/out.goz1")
        ));
    }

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
        let other = dir.join("other.npy");
        fs::write(&other, b"payload").unwrap();
        assert!(!same_file_identity(&weight, &other));
        assert!(same_file_identity(&weight, &alias));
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
