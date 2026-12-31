//! Reject bind-mounted outputs before removing a prior bundle.
use super::{Result, invalid};
use rustix::fs::{AtFlags, CWD, Mode, OFlags, StatxFlags, open, statx};
use std::os::fd::AsRawFd;
use std::path::Path;

pub(in crate::artifact) fn reject_file_mount(output: &Path) -> Result<()> {
    if mount_id(output)? != mount_id(output.parent().expect("output directory"))? {
        return Err(invalid(format!(
            "cannot replace mounted output: {}",
            output.display()
        )));
    }
    Ok(())
}

fn mount_id(path: &Path) -> Result<u64> {
    let info = statx(CWD, path, AtFlags::empty(), StatxFlags::MNT_ID);
    resolve_mount_id(path, info)
}

fn resolve_mount_id(path: &Path, info: rustix::io::Result<rustix::fs::Statx>) -> Result<u64> {
    if let Ok(info) = info
        && info.stx_mask & StatxFlags::MNT_ID.bits() != 0
    {
        return Ok(info.stx_mnt_id);
    }
    // Linux exposed mnt_id in fdinfo before statx supported STATX_MNT_ID.
    mount_id_from_fd(path).map_err(|error| {
        invalid(format!(
            "cannot determine mount ID for {}: {error}",
            path.display()
        ))
    })
}

fn mount_id_from_fd(path: &Path) -> std::io::Result<u64> {
    let fd = open(path, OFlags::PATH | OFlags::CLOEXEC, Mode::empty())?;
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", fd.as_raw_fd()))?;
    info.lines()
        .find_map(|line| line.strip_prefix("mnt_id:"))
        .and_then(|id| id.trim().parse().ok())
        .ok_or_else(|| std::io::Error::other("missing or invalid mnt_id in fdinfo"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdinfo_agrees_with_mount_lookup() {
        if !Path::new("/proc/self/fdinfo").exists() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.json");
        std::fs::write(&file, b"{}").unwrap();
        let expected = mount_id(dir.path()).unwrap();
        assert_eq!(mount_id_from_fd(&file).unwrap(), expected);
        assert_eq!(mount_id_from_fd(dir.path()).unwrap(), expected);
        let unsupported = Err(rustix::io::Errno::NOSYS);
        assert_eq!(resolve_mount_id(&file, unsupported).unwrap(), expected);
        if let Ok(mut info) = statx(CWD, &file, AtFlags::empty(), StatxFlags::MNT_ID) {
            info.stx_mask &= !StatxFlags::MNT_ID.bits();
            info.stx_mnt_id = expected.wrapping_add(1);
            assert_eq!(resolve_mount_id(&file, Ok(info)).unwrap(), expected);
        }
    }
}
