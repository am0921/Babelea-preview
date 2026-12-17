//! Shared store locks and atomic file publication.
#[cfg(any(unix, windows))]
use std::fs::File;
#[cfg(not(any(unix, windows)))]
use std::time::Instant;
use std::{
    fs::OpenOptions,
    io::{self, Write},
    path::{Path, PathBuf},
};

pub fn anchor_parent_dir(anchor_path: &Path) -> PathBuf {
    match anchor_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// Reject aliases (including hard links) before creating any of the store files.
pub fn require_distinct_paths(paths: &[&Path]) -> io::Result<()> {
    let mut names = Vec::new();
    for &path in paths {
        let resolved = normalized_output(path)?;
        if names
            .iter()
            .any(|p: &PathBuf| *p == resolved || same_file_identity(p, &resolved))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("colliding storage paths at {}", path.display()),
            ));
        }
        names.push(resolved);
    }
    Ok(())
}

// Canonical paths alone cannot distinguish a new output from another hard link.
#[cfg(unix)]
pub fn same_file_identity(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let key = |p: &Path| p.metadata().map(|m| (m.dev(), m.ino())).ok();
    key(b).is_some_and(|id| key(a) == Some(id))
}

#[cfg(windows)]
pub fn same_file_identity(a: &Path, b: &Path) -> bool {
    use std::os::windows::io::{AsRawHandle, RawHandle};

    #[repr(C)]
    #[derive(Default)]
    struct FileInfo {
        attributes: u32,
        times: [[u32; 2]; 3],
        volume_serial: u32,
        size: [u32; 2],
        links: u32,
        index_high: u32,
        index_low: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(handle: RawHandle, info: *mut FileInfo) -> i32;
    }
    let key = |p: &Path| {
        let file = std::fs::File::open(p).ok()?;
        let mut info = FileInfo::default();
        // SAFETY: file owns the handle throughout the call. FileInfo matches
        // BY_HANDLE_FILE_INFORMATION, including three pairs of FILETIME DWORDs.
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
        (ok != 0).then_some((info.volume_serial, info.index_high, info.index_low))
    };
    key(b).is_some_and(|id| key(a) == Some(id))
}

#[cfg(not(any(unix, windows)))]
pub fn same_file_identity(_: &Path, _: &Path) -> bool {
    false
}

// The writer creates missing directories. Resolve the existing prefix first
// so that ".." in the remaining path can lead back to an input or a hard link.
pub fn normalized_output(path: &Path) -> std::io::Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    let mut prefix = absolute.as_path();
    let mut resolved = loop {
        match prefix.canonicalize() {
            Ok(path) => break path,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                prefix = prefix.parent().ok_or(e)?;
            }
            Err(e) => return Err(e),
        }
    };
    for component in absolute.strip_prefix(prefix).unwrap().components() {
        if component == std::path::Component::ParentDir {
            resolved.pop();
        } else {
            resolved.push(component);
            // After backing out of a missing directory, an existing symlink
            // may change which directory a subsequent ".." reaches.
            if resolved.try_exists()? {
                resolved = resolved.canonicalize()?;
            }
        }
    }
    Ok(resolved)
}

pub struct StoreLockGuard {
    #[cfg(any(unix, windows))]
    _file: Option<File>,
    #[cfg(all(not(unix), not(windows)))]
    lock_path: Option<PathBuf>,
}

impl StoreLockGuard {
    fn lock_path(anchor: &Path) -> PathBuf {
        let mut name = anchor.as_os_str().to_owned();
        name.push(".lock");
        PathBuf::from(name)
    }

    #[cfg(any(unix, windows))]
    fn open_lock(anchor: &Path, create: bool) -> io::Result<File> {
        let path = Self::lock_path(anchor);
        match path.symlink_metadata() {
            Ok(meta) if !meta.is_file() => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid lock file",
                ));
            }
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        let file = OpenOptions::new()
            .create(create)
            .truncate(false)
            .read(true)
            .write(create)
            .open(&path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let meta = file.metadata()?;
            let entry = path.symlink_metadata()?;
            if !meta.is_file()
                || meta.nlink() != 1
                || (meta.dev(), meta.ino()) != (entry.dev(), entry.ino())
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ambiguous lock file",
                ));
            }
        }
        Ok(file)
    }

    pub fn acquire_pair(anchor: Option<PathBuf>, out: &Path) -> io::Result<Vec<Self>> {
        let mut paths = Vec::new();
        for path in anchor.as_deref().into_iter().chain([out]) {
            let dir = anchor_parent_dir(path);
            std::fs::create_dir_all(&dir)?;
            let name = path.file_name().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "invalid compaction target")
            })?;
            paths.push(dir.canonicalize()?.join(name));
        }
        paths.sort();
        paths.dedup();
        paths.iter().map(|p| Self::acquire(Some(p))).collect()
    }

    /// Coordinate with an existing writer without creating a lock on read-only media.
    pub fn acquire_existing(anchor: &Path) -> io::Result<Option<Self>> {
        match Self::lock_path(anchor).symlink_metadata() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
            #[cfg(any(unix, windows))]
            Ok(_) => Self::acquire_inner(Some(anchor), false).map(Some),
            #[cfg(not(any(unix, windows)))]
            Ok(_) => Err(io::Error::new(io::ErrorKind::WouldBlock, "store is locked")),
        }
    }

    pub fn acquire(anchor: Option<&Path>) -> io::Result<Self> {
        if let Some(p) = anchor {
            std::fs::create_dir_all(anchor_parent_dir(p))?;
        }
        Self::acquire_inner(anchor, true)
    }

    fn acquire_inner(anchor: Option<&Path>, create: bool) -> io::Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            const LOCK_EX: i32 = 2;
            extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            if let Some(p) = anchor {
                let f = Self::open_lock(p, create)?;
                loop {
                    let rc = unsafe { flock(f.as_raw_fd(), LOCK_EX) };
                    if rc == 0 {
                        break;
                    }
                    let err = io::Error::last_os_error();
                    if err.kind() != io::ErrorKind::Interrupted {
                        return Err(err);
                    }
                }
                return Ok(Self { _file: Some(f) });
            }
            Ok(Self { _file: None })
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
            #[repr(C)]
            struct Overlapped {
                internal: usize,
                internal_high: usize,
                offset: u32,
                offset_high: u32,
                h_event: *mut std::ffi::c_void,
            }
            extern "system" {
                fn LockFileEx(
                    h_file: *mut std::ffi::c_void,
                    dw_flags: u32,
                    dw_reserved: u32,
                    n_number_of_bytes_to_lock_low: u32,
                    n_number_of_bytes_to_lock_high: u32,
                    lp_overlapped: *mut Overlapped,
                ) -> i32;
            }
            if let Some(p) = anchor {
                let f = Self::open_lock(p, create)?;
                let mut ov = Overlapped {
                    internal: 0,
                    internal_high: 0,
                    offset: 0,
                    offset_high: 0,
                    h_event: std::ptr::null_mut(),
                };
                let ok = unsafe {
                    LockFileEx(
                        f.as_raw_handle(),
                        LOCKFILE_EXCLUSIVE_LOCK,
                        0,
                        u32::MAX,
                        u32::MAX,
                        &mut ov,
                    )
                };
                if ok == 0 {
                    return Err(io::Error::last_os_error());
                }
                return Ok(Self { _file: Some(f) });
            }
            Ok(Self { _file: None })
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            if let Some(p) = anchor {
                let lock_path = Self::lock_path(p);
                let deadline = Instant::now() + std::time::Duration::from_secs(30);
                loop {
                    match OpenOptions::new()
                        .create_new(true)
                        .write(true)
                        .open(&lock_path)
                    {
                        Ok(mut f) => {
                            let _ = writeln!(f, "{}", std::process::id());
                            return Ok(Self {
                                lock_path: Some(lock_path),
                            });
                        }
                        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                            // Age cannot prove ownership or distinguish a replacement.
                            if Instant::now() >= deadline {
                                return Err(io::Error::new(
                                    io::ErrorKind::TimedOut,
                                    format!("timed out waiting for lock {}", lock_path.display()),
                                ));
                            }
                            std::thread::sleep(std::time::Duration::from_millis(5));
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            Ok(Self { lock_path: None })
        }
    }
}

impl Drop for StoreLockGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            const LOCK_UN: i32 = 8;
            extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            if let Some(ref f) = self._file {
                unsafe {
                    let _ = flock(f.as_raw_fd(), LOCK_UN);
                }
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            #[repr(C)]
            struct Overlapped {
                internal: usize,
                internal_high: usize,
                offset: u32,
                offset_high: u32,
                h_event: *mut std::ffi::c_void,
            }
            extern "system" {
                fn UnlockFileEx(
                    h_file: *mut std::ffi::c_void,
                    dw_reserved: u32,
                    n_number_of_bytes_to_unlock_low: u32,
                    n_number_of_bytes_to_unlock_high: u32,
                    lp_overlapped: *mut Overlapped,
                ) -> i32;
            }
            if let Some(ref f) = self._file {
                let mut ov = Overlapped {
                    internal: 0,
                    internal_high: 0,
                    offset: 0,
                    offset_high: 0,
                    h_event: std::ptr::null_mut(),
                };
                unsafe {
                    let _ = UnlockFileEx(f.as_raw_handle(), 0, u32::MAX, u32::MAX, &mut ov);
                }
            }
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            if let Some(ref lp) = self.lock_path {
                let _ = std::fs::remove_file(lp);
            }
        }
    }
}

/// Atomically write `bytes` to `path` via a unique same-directory temp file,
/// `sync_all()`, and `rename`, preserving existing `mmap`ped inodes (avoiding
/// `SIGBUS` / torn reads in concurrent readers).
pub fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let (tmp_path, mut f) = loop {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".tmp.{}.{}", std::process::id(), seq));
        let tmp = std::path::PathBuf::from(name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(f) => break (tmp, f),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let write_res = (|| -> io::Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        // Move the handle into this closure so even an early error closes it
        // before cleanup or publication on filesystems with sharing locks.
        drop(f);
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    #[cfg(unix)]
    File::open(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?
    .sync_all()?;
    Ok(())
}

pub fn write_bytes_atomic(target: &Path, bytes: &[u8], _tag: &str) -> io::Result<()> {
    write_atomic_bytes(target, bytes)
}
