//! Per-engine cache. Metadata is a change detector for a previously verified
//! generation, never a substitute for verification on first load.
use super::{EvidenceLedger, ResearchIndex};
use crate::overlay::{OverlayEngine, StoreLockGuard};
use std::{fs, path::Path, sync::Arc};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Signature {
    pub len: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    identity: (u64, u64),
    #[cfg(unix)]
    changed: (i64, i64),
}
impl Signature {
    pub fn new(m: &fs::Metadata) -> Result<Self, String> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        if !m.is_file() {
            return Err("expected regular research file".into());
        }
        Ok(Self {
            len: m.len(),
            modified: m.modified().map_err(|e| e.to_string())?,
            #[cfg(unix)]
            identity: (m.dev(), m.ino()),
            #[cfg(unix)]
            changed: (m.ctime(), m.ctime_nsec()),
        })
    }
    #[cfg(unix)]
    pub fn same_file(&self, other: &Self) -> bool {
        self.identity == other.identity
    }
    #[cfg(not(unix))]
    pub fn same_file(&self, _: &Self) -> bool {
        false
    }
}
#[derive(Default)]
pub(crate) struct Resident {
    pack: Option<([Signature; 3], Arc<ResearchIndex>)>,
    base: std::sync::Weak<crate::bpack::Bpack>,
    tomb: Option<Signature>,
    pub ledger: EvidenceLedger,
}
impl Resident {
    pub fn index(
        &mut self,
        path: &Path,
        engine: &OverlayEngine,
    ) -> Result<Arc<ResearchIndex>, String> {
        let _lock = StoreLockGuard::acquire(Some(path)).map_err(|e| e.to_string())?;
        let sig = |ext| {
            Signature::new(
                &fs::symlink_metadata(path.with_extension(ext)).map_err(|e| e.to_string())?,
            )
        };
        let generation = [sig("bpack")?, sig("bsrc")?, sig("bres")?];
        let tomb = match fs::symlink_metadata(path.with_extension("btomb")) {
            Ok(m) => Some(Signature::new(&m)?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.to_string()),
        };
        if let Some((old, index)) = &mut self.pack {
            if old == &generation && self.base.ptr_eq(&Arc::downgrade(&engine.shards()[0].bpack)) {
                if tomb != self.tomb {
                    Arc::get_mut(index)
                        .ok_or("busy research generation")?
                        .load_tomb(path)?;
                    self.tomb = tomb;
                }
                return Ok(index.clone());
            }
        }
        let index = Arc::new(ResearchIndex::open_locked(path)?);
        if engine.base().num_facts() as usize != index.locations.len()
            || index.dense.iter().enumerate().any(|(i, &k)| {
                engine.base().fact_meta_v2(i as u32).map(|m| m.fact_id_hash) != Some(k)
            })
        {
            return Err("research generation differs from the loaded base pack".into());
        }
        self.tomb = tomb;
        self.base = Arc::downgrade(&engine.shards()[0].bpack);
        self.pack = Some((generation, index.clone()));
        Ok(index)
    }
}
