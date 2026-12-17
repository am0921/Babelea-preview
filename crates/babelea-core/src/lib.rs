//! Token-space data structures, ingestion primitives, retrieval and packing.

pub mod atomize;
pub mod bpack;
pub mod crypto;
pub mod derive;
pub mod entities;
pub mod fact;
pub mod fs_lock;
pub mod identity;
pub mod index;
pub mod ingest;
pub mod json;
pub mod normalize;
pub mod pack;
pub mod pbt;
pub mod reader;
pub mod reasoning;
pub mod repack;
pub mod resolve;
pub mod retrieve;
pub mod serialize;
pub mod store;
pub mod swarm;
pub mod text_norm;
pub mod tokenizer;

/// Filter one child name while walking a repository, never the requested root.
pub fn skip_repository_entry(name: &std::ffi::OsStr, is_dir: bool) -> bool {
    name.as_encoded_bytes().starts_with(b".")
        || is_dir
            && matches!(
                name.to_str(),
                Some(
                    "target"
                        | "node_modules"
                        | "__pycache__"
                        | "venv"
                        | "build"
                        | "dist"
                        | "vendor"
                )
            )
}
