//! Immutable, thread-safe lexicon data structures and bounded external resource loaders.
//!
//! Exposes [`SafeDoubleArrayTrie`] for lock-free prefix matching, [`FstRuntime`] for
//! pure-Rust finite-state transduction, and [`BoundedResourceLoader`] for size-bounded
//! external dictionary ingestion without memory-mapped `unsafe` I/O.

pub mod fst;
pub mod loader;
pub mod trie;

pub use fst::{FstOutput, FstRuntime, FstState, FstTransition};
pub use loader::{BoundedResourceLoader, MAX_BUNDLED_DICT_BYTES};
pub use trie::{PrefixMatchIter, SafeDoubleArrayTrie, TrieMatch};
