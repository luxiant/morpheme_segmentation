//! Immutable, thread-safe lexicon data structures and bounded external resource loaders.
//!
//! Exposes [`SafeDoubleArrayTrie`] for lock-free prefix matching, [`FstRuntime`] for
//! pure-Rust finite-state transduction (including `.hfstol` binary loading and Flag Diacritics),
//! and [`BoundedResourceLoader`] for size-bounded external dictionary ingestion without
//! memory-mapped `unsafe` I/O.

pub mod fst;
pub mod loader;
pub mod trie;

pub use fst::{
    DEFAULT_MAX_FST_VISITS, FST_EPSILON, FlagDiacriticOperation, FlagOperator, FstOutput,
    FstRuntime, FstState, FstTransition, HFSTOL_MAGIC, HFSTOL_NO_SYMBOL_NUMBER,
    HFSTOL_NO_TABLE_INDEX, HFSTOL_TRANSITION_TARGET_TABLE_START, HFSTOL_WEIGHT_SCALE,
};
pub use loader::{BoundedResourceLoader, MAX_BUNDLED_DICT_BYTES};
pub use trie::{PrefixMatchIter, SafeDoubleArrayTrie, TrieMatch};
