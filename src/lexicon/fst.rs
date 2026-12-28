//! Pure-Rust finite-state transducer runtime (`FstRuntime`) over immutable `Arc` tables,
//! including clean-room HFST Optimized-Lookup (`.hfstol`) binary loading and Flag Diacritics.
//!
//! Executes bounded, deterministic weighted two-level transductions using fixed-point `i64`
//! weights and call-local Flag Diacritic registers so agglutinative languages can load
//! clean-room or external `.hfstol` transducers at runtime without C/C++ bindings or copyleft code.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

use crate::lexicon::loader::BoundedResourceLoader;
use crate::lexicon::trie::SafeDoubleArrayTrie;
use crate::limits::SegmenterLimits;

// DD:F-1 — Isolate copyleft transducers behind clean-room runtime .hfstol loading.
// DD:F-2 — Quantize f32 .hfstol weights at load time into deterministic fixed-point i64 integers.
// DD:F-4 — Hold FST tables in immutable Arc slices with call-local Flag Diacritic registers and visit limits.
// DD:DQ-4 — Provide clean-room pure-Rust FST execution isolated from copyleft upstream libraries.
// DD:DQ-11 — Enforce SegmenterLimits byte, symbol, state, and visit caps during .hfstol streaming loads.
// DD:DQ-62 — Implement pure-Rust HFST Optimized-Lookup (.hfstol) binary loader and 6-operator Flag Diacritics.

/// Epsilon symbol ID (`0`) representing a non-consuming or non-emitting FST arc.
pub const FST_EPSILON: u32 = 0;

/// Default upper bound on state-queue expansions per transduction query (`16,384`).
pub const DEFAULT_MAX_FST_VISITS: usize = 16_384;

/// Magic 5-byte preamble at the start of an HFST v3 container header (`b"HFST\0"`).
pub const HFSTOL_MAGIC: &[u8; 5] = b"HFST\0";

/// Bit threshold (`2^31`) separating `IndexTable` state addresses from direct `TransitionTable`
/// addresses in the HFST Optimized-Lookup binary format.
pub const HFSTOL_TRANSITION_TARGET_TABLE_START: u32 = 0x8000_0000;

/// Sentinel `u16` symbol value (`0xFFFF`) marking finality headers and end-of-block padding in `.hfstol`.
pub const HFSTOL_NO_SYMBOL_NUMBER: u16 = u16::MAX;

/// Sentinel `u32` table index (`0xFFFF_FFFF`) marking absent transitions or non-final headers in `.hfstol`.
pub const HFSTOL_NO_TABLE_INDEX: u32 = u32::MAX;

/// Fixed-point integer quantization factor (`1,000,000`) applied once at `.hfstol` load time when
/// converting IEEE-754 `f32` weights into deterministic `i64` costs.
pub const HFSTOL_WEIGHT_SCALE: i64 = 1_000_000;

const HFSTOL_TRANSDUCER_HEADER_BYTES: usize = 56;
const HFSTOL_INDEX_ENTRY_BYTES: usize = 6;
const HFSTOL_UNWEIGHTED_TRANS_BYTES: usize = 8;
const HFSTOL_WEIGHTED_TRANS_BYTES: usize = 12;

const HFST_EPSILON_META: &str = "@_EPSILON_SYMBOL_@";
const HFST_UNKNOWN_META: &str = "@_UNKNOWN_SYMBOL_@";
const HFST_IDENTITY_META: &str = "@_IDENTITY_SYMBOL_@";

/// Operator kind for a Xerox / HFST Flag Diacritic control symbol (`@OP.FEAT.VAL@` or `@OP.FEAT@`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FlagOperator {
    /// `@P.FEAT.VAL@` — unconditionally sets `FEAT` positively to `VAL`.
    PositiveSet,
    /// `@N.FEAT.VAL@` — unconditionally sets `FEAT` negatively to `¬VAL`.
    NegativeSet,
    /// `@R.FEAT.VAL@` or `@R.FEAT@` — requires `FEAT` to match `VAL` (or be non-neutral).
    Require,
    /// `@D.FEAT.VAL@` or `@D.FEAT@` — disallows `FEAT` matching `VAL` (or being set).
    Disallow,
    /// `@C.FEAT@` — resets `FEAT` back to neutral (`0`).
    Clear,
    /// `@U.FEAT.VAL@` — unifies `FEAT` with `VAL` (setting if neutral or negatively compatible).
    Unify,
}

/// Compiled Flag Diacritic register instruction evaluated silently during FST traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlagDiacriticOperation {
    /// Flag Diacritic operator (`P`, `N`, `R`, `D`, `C`, `U`).
    pub operator: FlagOperator,
    /// Dense feature register slot index (`0..flag_feature_count`).
    pub feature_id: u16,
    /// Dense positive value identifier (`>= 1`), or `0` for unvalued `@C.FEAT@`, `@R.FEAT@`, `@D.FEAT@`.
    pub value_id: i16,
}

impl FlagDiacriticOperation {
    /// Evaluates this Flag Diacritic against a call-local `registers` slice, mutating the slot
    /// in place when permitted and returning `true` if the transition is licensed.
    #[must_use]
    pub fn apply(&self, registers: &mut [i16]) -> bool {
        let Some(slot) = registers.get_mut(self.feature_id as usize) else {
            return false;
        };
        let cur = *slot;
        let val = self.value_id;

        match self.operator {
            FlagOperator::PositiveSet => {
                *slot = val;
                true
            }
            FlagOperator::NegativeSet => {
                *slot = -val;
                true
            }
            FlagOperator::Clear => {
                *slot = 0;
                true
            }
            FlagOperator::Require => {
                if val == 0 {
                    cur != 0
                } else {
                    cur == val
                }
            }
            FlagOperator::Disallow => {
                if val == 0 {
                    cur == 0
                } else if cur == 0 {
                    true
                } else if cur > 0 {
                    cur != val
                } else {
                    cur == -val
                }
            }
            FlagOperator::Unify => {
                if cur == 0 || (cur < 0 && cur != -val) {
                    *slot = val;
                    true
                } else {
                    cur == val
                }
            }
        }
    }
}

/// Single directed transition inside an [`FstRuntime`] state table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FstTransition {
    /// Input symbol consumed by this arc ([`FST_EPSILON`] for epsilon transitions).
    pub input_sym: u32,
    /// Output symbol emitted by this arc ([`FST_EPSILON`] for silent transitions).
    pub output_sym: u32,
    /// Target state index in the [`FstRuntime`] state slice.
    pub target_state: u32,
    /// Fixed-point integer transition cost (lower values indicate preferred paths).
    pub weight: i64,
}

/// Metadata for a single state inside an [`FstRuntime`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FstState {
    /// Start index into the flat [`FstTransition`] array.
    pub trans_start: u32,
    /// Number of outgoing transitions starting at [`Self::trans_start`].
    pub trans_len: u32,
    /// Whether this state is an accepting final state.
    pub is_final: bool,
    /// Fixed-point integer final-state cost added upon acceptance.
    pub final_weight: i64,
}

/// Accepted transduction output sequence paired with its cumulative `i64` weight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FstOutput {
    /// Non-epsilon output symbols emitted along the accepting path.
    pub output_symbols: Vec<u32>,
    /// Cumulative fixed-point `i64` cost along the path (sorted ascending by [`FstRuntime::transduce`]).
    pub total_weight: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HfstOlHeader {
    number_of_input_symbols: u16,
    number_of_symbols: u16,
    size_of_transition_index_table: u32,
    size_of_transition_target_table: u32,
    number_of_states: u32,
    number_of_transitions: u32,
    weighted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HfstOlIndexEntry {
    input_symbol: u16,
    target: u32,
    quantized_final_weight: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HfstOlTransitionEntry {
    input_symbol: u16,
    output_symbol: u16,
    target: u32,
    weight: i64,
}

#[derive(Debug, Clone)]
enum FstBackend {
    Flat {
        states: Arc<[FstState]>,
        transitions: Arc<[FstTransition]>,
    },
    HfstOl {
        header: HfstOlHeader,
        index_table: Arc<[HfstOlIndexEntry]>,
        transition_table: Arc<[HfstOlTransitionEntry]>,
    },
}

/// Thread-safe, pure-Rust weighted finite-state transducer runtime supporting both flat state
/// tables and compacted HFST Optimized-Lookup (`.hfstol`) binaries.
#[derive(Debug, Clone)]
pub struct FstRuntime {
    backend: FstBackend,
    symbol_to_id: Arc<BTreeMap<String, u32>>,
    id_to_symbol: Arc<[String]>,
    input_trie: SafeDoubleArrayTrie,
    input_symbol_count: usize,
    flag_ops: Arc<[Option<FlagDiacriticOperation>]>,
    num_flag_features: usize,
    unknown_sym_id: Option<u32>,
    identity_sym_id: Option<u32>,
    weighted: bool,
    max_visits: usize,
}

impl Default for FstRuntime {
    fn default() -> Self {
        Self::empty()
    }
}

impl FstRuntime {
    /// Constructs an empty [`FstRuntime`] with a single non-final start state.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            backend: FstBackend::Flat {
                states: Arc::from([FstState {
                    trans_start: 0,
                    trans_len: 0,
                    is_final: false,
                    final_weight: 0,
                }]),
                transitions: Arc::from([]),
            },
            symbol_to_id: Arc::new(BTreeMap::new()),
            id_to_symbol: Arc::from([String::new()]),
            input_trie: SafeDoubleArrayTrie::empty(),
            input_symbol_count: 1,
            flag_ops: Arc::from([None]),
            num_flag_features: 0,
            unknown_sym_id: None,
            identity_sym_id: None,
            weighted: false,
            max_visits: DEFAULT_MAX_FST_VISITS,
        }
    }

    /// Constructs and validates an [`FstRuntime`] from immutable state, transition, and symbol tables.
    ///
    /// Index `0` in `symbols` is reserved for [`FST_EPSILON`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `states` is empty, if any state's transition slice
    /// exceeds `transitions.len()`, if any `target_state` is out of bounds, or if duplicate non-empty
    /// symbols appear in `symbols`.
    pub fn new(
        states: Vec<FstState>,
        transitions: Vec<FstTransition>,
        symbols: Vec<String>,
        max_visits: usize,
    ) -> Result<Self> {
        if states.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "FstRuntime requires at least one start state (state 0)",
            )));
        }
        if max_visits == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "FstRuntime max_visits must be greater than zero",
            )));
        }

        let num_states = states.len();
        let num_trans = transitions.len();
        let mut has_nonzero_weight = false;

        for (idx, st) in states.iter().enumerate() {
            let start = st.trans_start as usize;
            let end = start.saturating_add(st.trans_len as usize);
            if end > num_trans {
                return Err(SpacyError::InvalidInput(format!(
                    "FST state[{idx}] transition slice ({start}..{end}) exceeds transition count {num_trans}"
                )));
            }
            if st.final_weight != 0 {
                has_nonzero_weight = true;
            }
        }
        for (idx, tr) in transitions.iter().enumerate() {
            if (tr.target_state as usize) >= num_states {
                return Err(SpacyError::InvalidInput(format!(
                    "FST transition[{idx}] target_state {} exceeds state count {num_states}",
                    tr.target_state
                )));
            }
            if tr.weight != 0 {
                has_nonzero_weight = true;
            }
        }

        let id_vec = if symbols.is_empty() {
            vec![String::new()]
        } else {
            symbols
        };
        let sym_len = id_vec.len();
        for (idx, tr) in transitions.iter().enumerate() {
            if (tr.input_sym as usize) >= sym_len || (tr.output_sym as usize) >= sym_len {
                return Err(SpacyError::InvalidInput(format!(
                    "FST transition[{idx}] symbol ID ({}, {}) exceeds symbol count {sym_len}",
                    tr.input_sym, tr.output_sym
                )));
            }
        }

        let compiled = compile_alphabet(&id_vec, sym_len, true)?;

        Ok(Self {
            backend: FstBackend::Flat {
                states: Arc::from(states),
                transitions: Arc::from(transitions),
            },
            symbol_to_id: Arc::new(compiled.sym_map),
            id_to_symbol: Arc::from(id_vec),
            input_trie: compiled.input_trie,
            input_symbol_count: sym_len,
            flag_ops: Arc::from(compiled.flag_ops),
            num_flag_features: compiled.num_flag_features,
            unknown_sym_id: compiled.unknown_sym_id,
            identity_sym_id: compiled.identity_sym_id,
            weighted: has_nonzero_weight,
            max_visits,
        })
    }

    /// Overrides the maximum state-expansion visit cap per query.
    #[must_use]
    pub const fn with_max_visits(mut self, max_visits: usize) -> Self {
        self.max_visits = if max_visits == 0 { 1 } else { max_visits };
        self
    }

    /// Parses a binary HFST Optimized-Lookup (`.hfstol`) transducer from an in-memory byte slice
    /// while enforcing [`SegmenterLimits`] resource, symbol, state, and visit bounds.
    ///
    /// Supports both unweighted (`HFST_OL`) and weighted (`HFST_OLW`, quantized at load time by
    /// [`HFSTOL_WEIGHT_SCALE`]) transducers as well as all six Flag Diacritic operators
    /// (`@P@`, `@N@`, `@R@`, `@D@`, `@C@`, `@U@`).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if resource or entry caps in `limits` are exceeded, or
    /// [`SpacyError::Serialization`] if the `.hfstol` header, alphabet, or compacted tables are
    /// malformed, truncated, out of bounds, or contain non-finite weights.
    pub fn from_hfstol_bytes(bytes: &[u8], limits: &SegmenterLimits) -> Result<Self> {
        limits.validate_resource_len(bytes.len())?;

        let (cursor_after_container, declared_weighted) = parse_hfst3_container_header(bytes)?;
        let (ol_header, cursor_after_ol_header) =
            parse_hfstol_transducer_header(bytes, cursor_after_container, declared_weighted)?;

        limits.validate_entry_count(ol_header.number_of_symbols as usize)?;
        limits.validate_entry_count(ol_header.number_of_states as usize)?;

        let (symbols, cursor_after_alphabet) = parse_hfstol_alphabet(
            bytes,
            cursor_after_ol_header,
            ol_header.number_of_symbols as usize,
        )?;

        let index_count = ol_header.size_of_transition_index_table as usize;
        let trans_count = ol_header.size_of_transition_target_table as usize;
        if index_count == 0 {
            return Err(hfstol_err(
                "HFST-OL size_of_transition_index_table must be at least 1",
            ));
        }

        let trans_stride = if ol_header.weighted {
            HFSTOL_WEIGHTED_TRANS_BYTES
        } else {
            HFSTOL_UNWEIGHTED_TRANS_BYTES
        };

        let index_bytes = index_count
            .checked_mul(HFSTOL_INDEX_ENTRY_BYTES)
            .ok_or_else(|| hfstol_err("HFST-OL index table byte size overflow"))?;
        let trans_bytes = trans_count
            .checked_mul(trans_stride)
            .ok_or_else(|| hfstol_err("HFST-OL transition table byte size overflow"))?;
        let tables_end = cursor_after_alphabet
            .checked_add(index_bytes)
            .and_then(|v| v.checked_add(trans_bytes))
            .ok_or_else(|| hfstol_err("HFST-OL table end offset overflow"))?;

        if tables_end > bytes.len() {
            return Err(hfstol_err(format!(
                "truncated HFST-OL tables: required {tables_end} bytes, found {} bytes",
                bytes.len()
            )));
        }

        let compiled =
            compile_alphabet(&symbols, ol_header.number_of_input_symbols as usize, false)?;

        let mut index_table = Vec::with_capacity(index_count);
        let mut pos = cursor_after_alphabet;
        for idx in 0..index_count {
            let input_symbol = read_u16_le(bytes, pos)?;
            let target = read_u32_le(bytes, pos + 2)?;
            pos += HFSTOL_INDEX_ENTRY_BYTES;

            let mut quantized_final_weight = 0_i64;
            if input_symbol == HFSTOL_NO_SYMBOL_NUMBER {
                if target != HFSTOL_NO_TABLE_INDEX && ol_header.weighted {
                    quantized_final_weight = quantize_f32_weight(f32::from_bits(target), "final")?;
                }
            } else {
                if (input_symbol as u16) >= ol_header.number_of_input_symbols {
                    return Err(hfstol_err(format!(
                        "HFST-OL index_table[{idx}] input_symbol {input_symbol} exceeds number_of_input_symbols {}",
                        ol_header.number_of_input_symbols
                    )));
                }
                if target != HFSTOL_NO_TABLE_INDEX {
                    if target < HFSTOL_TRANSITION_TARGET_TABLE_START {
                        return Err(hfstol_err(format!(
                            "HFST-OL index_table[{idx}] transition pointer {target:#x} must address TransitionTable"
                        )));
                    }
                    let rel = (target - HFSTOL_TRANSITION_TARGET_TABLE_START) as usize;
                    if rel >= trans_count {
                        return Err(hfstol_err(format!(
                            "HFST-OL index_table[{idx}] transition offset {rel} exceeds TransitionTable size {trans_count}"
                        )));
                    }
                }
            }

            index_table.push(HfstOlIndexEntry {
                input_symbol,
                target,
                quantized_final_weight,
            });
        }

        let mut transition_table = Vec::with_capacity(trans_count);
        for idx in 0..trans_count {
            let input_symbol = read_u16_le(bytes, pos)?;
            let output_symbol = read_u16_le(bytes, pos + 2)?;
            let target = read_u32_le(bytes, pos + 4)?;
            let raw_weight_bits = if ol_header.weighted {
                read_u32_le(bytes, pos + 8)?
            } else {
                0
            };
            pos += trans_stride;

            let is_padding_or_final = input_symbol == HFSTOL_NO_SYMBOL_NUMBER;
            if is_padding_or_final {
                if output_symbol != HFSTOL_NO_SYMBOL_NUMBER {
                    return Err(hfstol_err(format!(
                        "HFST-OL transition_table[{idx}] sentinel input 0xFFFF paired with non-sentinel output {output_symbol}"
                    )));
                }
                let weight = if target == 1 && ol_header.weighted {
                    quantize_f32_weight(f32::from_bits(raw_weight_bits), "direct final")?
                } else {
                    0
                };
                transition_table.push(HfstOlTransitionEntry {
                    input_symbol,
                    output_symbol,
                    target,
                    weight,
                });
                continue;
            }

            if input_symbol >= ol_header.number_of_input_symbols {
                return Err(hfstol_err(format!(
                    "HFST-OL transition_table[{idx}] input_symbol {input_symbol} exceeds number_of_input_symbols {}",
                    ol_header.number_of_input_symbols
                )));
            }
            if output_symbol >= ol_header.number_of_symbols {
                return Err(hfstol_err(format!(
                    "HFST-OL transition_table[{idx}] output_symbol {output_symbol} exceeds number_of_symbols {}",
                    ol_header.number_of_symbols
                )));
            }
            validate_hfstol_state_target(target, index_count, trans_count, idx)?;

            let weight = if ol_header.weighted {
                quantize_f32_weight(f32::from_bits(raw_weight_bits), "transition")?
            } else {
                0
            };

            transition_table.push(HfstOlTransitionEntry {
                input_symbol,
                output_symbol,
                target,
                weight,
            });
        }

        let max_visits = limits.max_lattice_edges_per_chunk.max(1);

        Ok(Self {
            backend: FstBackend::HfstOl {
                header: ol_header,
                index_table: Arc::from(index_table),
                transition_table: Arc::from(transition_table),
            },
            symbol_to_id: Arc::new(compiled.sym_map),
            id_to_symbol: Arc::from(symbols),
            input_trie: compiled.input_trie,
            input_symbol_count: ol_header.number_of_input_symbols as usize,
            flag_ops: Arc::from(compiled.flag_ops),
            num_flag_features: compiled.num_flag_features,
            unknown_sym_id: compiled.unknown_sym_id,
            identity_sym_id: compiled.identity_sym_id,
            weighted: ol_header.weighted,
            max_visits,
        })
    }

    /// Streams and parses a binary `.hfstol` transducer from `reader` under [`BoundedResourceLoader`]
    /// byte, symbol, state, and visit limits.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] on stream read errors, [`SpacyError::InvalidInput`] if `limits`
    /// caps are exceeded, or [`SpacyError::Serialization`] if the `.hfstol` payload is malformed.
    pub fn from_hfstol_reader<R: Read>(reader: R, limits: &SegmenterLimits) -> Result<Self> {
        let loader = BoundedResourceLoader::new(*limits);
        let bytes = loader.read_bytes_from_reader(reader)?;
        Self::from_hfstol_bytes(&bytes, limits)
    }

    /// Loads and parses a binary `.hfstol` transducer from `path` under [`BoundedResourceLoader`]
    /// byte, symbol, state, and visit limits.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] if `path` cannot be opened or read, [`SpacyError::InvalidInput`]
    /// if `limits` caps are exceeded, or [`SpacyError::Serialization`] if the `.hfstol` binary is
    /// malformed.
    pub fn from_hfstol_file(path: impl AsRef<Path>, limits: &SegmenterLimits) -> Result<Self> {
        let loader = BoundedResourceLoader::new(*limits);
        let bytes = loader.read_file_bytes(path)?;
        Self::from_hfstol_bytes(&bytes, limits)
    }

    /// Returns the total number of states in this FST.
    #[must_use]
    pub fn state_count(&self) -> usize {
        match &self.backend {
            FstBackend::Flat { states, .. } => states.len(),
            FstBackend::HfstOl { header, .. } => header.number_of_states as usize,
        }
    }

    /// Returns the total number of alphabet symbols (including epsilon at index `0`).
    #[must_use]
    pub fn symbol_count(&self) -> usize {
        self.id_to_symbol.len()
    }

    /// Returns the number of input-side symbols in the alphabet.
    #[must_use]
    pub const fn input_symbol_count(&self) -> usize {
        self.input_symbol_count
    }

    /// Returns the number of distinct Flag Diacritic feature registers compiled for this FST.
    #[must_use]
    pub const fn flag_feature_count(&self) -> usize {
        self.num_flag_features
    }

    /// Returns `true` if this transducer carries transition or final weights (`HFST_OLW`).
    #[must_use]
    pub const fn is_weighted(&self) -> bool {
        self.weighted
    }

    /// Returns the maximum number of state expansions permitted per query.
    #[must_use]
    pub const fn max_visits(&self) -> usize {
        self.max_visits
    }

    /// Encodes a sequence of symbol names into symbol IDs, returning `None` if any token is unknown.
    #[must_use]
    pub fn encode_tokens(&self, tokens: &[&str]) -> Option<Vec<u32>> {
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            out.push(*self.symbol_to_id.get(tok)?);
        }
        Some(out)
    }

    /// Decodes a sequence of non-epsilon symbol IDs back into concatenated symbol strings,
    /// omitting silent epsilon and Flag Diacritic control symbols.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::UnknownVocabulary`] if any ID falls outside the symbol table.
    pub fn decode_symbols(&self, ids: &[u32]) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            if id == FST_EPSILON {
                continue;
            }
            let idx = id as usize;
            let piece =
                self.id_to_symbol
                    .get(idx)
                    .ok_or_else(|| SpacyError::UnknownVocabulary {
                        vocabulary: "fst_symbol",
                        value: id.to_string(),
                    })?;
            if piece == HFST_EPSILON_META || self.flag_op(id).is_some() {
                continue;
            }
            out.push_str(piece);
        }
        Ok(out)
    }

    /// Tokenizes `surface` by greedy longest-match over multi-character and single-character input
    /// symbols and runs bounded, lock-free transduction with call-local Flag Diacritic registers.
    ///
    /// Returns deduplicated `(analysis_output, quantized_weight)` pairs sorted by
    /// `(quantized_weight ascending, analysis_output ascending)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if search expansion exceeds [`Self::max_visits`].
    pub fn lookup_surface(&self, surface: &str) -> Result<Vec<(String, i64)>> {
        let Some(pieces) = self.tokenize_surface(surface) else {
            return Ok(Vec::new());
        };
        let raw_paths = self.run_search(&pieces)?;

        let mut results: Vec<(String, i64)> = Vec::with_capacity(raw_paths.len());
        for path in raw_paths {
            let mut decoded = String::new();
            for atom in path.atoms {
                match atom {
                    OutputAtom::Symbol(sym_id) => {
                        if let Some(s) = self.visible_symbol_str(sym_id) {
                            decoded.push_str(s);
                        }
                    }
                    OutputAtom::LiteralChar(ch) => decoded.push(ch),
                }
            }
            results.push((decoded, path.total_weight));
        }

        results.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        results.dedup();
        Ok(results)
    }

    /// Runs bounded deterministic transduction over `input_symbols`, returning accepted outputs
    /// sorted by `(total_weight ascending, output_symbols ascending)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if search expansion exceeds [`Self::max_visits`].
    pub fn transduce(&self, input_symbols: &[u32]) -> Result<Vec<FstOutput>> {
        let pieces: Vec<InputPiece> = input_symbols
            .iter()
            .map(|&id| InputPiece::Known(id))
            .collect();
        let raw_paths = self.run_search(&pieces)?;

        let mut accepted: Vec<FstOutput> = raw_paths
            .into_iter()
            .map(|p| FstOutput {
                output_symbols: p
                    .atoms
                    .into_iter()
                    .filter_map(|atom| match atom {
                        OutputAtom::Symbol(id)
                            if id != FST_EPSILON
                                && self.flag_op(id).is_none()
                                && self
                                    .id_to_symbol
                                    .get(id as usize)
                                    .is_some_and(|s| s != HFST_EPSILON_META) =>
                        {
                            Some(id)
                        }
                        _ => None,
                    })
                    .collect(),
                total_weight: p.total_weight,
            })
            .collect();

        accepted.sort_by(|a, b| {
            a.total_weight
                .cmp(&b.total_weight)
                .then_with(|| a.output_symbols.cmp(&b.output_symbols))
        });
        Ok(accepted)
    }

    #[inline]
    fn flag_op(&self, sym_id: u32) -> Option<FlagDiacriticOperation> {
        self.flag_ops.get(sym_id as usize).copied().flatten()
    }

    #[inline]
    fn visible_symbol_str(&self, sym_id: u32) -> Option<&str> {
        if sym_id == FST_EPSILON || self.flag_op(sym_id).is_some() {
            return None;
        }
        let s = self.id_to_symbol.get(sym_id as usize)?.as_str();
        if s.is_empty() || s == HFST_EPSILON_META {
            None
        } else {
            Some(s)
        }
    }

    fn tokenize_surface(&self, surface: &str) -> Option<Vec<InputPiece>> {
        let mut pieces = Vec::new();
        let mut pos = 0usize;
        while pos < surface.len() {
            let tail = &surface[pos..];
            if let Some(m) = self.input_trie.prefix_matches(tail).last() {
                pieces.push(InputPiece::Known(m.value));
                pos += m.end_byte;
            } else if self.identity_sym_id.is_some() || self.unknown_sym_id.is_some() {
                let ch = tail.chars().next()?;
                pieces.push(InputPiece::UnknownChar(ch));
                pos += ch.len_utf8();
            } else {
                return None;
            }
        }
        Some(pieces)
    }

    fn run_search(&self, input_pieces: &[InputPiece]) -> Result<Vec<AcceptedRawPath>> {
        let init_regs: Box<[i16]> = vec![0_i16; self.num_flag_features].into_boxed_slice();
        let mut stack = vec![RuntimeSearchFrame {
            state: 0,
            input_pos: 0,
            atoms: Vec::new(),
            weight: 0,
            registers: init_regs,
        }];
        let mut visits = 0usize;
        let mut accepted = Vec::new();

        while let Some(frame) = stack.pop() {
            visits += 1;
            if visits > self.max_visits {
                return Err(SpacyError::InvalidInput(format!(
                    "FST transduction exceeded visit bound ({})",
                    self.max_visits
                )));
            }

            match &self.backend {
                FstBackend::Flat {
                    states,
                    transitions,
                } => {
                    let st = states[frame.state as usize];
                    if frame.input_pos == input_pieces.len() && st.is_final {
                        accepted.push(AcceptedRawPath {
                            atoms: frame.atoms.clone(),
                            total_weight: frame.weight.saturating_add(st.final_weight),
                        });
                    }

                    let start = st.trans_start as usize;
                    let end = start + st.trans_len as usize;
                    for tr in transitions[start..end].iter().rev() {
                        self.try_push_arc(
                            &mut stack,
                            &frame,
                            input_pieces,
                            tr.input_sym,
                            tr.output_sym,
                            tr.target_state,
                            tr.weight,
                        );
                    }
                }
                FstBackend::HfstOl {
                    index_table,
                    transition_table,
                    ..
                } => {
                    if frame.state < HFSTOL_TRANSITION_TARGET_TABLE_START {
                        let idx = frame.state as usize;
                        let Some(&hdr_slot) = index_table.get(idx) else {
                            continue;
                        };
                        if frame.input_pos == input_pieces.len()
                            && hdr_slot.input_symbol == HFSTOL_NO_SYMBOL_NUMBER
                            && hdr_slot.target != HFSTOL_NO_TABLE_INDEX
                        {
                            accepted.push(AcceptedRawPath {
                                atoms: frame.atoms.clone(),
                                total_weight: frame
                                    .weight
                                    .saturating_add(hdr_slot.quantized_final_weight),
                            });
                        }

                        // Collect candidate transitions in forward order, then push in reverse for
                        // deterministic depth-first exploration order.
                        let mut arcs: Vec<HfstOlTransitionEntry> = Vec::new();

                        // 1. Epsilon and Flag Diacritic slot at `idx + 1`.
                        if let Some(&eps_slot) = index_table.get(idx + 1)
                            && eps_slot.input_symbol == 0
                            && eps_slot.target != HFSTOL_NO_TABLE_INDEX
                        {
                            let mut t =
                                (eps_slot.target - HFSTOL_TRANSITION_TARGET_TABLE_START) as usize;
                            while let Some(&tr) = transition_table.get(t) {
                                if tr.input_symbol == 0
                                    || self.flag_op(u32::from(tr.input_symbol)).is_some()
                                {
                                    arcs.push(tr);
                                    t += 1;
                                } else {
                                    break;
                                }
                            }
                        }

                        // 2. Consuming input symbol slot(s) at `idx + 1 + sym`.
                        if let Some(&piece) = input_pieces.get(frame.input_pos) {
                            let mut candidate_syms = [0_u32; 2];
                            let mut candidate_len = 0usize;
                            match piece {
                                InputPiece::Known(sym_id) if sym_id > 0 => {
                                    candidate_syms[0] = sym_id;
                                    candidate_len = 1;
                                }
                                InputPiece::UnknownChar(_) => {
                                    if let Some(unk) = self.unknown_sym_id {
                                        candidate_syms[candidate_len] = unk;
                                        candidate_len += 1;
                                    }
                                    if let Some(id_sym) = self.identity_sym_id {
                                        candidate_syms[candidate_len] = id_sym;
                                        candidate_len += 1;
                                    }
                                }
                                InputPiece::Known(_) => {}
                            }

                            for &sym_id in &candidate_syms[..candidate_len] {
                                let Some(sym_u16) = u16::try_from(sym_id).ok() else {
                                    continue;
                                };
                                let Some(slot_idx) = idx
                                    .checked_add(1)
                                    .and_then(|v| v.checked_add(sym_id as usize))
                                else {
                                    continue;
                                };
                                if let Some(&sym_slot) = index_table.get(slot_idx)
                                    && sym_slot.input_symbol == sym_u16
                                    && sym_slot.target != HFSTOL_NO_TABLE_INDEX
                                {
                                    let mut t = (sym_slot.target
                                        - HFSTOL_TRANSITION_TARGET_TABLE_START)
                                        as usize;
                                    while let Some(&tr) = transition_table.get(t) {
                                        if tr.input_symbol == sym_u16 {
                                            arcs.push(tr);
                                            t += 1;
                                        } else {
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        for tr in arcs.into_iter().rev() {
                            self.try_push_arc(
                                &mut stack,
                                &frame,
                                input_pieces,
                                u32::from(tr.input_symbol),
                                u32::from(tr.output_symbol),
                                tr.target,
                                tr.weight,
                            );
                        }
                    } else if frame.state != HFSTOL_NO_TABLE_INDEX {
                        let base = (frame.state - HFSTOL_TRANSITION_TARGET_TABLE_START) as usize;
                        let Some(&first) = transition_table.get(base) else {
                            continue;
                        };

                        let t0 = if first.input_symbol == HFSTOL_NO_SYMBOL_NUMBER
                            && first.output_symbol == HFSTOL_NO_SYMBOL_NUMBER
                            && first.target == 1
                        {
                            if frame.input_pos == input_pieces.len() {
                                accepted.push(AcceptedRawPath {
                                    atoms: frame.atoms.clone(),
                                    total_weight: frame.weight.saturating_add(first.weight),
                                });
                            }
                            base + 1
                        } else {
                            base
                        };

                        let mut arcs: Vec<HfstOlTransitionEntry> = Vec::new();
                        let mut t = t0;
                        while let Some(&tr) = transition_table.get(t) {
                            if tr.input_symbol == HFSTOL_NO_SYMBOL_NUMBER {
                                break;
                            }
                            arcs.push(tr);
                            t += 1;
                        }

                        for tr in arcs.into_iter().rev() {
                            self.try_push_arc(
                                &mut stack,
                                &frame,
                                input_pieces,
                                u32::from(tr.input_symbol),
                                u32::from(tr.output_symbol),
                                tr.target,
                                tr.weight,
                            );
                        }
                    }
                }
            }
        }

        Ok(accepted)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_push_arc(
        &self,
        stack: &mut Vec<RuntimeSearchFrame>,
        frame_ref: &RuntimeSearchFrame,
        input_pieces: &[InputPiece],
        in_sym: u32,
        out_sym: u32,
        target_state: u32,
        arc_weight: i64,
    ) {
        let in_flag = self.flag_op(in_sym);
        let is_non_consuming = in_sym == FST_EPSILON || in_flag.is_some();

        let mut next_input_pos = frame_ref.input_pos;
        let mut matched_unknown_char: Option<char> = None;

        if !is_non_consuming {
            let Some(&piece) = input_pieces.get(next_input_pos) else {
                return;
            };
            match piece {
                InputPiece::Known(expected_sym) => {
                    if in_sym != expected_sym {
                        return;
                    }
                }
                InputPiece::UnknownChar(ch) => {
                    let matches_unk = self.unknown_sym_id == Some(in_sym);
                    let matches_id = self.identity_sym_id == Some(in_sym);
                    if !matches_unk && !matches_id {
                        return;
                    }
                    matched_unknown_char = Some(ch);
                }
            }
            next_input_pos += 1;
        }

        let out_flag = if out_sym == in_sym {
            None
        } else {
            self.flag_op(out_sym)
        };

        let mut next_regs = frame_ref.registers.clone();
        if let Some(op) = in_flag
            && !op.apply(&mut next_regs)
        {
            return;
        }
        if let Some(op) = out_flag
            && !op.apply(&mut next_regs)
        {
            return;
        }

        let mut next_atoms = frame_ref.atoms.clone();
        if out_sym != FST_EPSILON && self.flag_op(out_sym).is_none() {
            if let Some(ch) = matched_unknown_char
                && self.identity_sym_id == Some(out_sym)
            {
                next_atoms.push(OutputAtom::LiteralChar(ch));
            } else if self.unknown_sym_id != Some(out_sym) {
                next_atoms.push(OutputAtom::Symbol(out_sym));
            }
        }

        stack.push(RuntimeSearchFrame {
            state: target_state,
            input_pos: next_input_pos,
            atoms: next_atoms,
            weight: frame_ref.weight.saturating_add(arc_weight),
            registers: next_regs,
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputPiece {
    Known(u32),
    UnknownChar(char),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputAtom {
    Symbol(u32),
    LiteralChar(char),
}

#[derive(Debug, Clone)]
struct AcceptedRawPath {
    atoms: Vec<OutputAtom>,
    total_weight: i64,
}

#[derive(Clone)]
struct RuntimeSearchFrame {
    state: u32,
    input_pos: usize,
    atoms: Vec<OutputAtom>,
    weight: i64,
    registers: Box<[i16]>,
}

struct CompiledAlphabet {
    sym_map: BTreeMap<String, u32>,
    input_trie: SafeDoubleArrayTrie,
    flag_ops: Vec<Option<FlagDiacriticOperation>>,
    num_flag_features: usize,
    unknown_sym_id: Option<u32>,
    identity_sym_id: Option<u32>,
}

fn compile_alphabet(
    symbols: &[String],
    input_symbol_count: usize,
    reject_duplicates: bool,
) -> Result<CompiledAlphabet> {
    if input_symbol_count > symbols.len() {
        return Err(SpacyError::InvalidInput(format!(
            "FST input_symbol_count ({input_symbol_count}) exceeds symbol count ({})",
            symbols.len()
        )));
    }

    let mut sym_map = BTreeMap::new();
    let mut flag_ops = Vec::with_capacity(symbols.len());
    let mut feat_ids: BTreeMap<String, u16> = BTreeMap::new();
    let mut val_ids: BTreeMap<String, i16> = BTreeMap::new();
    let mut trie_entries: BTreeMap<&str, u32> = BTreeMap::new();
    let mut unknown_sym_id = None;
    let mut identity_sym_id = None;

    for (idx, sym) in symbols.iter().enumerate() {
        let id = u32::try_from(idx).map_err(|_| {
            SpacyError::InvalidInput(String::from("FST symbol table exceeds u32::MAX"))
        })?;

        if idx == 0 {
            flag_ops.push(None);
            continue;
        }

        if sym.is_empty() {
            if reject_duplicates {
                return Err(SpacyError::InvalidInput(format!(
                    "FST symbol[{idx}] must not be empty (index 0 is reserved for epsilon)"
                )));
            }
            flag_ops.push(None);
            continue;
        }

        if let Some(prev) = sym_map.insert(sym.clone(), id) {
            if reject_duplicates {
                return Err(SpacyError::InvalidInput(format!(
                    "duplicate FST symbol '{sym}' at index {idx}"
                )));
            }
            // Keep first ID in deterministic HFST-OL symbol lookup if repeated.
            sym_map.insert(sym.clone(), prev);
        }

        let parsed_flag = parse_flag_diacritic_symbol(sym, &mut feat_ids, &mut val_ids)?;
        flag_ops.push(parsed_flag);

        if sym == HFST_UNKNOWN_META && idx < input_symbol_count {
            unknown_sym_id = Some(id);
        } else if sym == HFST_IDENTITY_META && idx < input_symbol_count {
            identity_sym_id = Some(id);
        } else if idx < input_symbol_count && parsed_flag.is_none() && sym != HFST_EPSILON_META {
            trie_entries.entry(sym.as_str()).or_insert(id);
        }
    }

    let sorted_pairs: Vec<(&str, u32)> = trie_entries.into_iter().collect();
    let input_trie = if sorted_pairs.is_empty() {
        SafeDoubleArrayTrie::empty()
    } else {
        SafeDoubleArrayTrie::from_sorted_entries(&sorted_pairs)?
    };

    Ok(CompiledAlphabet {
        sym_map,
        input_trie,
        flag_ops,
        num_flag_features: feat_ids.len(),
        unknown_sym_id,
        identity_sym_id,
    })
}

fn parse_flag_diacritic_symbol(
    sym: &str,
    feat_ids: &mut BTreeMap<String, u16>,
    val_ids: &mut BTreeMap<String, i16>,
) -> Result<Option<FlagDiacriticOperation>> {
    if sym.len() < 5 || !sym.starts_with('@') || !sym.ends_with('@') || sym.starts_with("@_") {
        return Ok(None);
    }

    let inner = &sym[1..sym.len() - 1];
    let mut parts = inner.split('.');
    let Some(op_str) = parts.next() else {
        return Ok(None);
    };
    let Some(feat_str) = parts.next() else {
        return Ok(None);
    };
    let val_opt = parts.next();
    if parts.next().is_some() || feat_str.is_empty() {
        return Ok(None);
    }
    if let Some(v) = val_opt
        && v.is_empty()
    {
        return Ok(None);
    }

    let (operator, needs_val) = match op_str {
        "P" => (FlagOperator::PositiveSet, true),
        "N" => (FlagOperator::NegativeSet, true),
        "U" => (FlagOperator::Unify, true),
        "R" => (FlagOperator::Require, false),
        "D" => (FlagOperator::Disallow, false),
        "C" => (FlagOperator::Clear, false),
        _ => return Ok(None),
    };

    if needs_val && val_opt.is_none() {
        return Ok(None);
    }

    let next_feat_len = feat_ids.len();
    let feature_id = if let Some(&existing) = feat_ids.get(feat_str) {
        existing
    } else {
        let assigned = u16::try_from(next_feat_len).map_err(|_| {
            SpacyError::InvalidInput(String::from(
                "Flag Diacritic feature count exceeds u16::MAX",
            ))
        })?;
        feat_ids.insert(String::from(feat_str), assigned);
        assigned
    };

    let value_id = match (operator, val_opt) {
        (FlagOperator::Clear, _) | (_, None) => 0_i16,
        (_, Some(val_str)) => {
            if let Some(&existing) = val_ids.get(val_str) {
                existing
            } else {
                let next_val = val_ids.len().saturating_add(1);
                let assigned = i16::try_from(next_val).map_err(|_| {
                    SpacyError::InvalidInput(String::from(
                        "Flag Diacritic distinct value count exceeds i16::MAX",
                    ))
                })?;
                val_ids.insert(String::from(val_str), assigned);
                assigned
            }
        }
    };

    Ok(Some(FlagDiacriticOperation {
        operator,
        feature_id,
        value_id,
    }))
}

fn hfstol_err(msg: impl Into<String>) -> SpacyError {
    SpacyError::Serialization {
        format: "hfstol",
        message: msg.into(),
    }
}

fn parse_hfst3_container_header(bytes: &[u8]) -> Result<(usize, Option<bool>)> {
    if bytes.len() < 8 || &bytes[..5] != HFSTOL_MAGIC {
        return Err(hfstol_err(
            "missing 'HFST\\0' preamble in .hfstol binary stream",
        ));
    }

    let rem_len = usize::from(read_u16_le(bytes, 5)?);
    if bytes[7] != 0 {
        return Err(hfstol_err(
            "malformed HFST v3 container header: expected reserved NUL byte at offset 7",
        ));
    }

    let body_start = 8usize;
    let body_end = body_start
        .checked_add(rem_len)
        .ok_or_else(|| hfstol_err("HFST v3 container header size overflow"))?;
    if body_end > bytes.len() {
        return Err(hfstol_err(format!(
            "truncated HFST v3 container header: declared {rem_len} bytes, available {} bytes",
            bytes.len().saturating_sub(body_start)
        )));
    }

    let body = &bytes[body_start..body_end];
    let mut fields: Vec<&str> = Vec::new();
    for raw_part in body.split(|&b| b == 0) {
        if raw_part.is_empty() {
            continue;
        }
        let s = std::str::from_utf8(raw_part)
            .map_err(|e| hfstol_err(format!("non-UTF-8 string in HFST v3 header: {e}")))?;
        fields.push(s);
    }

    let mut declared_weighted = None;
    let mut idx = 0usize;
    while idx + 1 < fields.len() {
        let key = fields[idx];
        let val = fields[idx + 1];
        if key == "type" {
            match val {
                "HFST_OL" => declared_weighted = Some(false),
                "HFST_OLW" => declared_weighted = Some(true),
                other => {
                    return Err(hfstol_err(format!(
                        "unsupported HFST transducer backend type '{other}' (expected 'HFST_OL' or 'HFST_OLW')"
                    )));
                }
            }
        }
        idx += 2;
    }

    Ok((body_end, declared_weighted))
}

fn parse_hfstol_transducer_header(
    bytes: &[u8],
    offset: usize,
    declared_weighted: Option<bool>,
) -> Result<(HfstOlHeader, usize)> {
    let end = offset
        .checked_add(HFSTOL_TRANSDUCER_HEADER_BYTES)
        .ok_or_else(|| hfstol_err("HFST-OL TransducerHeader offset overflow"))?;
    if end > bytes.len() {
        return Err(hfstol_err(format!(
            "truncated HFST-OL TransducerHeader at offset {offset} (need 56 bytes, found {})",
            bytes.len().saturating_sub(offset)
        )));
    }

    let number_of_input_symbols = read_u16_le(bytes, offset)?;
    let number_of_symbols = read_u16_le(bytes, offset + 2)?;
    if number_of_symbols == 0 {
        return Err(hfstol_err(
            "HFST-OL TransducerHeader number_of_symbols must be at least 1",
        ));
    }
    if number_of_input_symbols > number_of_symbols {
        return Err(hfstol_err(format!(
            "HFST-OL number_of_input_symbols ({number_of_input_symbols}) exceeds number_of_symbols ({number_of_symbols})"
        )));
    }
    if number_of_symbols == HFSTOL_NO_SYMBOL_NUMBER {
        return Err(hfstol_err(
            "HFST-OL number_of_symbols collides with NO_SYMBOL_NUMBER sentinel (65535)",
        ));
    }

    let size_of_transition_index_table = read_u32_le(bytes, offset + 4)?;
    let size_of_transition_target_table = read_u32_le(bytes, offset + 8)?;
    let number_of_states = read_u32_le(bytes, offset + 12)?;
    let number_of_transitions = read_u32_le(bytes, offset + 16)?;
    let weighted_flag = read_u32_le(bytes, offset + 20)? != 0;

    if let Some(expected_w) = declared_weighted
        && expected_w != weighted_flag
    {
        return Err(hfstol_err(format!(
            "HFST v3 header type (weighted={expected_w}) disagrees with TransducerHeader weighted flag ({weighted_flag})"
        )));
    }

    Ok((
        HfstOlHeader {
            number_of_input_symbols,
            number_of_symbols,
            size_of_transition_index_table,
            size_of_transition_target_table,
            number_of_states,
            number_of_transitions,
            weighted: weighted_flag,
        },
        end,
    ))
}

fn parse_hfstol_alphabet(
    bytes: &[u8],
    mut cursor: usize,
    symbol_count: usize,
) -> Result<(Vec<String>, usize)> {
    let mut symbols = Vec::with_capacity(symbol_count);
    for sym_idx in 0..symbol_count {
        let Some(rel_nul) = bytes
            .get(cursor..)
            .and_then(|s| s.iter().position(|&b| b == 0))
        else {
            return Err(hfstol_err(format!(
                "unterminated NUL string in HFST-OL alphabet at symbol[{sym_idx}]"
            )));
        };
        let raw_str = std::str::from_utf8(&bytes[cursor..cursor + rel_nul]).map_err(|e| {
            hfstol_err(format!(
                "invalid UTF-8 in HFST-OL alphabet symbol[{sym_idx}]: {e}"
            ))
        })?;
        symbols.push(String::from(raw_str));
        cursor += rel_nul + 1;
    }
    Ok((symbols, cursor))
}

fn validate_hfstol_state_target(
    target: u32,
    index_count: usize,
    trans_count: usize,
    trans_idx: usize,
) -> Result<()> {
    if target == HFSTOL_NO_TABLE_INDEX {
        return Err(hfstol_err(format!(
            "HFST-OL transition_table[{trans_idx}] has NO_TABLE_INDEX target on active transition"
        )));
    }
    if target < HFSTOL_TRANSITION_TARGET_TABLE_START {
        if (target as usize) >= index_count {
            return Err(hfstol_err(format!(
                "HFST-OL transition_table[{trans_idx}] IndexTable target {target} exceeds index table size {index_count}"
            )));
        }
    } else {
        let rel = (target - HFSTOL_TRANSITION_TARGET_TABLE_START) as usize;
        if rel >= trans_count {
            return Err(hfstol_err(format!(
                "HFST-OL transition_table[{trans_idx}] TransitionTable target {rel} exceeds target table size {trans_count}"
            )));
        }
    }
    Ok(())
}

fn quantize_f32_weight(w: f32, label: &str) -> Result<i64> {
    if !w.is_finite() {
        return Err(hfstol_err(format!(
            "non-finite f32 {label} weight ({w}) in HFST_OLW binary"
        )));
    }
    let scaled = (f64::from(w) * (HFSTOL_WEIGHT_SCALE as f64)).round();
    let max_bound = (i64::MAX / 4) as f64;
    let min_bound = (i64::MIN / 4) as f64;
    if !scaled.is_finite() || !(min_bound..=max_bound).contains(&scaled) {
        return Err(hfstol_err(format!(
            "out-of-range f32 {label} weight ({w}) overflows fixed-point i64 quantization"
        )));
    }
    #[allow(clippy::cast_possible_truncation)]
    let quantized = scaled as i64;
    Ok(quantized)
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16> {
    let slice = bytes
        .get(offset..offset.saturating_add(2))
        .ok_or_else(|| hfstol_err(format!("unexpected EOF reading u16 at offset {offset}")))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset.saturating_add(4))
        .ok_or_else(|| hfstol_err(format!("unexpected EOF reading u32 at offset {offset}")))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn assert_send_sync<T: Send + Sync>() {}

    /// Clean-room pure-Rust serializer producing standard binary `.hfstol` (`HFST_OL` and
    /// `HFST_OLW`) test fixtures in memory without external binaries or copyleft assets.
    #[derive(Debug, Clone)]
    struct SyntheticHfstolBuilder {
        weighted: bool,
        backend_type: &'static str,
        input_symbols: Vec<String>,
        extra_output_symbols: Vec<String>,
        states: Vec<SyntheticState>,
    }

    #[derive(Debug, Clone)]
    struct SyntheticArc {
        in_sym: u16,
        out_sym: u16,
        target_state: usize,
        weight: f32,
    }

    #[derive(Debug, Clone)]
    struct SyntheticState {
        is_final: bool,
        final_weight: f32,
        direct_in_target_table: bool,
        arcs: Vec<SyntheticArc>,
    }

    impl SyntheticHfstolBuilder {
        fn new(weighted: bool) -> Self {
            Self {
                weighted,
                backend_type: if weighted { "HFST_OLW" } else { "HFST_OL" },
                input_symbols: vec![String::from(HFST_EPSILON_META)],
                extra_output_symbols: Vec::new(),
                states: Vec::new(),
            }
        }

        fn add_input_symbol(&mut self, sym: &str) -> u16 {
            assert!(
                self.extra_output_symbols.is_empty(),
                "add_input_symbol must be called before add_output_only_symbol"
            );
            if let Some(pos) = self.input_symbols.iter().position(|s| s == sym) {
                return u16::try_from(pos).unwrap();
            }
            let id = u16::try_from(self.input_symbols.len()).unwrap();
            self.input_symbols.push(String::from(sym));
            id
        }

        fn add_output_only_symbol(&mut self, sym: &str) -> u16 {
            if let Some(pos) = self.input_symbols.iter().position(|s| s == sym) {
                return u16::try_from(pos).unwrap();
            }
            if let Some(pos) = self.extra_output_symbols.iter().position(|s| s == sym) {
                return u16::try_from(self.input_symbols.len() + pos).unwrap();
            }
            let id =
                u16::try_from(self.input_symbols.len() + self.extra_output_symbols.len()).unwrap();
            self.extra_output_symbols.push(String::from(sym));
            id
        }

        fn add_state(&mut self, is_final: bool, final_weight: f32, direct: bool) -> usize {
            let idx = self.states.len();
            // State 0 must always reside in IndexTable.
            let direct_in_target_table = idx > 0 && direct;
            self.states.push(SyntheticState {
                is_final,
                final_weight,
                direct_in_target_table,
                arcs: Vec::new(),
            });
            idx
        }

        fn add_arc(
            &mut self,
            from_state: usize,
            in_sym: u16,
            out_sym: u16,
            target_state: usize,
            weight: f32,
        ) {
            self.states[from_state].arcs.push(SyntheticArc {
                in_sym,
                out_sym,
                target_state,
                weight,
            });
        }

        fn build_bytes(&self) -> Vec<u8> {
            let num_input = u16::try_from(self.input_symbols.len()).unwrap();
            let mut all_symbols = self.input_symbols.clone();
            all_symbols.extend(self.extra_output_symbols.iter().cloned());
            let num_symbols = u16::try_from(all_symbols.len()).unwrap();

            // Identify which symbols are flag diacritics so they group into slot `s + 1` (bucket 0).
            let mut feat_ids = BTreeMap::new();
            let mut val_ids = BTreeMap::new();
            let is_flag: Vec<bool> = all_symbols
                .iter()
                .map(|s| {
                    parse_flag_diacritic_symbol(s, &mut feat_ids, &mut val_ids)
                        .unwrap()
                        .is_some()
                })
                .collect();

            // Two-pass layout:
            // 1. Assign base addresses for every state (`IndexTable` index `< 2^31` for indexed
            //    states, or `TransitionTable` index `2^31 + offset` for direct states).
            let stride = usize::from(num_input) + 1;
            let mut index_entries: Vec<(u16, u32)> = Vec::new();
            let mut trans_entries: Vec<(u16, u16, u32, f32)> = Vec::new();
            let mut state_addresses: Vec<u32> = vec![0; self.states.len()];

            // Reserve IndexTable blocks for indexed states first.
            for (st_id, st) in self.states.iter().enumerate() {
                if !st.direct_in_target_table {
                    let base = u32::try_from(index_entries.len()).unwrap();
                    state_addresses[st_id] = base;
                    let hdr_target = if st.is_final {
                        if self.weighted {
                            st.final_weight.to_bits()
                        } else {
                            1
                        }
                    } else {
                        HFSTOL_NO_TABLE_INDEX
                    };
                    index_entries.push((HFSTOL_NO_SYMBOL_NUMBER, hdr_target));
                    for _ in 0..usize::from(num_input) {
                        index_entries.push((HFSTOL_NO_SYMBOL_NUMBER, HFSTOL_NO_TABLE_INDEX));
                    }
                }
            }
            let _ = stride;

            // Reserve TransitionTable blocks for direct states (`>= TRANSITION_TARGET_TABLE_START`).
            let mut direct_arc_fixups: Vec<(usize, usize)> = Vec::new();
            for (st_id, st) in self.states.iter().enumerate() {
                if st.direct_in_target_table {
                    let rel_base = u32::try_from(trans_entries.len()).unwrap();
                    state_addresses[st_id] = HFSTOL_TRANSITION_TARGET_TABLE_START + rel_base;
                    if st.is_final {
                        trans_entries.push((
                            HFSTOL_NO_SYMBOL_NUMBER,
                            HFSTOL_NO_SYMBOL_NUMBER,
                            1,
                            st.final_weight,
                        ));
                    }
                    for arc in &st.arcs {
                        let t_pos = trans_entries.len();
                        trans_entries.push((arc.in_sym, arc.out_sym, 0, arc.weight));
                        direct_arc_fixups.push((t_pos, arc.target_state));
                    }
                    // Sentinel terminator after direct state's transition block.
                    trans_entries.push((
                        HFSTOL_NO_SYMBOL_NUMBER,
                        HFSTOL_NO_SYMBOL_NUMBER,
                        HFSTOL_NO_TABLE_INDEX,
                        0.0,
                    ));
                }
            }

            // Populate transition blocks for indexed states and wire their IndexTable slots.
            for (st_id, st) in self.states.iter().enumerate() {
                if st.direct_in_target_table {
                    continue;
                }
                let base = state_addresses[st_id] as usize;
                let mut by_bucket: BTreeMap<u16, Vec<&SyntheticArc>> = BTreeMap::new();
                for arc in &st.arcs {
                    let bucket = if arc.in_sym == 0 || is_flag[arc.in_sym as usize] {
                        0
                    } else {
                        arc.in_sym
                    };
                    by_bucket.entry(bucket).or_default().push(arc);
                }

                for (bucket_sym, bucket_arcs) in by_bucket {
                    let rel_t0 = u32::try_from(trans_entries.len()).unwrap();
                    index_entries[base + 1 + usize::from(bucket_sym)] =
                        (bucket_sym, HFSTOL_TRANSITION_TARGET_TABLE_START + rel_t0);
                    for arc in bucket_arcs {
                        let t_pos = trans_entries.len();
                        trans_entries.push((arc.in_sym, arc.out_sym, 0, arc.weight));
                        direct_arc_fixups.push((t_pos, arc.target_state));
                    }
                    trans_entries.push((
                        HFSTOL_NO_SYMBOL_NUMBER,
                        HFSTOL_NO_SYMBOL_NUMBER,
                        HFSTOL_NO_TABLE_INDEX,
                        0.0,
                    ));
                }
            }

            for (t_pos, dst_state) in direct_arc_fixups {
                trans_entries[t_pos].2 = state_addresses[dst_state];
            }

            let total_arcs: u32 = self
                .states
                .iter()
                .map(|s| u32::try_from(s.arcs.len()).unwrap())
                .sum();

            // Serialize HFST v3 container header + 56-byte TransducerHeader + Alphabet + Tables.
            let mut out = Vec::new();
            out.extend_from_slice(HFSTOL_MAGIC);
            let mut props = Vec::new();
            props.extend_from_slice(b"version\x003.3\0type\0");
            props.extend_from_slice(self.backend_type.as_bytes());
            props.extend_from_slice(b"\0\0");
            out.extend_from_slice(&u16::try_from(props.len()).unwrap().to_le_bytes());
            out.push(0_u8);
            out.extend_from_slice(&props);

            // 56-byte TransducerHeader
            out.extend_from_slice(&num_input.to_le_bytes());
            out.extend_from_slice(&num_symbols.to_le_bytes());
            out.extend_from_slice(&u32::try_from(index_entries.len()).unwrap().to_le_bytes());
            out.extend_from_slice(&u32::try_from(trans_entries.len()).unwrap().to_le_bytes());
            out.extend_from_slice(&u32::try_from(self.states.len()).unwrap().to_le_bytes());
            out.extend_from_slice(&total_arcs.to_le_bytes());
            let weighted_u32: u32 = u32::from(self.weighted);
            out.extend_from_slice(&weighted_u32.to_le_bytes());
            for _ in 0..8 {
                out.extend_from_slice(&0_u32.to_le_bytes());
            }

            for sym in &all_symbols {
                out.extend_from_slice(sym.as_bytes());
                out.push(0_u8);
            }

            for &(in_sym, target) in &index_entries {
                out.extend_from_slice(&in_sym.to_le_bytes());
                out.extend_from_slice(&target.to_le_bytes());
            }

            for &(in_sym, out_sym, target, weight) in &trans_entries {
                out.extend_from_slice(&in_sym.to_le_bytes());
                out.extend_from_slice(&out_sym.to_le_bytes());
                out.extend_from_slice(&target.to_le_bytes());
                if self.weighted {
                    out.extend_from_slice(&weight.to_bits().to_le_bytes());
                }
            }

            out
        }
    }

    #[test]
    fn fst_runtime_transduces_affix_and_enforces_visit_limit() {
        assert_send_sync::<FstRuntime>();

        let symbols = vec![
            String::new(),
            String::from("ev"),
            String::from("ler"),
            String::from("+NOUN"),
            String::from("+PL"),
        ];
        let states = vec![
            FstState {
                trans_start: 0,
                trans_len: 1,
                is_final: false,
                final_weight: 0,
            },
            FstState {
                trans_start: 1,
                trans_len: 2,
                is_final: false,
                final_weight: 0,
            },
            FstState {
                trans_start: 3,
                trans_len: 0,
                is_final: true,
                final_weight: 5,
            },
        ];
        let transitions = vec![
            FstTransition {
                input_sym: 1,
                output_sym: 1,
                target_state: 1,
                weight: 10,
            },
            FstTransition {
                input_sym: FST_EPSILON,
                output_sym: 3,
                target_state: 1,
                weight: 1,
            },
            FstTransition {
                input_sym: 2,
                output_sym: 4,
                target_state: 2,
                weight: 2,
            },
        ];

        let acyclic_states = vec![
            FstState {
                trans_start: 0,
                trans_len: 1,
                is_final: false,
                final_weight: 0,
            },
            FstState {
                trans_start: 1,
                trans_len: 1,
                is_final: false,
                final_weight: 0,
            },
            FstState {
                trans_start: 2,
                trans_len: 1,
                is_final: false,
                final_weight: 0,
            },
            FstState {
                trans_start: 3,
                trans_len: 0,
                is_final: true,
                final_weight: 5,
            },
        ];
        let acyclic_trans = vec![
            FstTransition {
                input_sym: 1,
                output_sym: 1,
                target_state: 1,
                weight: 10,
            },
            FstTransition {
                input_sym: FST_EPSILON,
                output_sym: 3,
                target_state: 2,
                weight: 1,
            },
            FstTransition {
                input_sym: 2,
                output_sym: 4,
                target_state: 3,
                weight: 2,
            },
        ];
        let fst = FstRuntime::new(acyclic_states, acyclic_trans, symbols.clone(), 64).unwrap();
        let input = fst.encode_tokens(&["ev", "ler"]).unwrap();
        let out = fst.transduce(&input).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].total_weight, 18);
        assert_eq!(
            fst.decode_symbols(&out[0].output_symbols).unwrap(),
            "ev+NOUN+PL"
        );

        let cyclic = FstRuntime::new(states, transitions, symbols, 16).unwrap();
        assert!(matches!(
            cyclic.transduce(&[1, 2]),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[test]
    fn hfstol_unweighted_and_weighted_loaders_support_direct_states_identity_and_file_io() {
        // 1. Unweighted HFST_OL mixing IndexTable states and direct TransitionTable states.
        let mut b = SyntheticHfstolBuilder::new(false);
        let s_id = b.add_input_symbol(HFST_IDENTITY_META);
        let s_e = b.add_input_symbol("e");
        let s_v = b.add_input_symbol("v");
        let s_ler = b.add_input_symbol("ler");
        let s_de = b.add_input_symbol("de");
        let o_noun = b.add_output_only_symbol("+NOUN");
        let o_pl = b.add_output_only_symbol("+PL");
        let o_loc = b.add_output_only_symbol("+LOC");
        let o_guess = b.add_output_only_symbol("+PROPN");

        let st0 = b.add_state(false, 0.0, false);
        let st1 = b.add_state(false, 0.0, true); // direct TransitionTable state
        let st2 = b.add_state(false, 0.0, false);
        let st3 = b.add_state(true, 0.0, false); // `ev` -> `ev+NOUN`
        let st4 = b.add_state(true, 0.0, true); // `evler` -> `ev+NOUN+PL` (direct final + arc)
        let st5 = b.add_state(true, 0.0, true); // `evlerde` -> `ev+NOUN+PL+LOC` (direct leaf)
        let st_unk = b.add_state(true, 0.0, true);

        b.add_arc(st0, s_e, s_e, st1, 0.0);
        b.add_arc(st1, s_v, s_v, st2, 0.0);
        b.add_arc(st2, 0, o_noun, st3, 0.0);
        b.add_arc(st3, s_ler, o_pl, st4, 0.0);
        b.add_arc(st4, s_de, o_loc, st5, 0.0);

        // Single-char identity guesser arc from st0 for out-of-alphabet characters (`'Ω'`).
        b.add_arc(st0, s_id, s_id, st_unk, 0.0);
        b.add_arc(st_unk, 0, o_guess, st5, 0.0);

        let raw_ol = b.build_bytes();
        let fst_ol = FstRuntime::from_hfstol_bytes(&raw_ol, &SegmenterLimits::default()).unwrap();
        assert!(!fst_ol.is_weighted());
        assert_eq!(fst_ol.state_count(), 7);
        assert_eq!(
            fst_ol.lookup_surface("ev").unwrap(),
            vec![(String::from("ev+NOUN"), 0)]
        );
        assert_eq!(
            fst_ol.lookup_surface("evler").unwrap(),
            vec![(String::from("ev+NOUN+PL"), 0)]
        );
        assert_eq!(
            fst_ol.lookup_surface("evlerde").unwrap(),
            vec![(String::from("ev+NOUN+PL+LOC"), 0)]
        );
        assert_eq!(
            fst_ol.lookup_surface("Ω").unwrap(),
            vec![(String::from("Ω"), 0), (String::from("Ω+PROPN"), 0),]
        );

        // 2. Weighted HFST_OLW with `f32 -> i64` fixed-point quantization + file roundtrip.
        let mut bw = SyntheticHfstolBuilder::new(true);
        let w_k = bw.add_input_symbol("k");
        let w_a = bw.add_input_symbol("a");
        let w_z = bw.add_input_symbol("z");
        let o_n = bw.add_output_only_symbol("<N>");
        let o_v = bw.add_output_only_symbol("<V><imp>");

        let q0 = bw.add_state(false, 0.0, false);
        let q1 = bw.add_state(false, 0.0, true);
        let q2 = bw.add_state(false, 0.0, true);
        let q3 = bw.add_state(false, 0.0, false);
        let q_noun = bw.add_state(true, 0.25, true);
        let q_verb = bw.add_state(true, 1.5, false);

        bw.add_arc(q0, w_k, w_k, q1, 0.5);
        bw.add_arc(q1, w_a, w_a, q2, 0.0);
        bw.add_arc(q2, w_z, w_z, q3, 0.25);
        bw.add_arc(q3, 0, o_v, q_verb, 0.5); // total = 0.5 + 0.25 + 0.5 + 1.5 = 2.75 -> 2_750_000
        bw.add_arc(q3, 0, o_n, q_noun, 0.125); // total = 0.5 + 0.25 + 0.125 + 0.25 = 1.125 -> 1_125_000

        let raw_olw = bw.build_bytes();
        let pid = std::process::id();
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_path = std::env::temp_dir().join(format!("spacy_seg_synth_{pid}_{stamp}.hfstol"));
        fs::write(&tmp_path, &raw_olw).unwrap();
        let fst_olw = FstRuntime::from_hfstol_file(&tmp_path, &SegmenterLimits::default()).unwrap();
        let _ = fs::remove_file(&tmp_path);

        assert!(fst_olw.is_weighted());
        let analyses = fst_olw.lookup_surface("kaz").unwrap();
        assert_eq!(
            analyses,
            vec![
                (String::from("kaz<N>"), 1_125_000),
                (String::from("kaz<V><imp>"), 2_750_000),
            ]
        );
    }

    #[test]
    fn hfstol_executes_all_six_flag_diacritic_operators_lock_free_across_threads() {
        let mut b = SyntheticHfstolBuilder::new(false);
        let s_ev = b.add_input_symbol("ev");
        let s_at = b.add_input_symbol("at");
        let s_ler = b.add_input_symbol("ler");
        let s_lar = b.add_input_symbol("lar");
        let s_cmp = b.add_input_symbol("-");
        let s_su = b.add_input_symbol("su");

        // All 6 Flag Diacritic operators: P, N, R, D, C, U
        let f_p_front = b.add_input_symbol("@P.HARM.FRONT@");
        let f_p_back = b.add_input_symbol("@P.HARM.BACK@");
        let f_r_front = b.add_input_symbol("@R.HARM.FRONT@");
        let f_r_back = b.add_input_symbol("@R.HARM.BACK@");
        let f_r_any = b.add_input_symbol("@R.HARM@");
        let f_c_harm = b.add_input_symbol("@C.HARM@");
        let f_d_harm_unset = b.add_input_symbol("@D.HARM@");
        let f_n_pl = b.add_input_symbol("@N.NUM.PL@");
        let f_d_pl = b.add_input_symbol("@D.NUM.PL@");
        let f_u_sg = b.add_input_symbol("@U.NUM.SG@");
        let f_u_pl = b.add_input_symbol("@U.NUM.PL@");

        let o_pl = b.add_output_only_symbol("+PL");
        let o_sg = b.add_output_only_symbol("+SG");
        let o_cmp = b.add_output_only_symbol("+CMP+");

        let st0 = b.add_state(false, 0.0, false);
        let st_ev = b.add_state(false, 0.0, true);
        let st_at = b.add_state(false, 0.0, true);
        let st_stem = b.add_state(false, 0.0, false);
        let st_after_n = b.add_state(false, 0.0, false);
        let st_sg_ok = b.add_state(true, 0.0, true);
        let st_pl_front = b.add_state(false, 0.0, true);
        let st_pl_back = b.add_state(false, 0.0, true);
        let st_pl_done = b.add_state(true, 0.0, false);
        let st_reset = b.add_state(false, 0.0, true);
        let st_d_check = b.add_state(false, 0.0, true);
        let st_cmp_su = b.add_state(false, 0.0, true);
        let st_cmp_harm = b.add_state(true, 0.0, false);

        // Roots set `@P.HARM.FRONT@` (`ev`) or `@P.HARM.BACK@` (`at`).
        b.add_arc(st0, s_ev, s_ev, st_ev, 0.0);
        b.add_arc(st_ev, f_p_front, f_p_front, st_stem, 0.0);
        b.add_arc(st0, s_at, s_at, st_at, 0.0);
        b.add_arc(st_at, f_p_back, f_p_back, st_stem, 0.0);

        // Singular path tests `@N.NUM.PL@` -> `@D.NUM.PL@` -> `@U.NUM.SG@` -> `@R.HARM@`
        // (and verifies `@U.NUM.PL@` is blocked after `@N.NUM.PL@`).
        b.add_arc(st_stem, f_n_pl, f_n_pl, st_after_n, 0.0);
        b.add_arc(st_after_n, f_d_pl, f_d_pl, st_reset, 0.0);
        b.add_arc(st_reset, f_u_sg, o_sg, st_d_check, 0.0);
        b.add_arc(st_d_check, f_r_any, 0, st_sg_ok, 0.0);
        // Blocked branch: `@U.NUM.PL@` cannot unify with `@N.NUM.PL@`.
        b.add_arc(st_after_n, f_u_pl, o_pl, st_sg_ok, 0.0);

        // Plural path requires harmony (`@R.HARM.FRONT@` for `-ler`, `@R.HARM.BACK@` for `-lar`).
        b.add_arc(st_stem, f_r_front, f_r_front, st_pl_front, 0.0);
        b.add_arc(st_pl_front, s_ler, o_pl, st_pl_done, 0.0);
        b.add_arc(st_stem, f_r_back, f_r_back, st_pl_back, 0.0);
        b.add_arc(st_pl_back, s_lar, o_pl, st_pl_done, 0.0);

        // Compound boundary `-` clears harmony via `@C.HARM@`, allowing back-vowel `su` + `-lar`
        // even after front-vowel `ev` (`ev-sular`), while `@D.HARM@` verifies `@C.HARM@` cleared it.
        let st_cleared = b.add_state(false, 0.0, true);
        let st_d_unset_ok = b.add_state(false, 0.0, true);
        b.add_arc(st_stem, s_cmp, o_cmp, st_cleared, 0.0);
        b.add_arc(st_cleared, f_c_harm, f_c_harm, st_d_unset_ok, 0.0);
        b.add_arc(
            st_d_unset_ok,
            f_d_harm_unset,
            f_d_harm_unset,
            st_cmp_su,
            0.0,
        );
        b.add_arc(st_cmp_su, s_su, s_su, st_cmp_harm, 0.0);
        b.add_arc(st_cmp_harm, f_p_back, f_p_back, st_stem, 0.0);

        let raw = b.build_bytes();
        let fst =
            Arc::new(FstRuntime::from_hfstol_bytes(&raw, &SegmenterLimits::default()).unwrap());
        assert_eq!(fst.flag_feature_count(), 2);

        // Harmonious plurals succeed; disharmonious plurals are rejected by `@R`.
        assert_eq!(
            fst.lookup_surface("evler").unwrap(),
            vec![(String::from("ev+PL"), 0)]
        );
        assert_eq!(
            fst.lookup_surface("atlar").unwrap(),
            vec![(String::from("at+PL"), 0)]
        );
        assert!(fst.lookup_surface("evlar").unwrap().is_empty());
        assert!(fst.lookup_surface("atler").unwrap().is_empty());

        // Singular path exercises `@N.NUM.PL@` + `@D.NUM.PL@` + `@U.NUM.SG@` + `@R.HARM@`
        // while blocking `@U.NUM.PL@`.
        assert_eq!(
            fst.lookup_surface("ev").unwrap(),
            vec![(String::from("ev+SG"), 0)]
        );

        // Compound reset `@C.HARM@` + `@D.HARM@` allows `ev-sular` and blocks `ev-suler`.
        assert_eq!(
            fst.lookup_surface("ev-sular").unwrap(),
            vec![(String::from("ev+CMP+su+PL"), 0)]
        );
        assert!(fst.lookup_surface("ev-suler").unwrap().is_empty());

        // Verify lock-free `Send + Sync` execution with call-local registers across 4 threads.
        let mut handles = Vec::new();
        for _ in 0..4 {
            let shared = Arc::clone(&fst);
            handles.push(thread::spawn(move || {
                for _ in 0..32 {
                    assert_eq!(
                        shared.lookup_surface("evler").unwrap(),
                        vec![(String::from("ev+PL"), 0)]
                    );
                    assert!(shared.lookup_surface("evlar").unwrap().is_empty());
                    assert_eq!(
                        shared.lookup_surface("ev-sular").unwrap(),
                        vec![(String::from("ev+CMP+su+PL"), 0)]
                    );
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn hfstol_rejects_corrupted_headers_non_finite_weights_resource_caps_and_visit_loops() {
        // Corrupted magic preamble.
        assert!(matches!(
            FstRuntime::from_hfstol_bytes(b"NOPE\0\0\0\0", &SegmenterLimits::default()),
            Err(SpacyError::Serialization {
                format: "hfstol",
                ..
            })
        ));

        // Unsupported HFST backend type (`SFST`).
        let mut bad_type = Vec::new();
        bad_type.extend_from_slice(HFSTOL_MAGIC);
        let props = b"version\x003.3\0type\0SFST\0\0";
        bad_type.extend_from_slice(&u16::try_from(props.len()).unwrap().to_le_bytes());
        bad_type.push(0);
        bad_type.extend_from_slice(props);
        bad_type.extend_from_slice(&[0_u8; 56]);
        assert!(matches!(
            FstRuntime::from_hfstol_bytes(&bad_type, &SegmenterLimits::default()),
            Err(SpacyError::Serialization {
                format: "hfstol",
                ..
            })
        ));

        // Non-finite (`NaN`) transition weight in `HFST_OLW` is rejected at load time.
        let mut bw = SyntheticHfstolBuilder::new(true);
        let s_a = bw.add_input_symbol("a");
        let st0 = bw.add_state(false, 0.0, false);
        let st1 = bw.add_state(true, 0.0, true);
        bw.add_arc(st0, s_a, s_a, st1, f32::NAN);
        let nan_bytes = bw.build_bytes();
        assert!(matches!(
            FstRuntime::from_hfstol_bytes(&nan_bytes, &SegmenterLimits::default()),
            Err(SpacyError::Serialization {
                format: "hfstol",
                ..
            })
        ));

        // Valid cyclic `.hfstol` hits `SegmenterLimits` resource, entry, and `max_visits` bounds.
        let mut cyc = SyntheticHfstolBuilder::new(false);
        let c_a = cyc.add_input_symbol("a");
        let q0 = cyc.add_state(false, 0.0, false);
        let q1 = cyc.add_state(true, 0.0, false);
        cyc.add_arc(q0, 0, 0, q0, 0.0); // epsilon self-loop
        cyc.add_arc(q0, c_a, c_a, q1, 0.0);
        let cyc_bytes = cyc.build_bytes();

        // Resource byte cap enforced.
        assert!(matches!(
            FstRuntime::from_hfstol_reader(
                cyc_bytes.as_slice(),
                &SegmenterLimits::new().with_max_resource_bytes(16),
            ),
            Err(SpacyError::InvalidInput(_))
        ));

        // Lexicon symbol/state entry cap enforced.
        assert!(matches!(
            FstRuntime::from_hfstol_bytes(
                &cyc_bytes,
                &SegmenterLimits::new().with_max_lexicon_entries(1),
            ),
            Err(SpacyError::InvalidInput(_))
        ));

        // Truncated binary buffer rejected without panicking.
        assert!(matches!(
            FstRuntime::from_hfstol_bytes(
                &cyc_bytes[..cyc_bytes.len() - 5],
                &SegmenterLimits::default(),
            ),
            Err(SpacyError::Serialization {
                format: "hfstol",
                ..
            })
        ));

        // `max_lattice_edges_per_chunk` visit bound terminates epsilon cycle deterministically.
        let bounded_fst = FstRuntime::from_hfstol_bytes(
            &cyc_bytes,
            &SegmenterLimits::new().with_max_lattice_edges_per_chunk(32),
        )
        .unwrap();
        assert_eq!(bounded_fst.max_visits(), 32);
        let visit_err = bounded_fst.lookup_surface("a").unwrap_err();
        assert!(matches!(visit_err, SpacyError::InvalidInput(_)));
        assert!(!visit_err.to_string().contains("DD:"));
    }
}
