//! Pure-Rust finite-state transducer runtime (`FstRuntime`) over immutable `Arc` tables.
//!
//! Executes bounded, deterministic weighted two-level transductions using fixed-point `i64`
//! weights so agglutinative languages can load clean-room or external FST tables at runtime
//! without C/C++ bindings or copyleft code.

use std::collections::BTreeMap;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

// DD:F-2 — Use deterministic integer weights (i64) without neural or stochastic scoring.
// DD:F-4 — Hold FST states and transitions in immutable Arc slices with bounded visit limits.
// DD:DQ-4 — Provide clean-room pure-Rust FST execution isolated from copyleft upstream libraries.

/// Epsilon symbol ID (`0`) representing a non-consuming or non-emitting FST arc.
pub const FST_EPSILON: u32 = 0;

/// Default upper bound on state-queue expansions per transduction query (`16,384`).
pub const DEFAULT_MAX_FST_VISITS: usize = 16_384;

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

/// Thread-safe, pure-Rust weighted finite-state transducer runtime.
#[derive(Debug, Clone)]
pub struct FstRuntime {
    states: Arc<[FstState]>,
    transitions: Arc<[FstTransition]>,
    symbol_to_id: Arc<BTreeMap<String, u32>>,
    id_to_symbol: Arc<[String]>,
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
            states: Arc::from([FstState {
                trans_start: 0,
                trans_len: 0,
                is_final: false,
                final_weight: 0,
            }]),
            transitions: Arc::from([]),
            symbol_to_id: Arc::new(BTreeMap::new()),
            id_to_symbol: Arc::from([String::new()]),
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
        for (idx, st) in states.iter().enumerate() {
            let start = st.trans_start as usize;
            let end = start.saturating_add(st.trans_len as usize);
            if end > num_trans {
                return Err(SpacyError::InvalidInput(format!(
                    "FST state[{idx}] transition slice ({start}..{end}) exceeds transition count {num_trans}"
                )));
            }
        }
        for (idx, tr) in transitions.iter().enumerate() {
            if (tr.target_state as usize) >= num_states {
                return Err(SpacyError::InvalidInput(format!(
                    "FST transition[{idx}] target_state {} exceeds state count {num_states}",
                    tr.target_state
                )));
            }
        }

        let mut sym_map = BTreeMap::new();
        for (idx, sym) in symbols.iter().enumerate().skip(1) {
            if sym.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "FST symbol[{idx}] must not be empty (index 0 is reserved for epsilon)"
                )));
            }
            let id = u32::try_from(idx).map_err(|_| {
                SpacyError::InvalidInput(String::from("FST symbol table exceeds u32::MAX"))
            })?;
            if sym_map.insert(sym.clone(), id).is_some() {
                return Err(SpacyError::InvalidInput(format!(
                    "duplicate FST symbol '{sym}' at index {idx}"
                )));
            }
        }

        let id_vec = if symbols.is_empty() {
            vec![String::new()]
        } else {
            symbols
        };

        Ok(Self {
            states: Arc::from(states),
            transitions: Arc::from(transitions),
            symbol_to_id: Arc::new(sym_map),
            id_to_symbol: Arc::from(id_vec),
            max_visits,
        })
    }

    /// Returns the total number of states in this FST.
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Returns the maximum number of state expansions permitted per [`Self::transduce`] call.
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

    /// Decodes a sequence of non-epsilon symbol IDs back into concatenated symbol strings.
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
            let piece = self.id_to_symbol.get(id as usize).ok_or_else(|| {
                SpacyError::UnknownVocabulary {
                    vocabulary: "fst_symbol",
                    value: id.to_string(),
                }
            })?;
            out.push_str(piece);
        }
        Ok(out)
    }

    /// Runs bounded deterministic transduction over `input_symbols`, returning accepted outputs
    /// sorted by `(total_weight ascending, output_symbols ascending)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if search expansion exceeds [`Self::max_visits`].
    pub fn transduce(&self, input_symbols: &[u32]) -> Result<Vec<FstOutput>> {
        #[derive(Clone)]
        struct SearchFrame {
            state: usize,
            input_pos: usize,
            outputs: Vec<u32>,
            weight: i64,
        }

        let mut stack = vec![SearchFrame {
            state: 0,
            input_pos: 0,
            outputs: Vec::new(),
            weight: 0,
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

            let st = self.states[frame.state];
            if frame.input_pos == input_symbols.len() && st.is_final {
                accepted.push(FstOutput {
                    output_symbols: frame.outputs.clone(),
                    total_weight: frame.weight.saturating_add(st.final_weight),
                });
            }

            let start = st.trans_start as usize;
            let end = start + st.trans_len as usize;
            for tr in self.transitions[start..end].iter().rev() {
                if tr.input_sym == FST_EPSILON {
                    let mut next_out = frame.outputs.clone();
                    if tr.output_sym != FST_EPSILON {
                        next_out.push(tr.output_sym);
                    }
                    stack.push(SearchFrame {
                        state: tr.target_state as usize,
                        input_pos: frame.input_pos,
                        outputs: next_out,
                        weight: frame.weight.saturating_add(tr.weight),
                    });
                } else if frame.input_pos < input_symbols.len()
                    && tr.input_sym == input_symbols[frame.input_pos]
                {
                    let mut next_out = frame.outputs.clone();
                    if tr.output_sym != FST_EPSILON {
                        next_out.push(tr.output_sym);
                    }
                    stack.push(SearchFrame {
                        state: tr.target_state as usize,
                        input_pos: frame.input_pos + 1,
                        outputs: next_out,
                        weight: frame.weight.saturating_add(tr.weight),
                    });
                }
            }
        }

        accepted.sort_by(|a, b| {
            a.total_weight
                .cmp(&b.total_weight)
                .then_with(|| a.output_symbols.cmp(&b.output_symbols))
        });
        Ok(accepted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn fst_runtime_transduces_affix_and_enforces_visit_limit() {
        assert_send_sync::<FstRuntime>();

        // Symbols: 0=eps, 1="ev", 2="ler", 3="+NOUN", 4="+PL"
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

        // Avoid infinite epsilon cycle by capping visits when testing cycle guard;
        // first test acyclic two-state chain cleanly:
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

        // Cyclic epsilon loop stops deterministically at max_visits.
        let cyclic = FstRuntime::new(states, transitions, symbols, 16).unwrap();
        assert!(matches!(
            cyclic.transduce(&[1, 2]),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
