//! Hindi (`hi`) Archetype A rule-pack language specification and optional non-splitting
//! morphological paradigm analyzer ([`HindiMorphOptions`], [`HindiMorphAnalyzer`]).
//!
//! [`hi_language_spec`] provides deterministic Devanagari whitespace, punctuation, danda
//! (`।`/`॥`), abbreviation, stop-word ([`HI_STOP_WORDS`]), and numeral ([`hi_like_num`]) rules
//! without binding the destructive suffix-truncating stemmer to baseline `NORM`. Optional
//! [`HindiMorphOptions`] attaches [`HindiMorphAnalyzer`] (`impl` [`MorphParadigmAnalyzer`]) to
//! restore nominal, verbal, and derivational lemmas and Universal Dependencies features while
//! preserving original word spans.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_core::Pos;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    MorphParadigmAnalyzer, MorphParadigmCandidate, RulePackLanguageSpec, RulePackSpec,
    StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::hi_lex::{
    ADJECTIVE_LEMMAS, CLOSED_CLASS_FORMS, ClosedClassEntry, FEM_II_NOUNS, FEM_OTHER_NOUNS,
    MASC_AA_NOUNS, MASC_UNMARKED_NOUNS, OBLIQUE_POSTPOSITIONS, StemClass, VERB_ROOTS,
    parse_user_stem_entry,
};
use crate::langs::a::{build_indic_infixes, build_indic_prefixes, build_indic_suffixes};
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::{IndicNormOptions, IndicScript, indic_normalize_view};

// DD:F-2 — Score Hindi paradigm readings with deterministic fixed-point i64 milli-unit priorities.
// DD:F-3 — Preserve Devanagari combining marks, word spans, and lossless UTF-8 reconstruction.
// DD:DQ-88 — Keep Archetype A Hindi free of bundled .zlib archives while supporting BoundedResourceLoader user lexicons.
// DD:DQ-89 — Provide baseline Archetype A blank("hi") tokenization alongside optional HindiMorphOptions paradigm analysis.
// DD:DQ-93 — Bind Devanagari punctuation, dandas, abbreviations, 230 stop words, and corrected Hindi like_num table.

const DEVANAGARI_WORD_CHARS: &str = "\u{0900}-\u{0963}\u{0971}-\u{097F}";
const DEVANAGARI_DIGITS: &str = "\u{0966}-\u{096F}";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("ई.", &[StaticExceptionToken::with_norm("ई.", "ईस्वी")]),
    StaticExceptionRule::new(
        "ई.पू.",
        &[StaticExceptionToken::with_norm("ई.पू.", "ईसा पूर्व")],
    ),
    StaticExceptionRule::new(
        "उ.प्र.",
        &[StaticExceptionToken::with_norm("उ.प्र.", "उत्तर प्रदेश")],
    ),
    StaticExceptionRule::new(
        "उ॰प्र॰",
        &[StaticExceptionToken::with_norm("उ॰प्र॰", "उत्तर प्रदेश")],
    ),
    StaticExceptionRule::new(
        "कि.ग्रा.",
        &[StaticExceptionToken::with_norm("कि.ग्रा.", "किलोग्राम")],
    ),
    StaticExceptionRule::new(
        "कि.मी.",
        &[StaticExceptionToken::with_norm("कि.मी.", "किलोमीटर")],
    ),
    StaticExceptionRule::new("कें.", &[StaticExceptionToken::with_norm("कें.", "केंद्रीय")]),
    StaticExceptionRule::new("क्र.", &[StaticExceptionToken::with_norm("क्र.", "क्रमांक")]),
    StaticExceptionRule::new("डा.", &[StaticExceptionToken::with_norm("डा.", "डॉक्टर")]),
    StaticExceptionRule::new("डॉ.", &[StaticExceptionToken::with_norm("डॉ.", "डॉक्टर")]),
    StaticExceptionRule::new("डॉ॰", &[StaticExceptionToken::with_norm("डॉ॰", "डॉक्टर")]),
    StaticExceptionRule::new("पं.", &[StaticExceptionToken::with_norm("पं.", "पंडित")]),
    StaticExceptionRule::new("पं॰", &[StaticExceptionToken::with_norm("पं॰", "पंडित")]),
    StaticExceptionRule::new("पृ.", &[StaticExceptionToken::with_norm("पृ.", "पृष्ठ")]),
    StaticExceptionRule::new("प्रो.", &[StaticExceptionToken::with_norm("प्रो.", "प्रोफ़ेसर")]),
    StaticExceptionRule::new("प्रो॰", &[StaticExceptionToken::with_norm("प्रो॰", "प्रोफ़ेसर")]),
    StaticExceptionRule::new(
        "म.प्र.",
        &[StaticExceptionToken::with_norm("म.प्र.", "मध्य प्रदेश")],
    ),
    StaticExceptionRule::new(
        "मि.मी.",
        &[StaticExceptionToken::with_norm("मि.मी.", "मिलीमीटर")],
    ),
    StaticExceptionRule::new(
        "मि.ली.",
        &[StaticExceptionToken::with_norm("मि.ली.", "मिलीलीटर")],
    ),
    StaticExceptionRule::new("मो.", &[StaticExceptionToken::with_norm("मो.", "मोहम्मद")]),
    StaticExceptionRule::new(
        "म॰प्र॰",
        &[StaticExceptionToken::with_norm("म॰प्र॰", "मध्य प्रदेश")],
    ),
    StaticExceptionRule::new(
        "यू.एस.",
        &[StaticExceptionToken::with_norm("यू.एस.", "यूनाइटेड स्टेट्स")],
    ),
    StaticExceptionRule::new(
        "यू.के.",
        &[StaticExceptionToken::with_norm("यू.के.", "यूनाइटेड किंगडम")],
    ),
    StaticExceptionRule::new("रु.", &[StaticExceptionToken::with_norm("रु.", "रुपये")]),
    StaticExceptionRule::new("श्री.", &[StaticExceptionToken::with_norm("श्री.", "श्रीमान")]),
    StaticExceptionRule::new(
        "श्रीमती.",
        &[StaticExceptionToken::with_norm("श्रीमती.", "श्रीमती")],
    ),
    StaticExceptionRule::new("श्री॰", &[StaticExceptionToken::with_norm("श्री॰", "श्रीमान")]),
    StaticExceptionRule::new("सं.", &[StaticExceptionToken::with_norm("सं.", "संवत")]),
    StaticExceptionRule::new(
        "से.मी.",
        &[StaticExceptionToken::with_norm("से.मी.", "सेंटीमीटर")],
    ),
    StaticExceptionRule::new("स्व.", &[StaticExceptionToken::with_norm("स्व.", "स्वर्गीय")]),
];

/// Sorted Hindi stop-word table (`230` entries adapted from `spacy/lang/hi/stop_words.py`).
pub const HI_STOP_WORDS: &[&str] = &[
    "अंदर",
    "अगर",
    "अत",
    "अदि",
    "अप",
    "अपना",
    "अपनि",
    "अपनी",
    "अपने",
    "अभि",
    "अभी",
    "आदि",
    "आप",
    "इंहिं",
    "इंहें",
    "इंहों",
    "इतयादि",
    "इत्यादि",
    "इन",
    "इनका",
    "इन्हीं",
    "इन्हें",
    "इन्हों",
    "इस",
    "इसका",
    "इसकि",
    "इसकी",
    "इसके",
    "इसमें",
    "इसि",
    "इसी",
    "इसे",
    "उंहिं",
    "उंहें",
    "उंहों",
    "उन",
    "उनका",
    "उनकि",
    "उनकी",
    "उनके",
    "उनको",
    "उन्हीं",
    "उन्हें",
    "उन्हों",
    "उस",
    "उसके",
    "उसि",
    "उसी",
    "उसे",
    "एक",
    "एवं",
    "एस",
    "एसे",
    "ऐसे",
    "ओर",
    "और",
    "कइ",
    "कई",
    "कर",
    "करता",
    "करते",
    "करना",
    "करने",
    "करें",
    "कहते",
    "कहा",
    "का",
    "काफि",
    "काफ़ी",
    "कि",
    "किंहें",
    "किंहों",
    "कितना",
    "किन्हें",
    "किन्हों",
    "किया",
    "किर",
    "किस",
    "किसि",
    "किसी",
    "किसे",
    "की",
    "कुछ",
    "कुल",
    "के",
    "को",
    "कोइ",
    "कोई",
    "कोन",
    "कोनसा",
    "कौन",
    "कौनसा",
    "गया",
    "घर",
    "जब",
    "जहाँ",
    "जहां",
    "जा",
    "जिंहें",
    "जिंहों",
    "जितना",
    "जिधर",
    "जिन",
    "जिन्हें",
    "जिन्हों",
    "जिस",
    "जिसे",
    "जीधर",
    "जेसा",
    "जेसे",
    "जैसा",
    "जैसे",
    "जो",
    "तक",
    "तब",
    "तरह",
    "तिंहें",
    "तिंहों",
    "तिन",
    "तिन्हें",
    "तिन्हों",
    "तिस",
    "तिसे",
    "तो",
    "था",
    "थि",
    "थी",
    "थे",
    "दबारा",
    "दवारा",
    "दिया",
    "दुसरा",
    "दुसरे",
    "दूसरे",
    "दो",
    "द्वारा",
    "न",
    "नहिं",
    "नहीं",
    "ना",
    "निचे",
    "निहायत",
    "नीचे",
    "ने",
    "पर",
    "पहले",
    "पुरा",
    "पूरा",
    "पे",
    "फिर",
    "बनि",
    "बनी",
    "बहि",
    "बही",
    "बहुत",
    "बाद",
    "बाला",
    "बिलकुल",
    "भि",
    "भितर",
    "भी",
    "भीतर",
    "मगर",
    "मानो",
    "मुझको",
    "मे",
    "में",
    "मेरा",
    "मैं",
    "यदि",
    "यह",
    "यहाँ",
    "यहां",
    "यहि",
    "यही",
    "या",
    "यिह",
    "ये",
    "रखें",
    "रवासा",
    "रहा",
    "रहे",
    "ऱ्वासा",
    "लिए",
    "लिये",
    "लेकिन",
    "व",
    "वगेरह",
    "वरग",
    "वर्ग",
    "वह",
    "वहाँ",
    "वहां",
    "वहिं",
    "वहीं",
    "वाले",
    "वुह",
    "वे",
    "वग़ैरह",
    "संग",
    "सकता",
    "सकते",
    "सबसे",
    "सभि",
    "सभी",
    "साथ",
    "साबुत",
    "साभ",
    "सारा",
    "से",
    "सो",
    "हि",
    "ही",
    "हुअ",
    "हुआ",
    "हुइ",
    "हुई",
    "हुए",
    "हूँ",
    "हे",
    "हें",
    "है",
    "हैं",
    "हो",
    "होता",
    "होति",
    "होती",
    "होते",
    "होना",
    "होने",
];

/// Sorted Hindi cardinal number words (`0` through `खरब`, including the separated `"उन्यासी"` and `"अस्सी"` entries).
const HI_CARDINAL_WORDS: &[&str] = &[
    "अट्ठाइस",
    "अट्ठानवे",
    "अट्ठासी",
    "अठहत्तर",
    "अठारह",
    "अठावन",
    "अड़तालीस",
    "अड़तीस",
    "अड़सठ",
    "अरब",
    "अस्सी",
    "आठ",
    "इकतालीस",
    "इकतीस",
    "इकत्तीस",
    "इकसठ",
    "इकहत्तर",
    "इकीस",
    "इक्कीस",
    "इक्यानवे",
    "इक्यावन",
    "इक्यासी",
    "उनचास",
    "उनतालीस",
    "उनतीस",
    "उनत्तीस",
    "उनसठ",
    "उनहत्तर",
    "उन्नासी",
    "उन्नीस",
    "उन्यासी",
    "एक",
    "करोड़",
    "खरब",
    "ग्यारह",
    "चउवन",
    "चवालीस",
    "चार",
    "चालीस",
    "चौंतीस",
    "चौंसठ",
    "चौदह",
    "चौबीस",
    "चौरानवे",
    "चौरासी",
    "चौवन",
    "चौहत्तर",
    "छतीस",
    "छत्तीस",
    "छप्पन",
    "छब्बीस",
    "छयालिस",
    "छह",
    "छियानवे",
    "छियासठ",
    "छियासी",
    "छिहत्तर",
    "तिरपन",
    "तिरसठ",
    "तिरानवे",
    "तिरासी",
    "तिरेपन",
    "तिरेसठ",
    "तिहत्तर",
    "तीन",
    "तीस",
    "तेइस",
    "तेरह",
    "तैंतीस",
    "तैतालीस",
    "दस",
    "दो",
    "नब्बे",
    "नवासी",
    "निन्यानवे",
    "नौ",
    "पंद्रह",
    "पचपन",
    "पचहत्तर",
    "पचानवे",
    "पचास",
    "पचासी",
    "पच्चीस",
    "पाँच",
    "पांच",
    "पैंतालीस",
    "पैंतीस",
    "पैंसठ",
    "बतीस",
    "बत्तीस",
    "बयालीस",
    "बयासी",
    "बहत्तर",
    "बाईस",
    "बानवे",
    "बारह",
    "बावन",
    "बासठ",
    "बीस",
    "लक्ष",
    "लाख",
    "शून्य",
    "सड़सठ",
    "सतहत्तर",
    "सताइस",
    "सतानवे",
    "सतावन",
    "सतासी",
    "सत्तर",
    "सत्ताइस",
    "सत्तावन",
    "सत्रह",
    "साठ",
    "सात",
    "सैंतालीस",
    "सैंतीस",
    "सोलह",
    "सौ",
    "हज़ार",
    "हजार",
];

/// Sorted Hindi irregular/Sanskritic ordinal words.
const HI_ORDINAL_WORDS: &[&str] = &[
    "आठवाँ",
    "आठवां",
    "आठवीं",
    "आठवें",
    "चतुर्थ",
    "चौथा",
    "चौथी",
    "चौथे",
    "छठा",
    "छठी",
    "छठे",
    "तीसरा",
    "तीसरी",
    "तीसरे",
    "तृतीय",
    "दसवाँ",
    "दसवां",
    "दसवीं",
    "दसवें",
    "दूसरा",
    "दूसरी",
    "दूसरे",
    "द्वितीय",
    "नौवाँ",
    "नौवां",
    "नौवीं",
    "नौवें",
    "पहला",
    "पहली",
    "पहले",
    "पाँचवाँ",
    "पाँचवीं",
    "पाँचवें",
    "पांचवाँ",
    "प्रथम",
    "सातवाँ",
    "सातवां",
    "सातवीं",
    "सातवें",
];

const fn is_hi_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0966}'..='\u{096F}')
}

fn is_hi_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_hi_digit)
}

/// Returns `true` if `text` has the lexical form of a Hindi or ASCII numeral, fraction, or ordinal.
#[must_use]
pub fn hi_like_num(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let stripped = trimmed
        .strip_prefix(['+', '-', '±', '~'])
        .unwrap_or(trimmed);
    if stripped.is_empty() {
        return false;
    }

    if let Some((num, denom)) = stripped.split_once('/') {
        return is_hi_digit_seq(num) && is_hi_digit_seq(denom);
    }

    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_hi_digit_seq(&compact) {
        return true;
    }

    let lowered = stripped.to_lowercase();
    if HI_CARDINAL_WORDS.binary_search(&lowered.as_str()).is_ok()
        || HI_ORDINAL_WORDS.binary_search(&lowered.as_str()).is_ok()
    {
        return true;
    }

    for suffix in ["वाँ", "वां", "वीं", "वें"] {
        if let Some(stem) = lowered.strip_suffix(suffix)
            && !stem.is_empty()
            && (is_hi_digit_seq(stem) || HI_CARDINAL_WORDS.binary_search(&stem).is_ok())
        {
            return true;
        }
    }

    false
}

/// Builds the declarative [`RulePackSpec`] for Hindi (`hi`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("hi");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_indic_suffixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS, "");
    spec.infixes = build_indic_infixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = HI_STOP_WORDS;
    spec.like_num = Some(hi_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Hindi (`hi`).
///
/// # Errors
///
/// Propagates [`SpacyError`] if rule-pack regular-expression or special-case validation fails.
pub fn hi_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`hi_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    hi_language_spec()
}

// ---------------------------------------------------------------------------
// Optional HindiMorphOptions and HindiMorphAnalyzer
// ---------------------------------------------------------------------------

/// Configuration options for [`HindiMorphAnalyzer`] and `BlankOptions::hindi_morph_options`.
///
/// Controls rule-based Hindi nominal, verbal, and derivational lemmatization and Universal
/// Dependencies feature annotation without splitting whitespace-delimited surface tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HindiMorphOptions {
    /// Enable nominal gender/number/case/vocative and verbal habitual/infinitive/perfective/future paradigm rules.
    pub enable_inflection: bool,
    /// Enable derivational prefix (`बे-`, `अ-`, `अन-`) and suffix (`-ता`, `-पन`, `-ई`, `-आई`, `-वाला/-वाली/-वाले`) analysis.
    pub enable_derivation: bool,
    /// Additional in-memory user stem lines (`"<lemma>"` or `"<lemma>\t<CLASS>"`).
    pub user_stems: Vec<String>,
    /// Optional external UTF-8 user stem lexicon file loaded through [`BoundedResourceLoader`].
    pub user_stem_lexicon_path: Option<PathBuf>,
    /// Resource byte and entry caps enforced when loading [`Self::user_stem_lexicon_path`].
    pub limits: SegmenterLimits,
}

impl Default for HindiMorphOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl HindiMorphOptions {
    /// Creates default [`HindiMorphOptions`] with both inflectional and derivational rules enabled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enable_inflection: true,
            enable_derivation: true,
            user_stems: Vec::new(),
            user_stem_lexicon_path: None,
            limits: SegmenterLimits::new(),
        }
    }

    /// Enables or disables inflectional nominal and verbal paradigm analysis.
    #[must_use]
    pub const fn with_enable_inflection(mut self, enable_inflection: bool) -> Self {
        self.enable_inflection = enable_inflection;
        self
    }

    /// Enables or disables derivational prefix and suffix analysis.
    #[must_use]
    pub const fn with_enable_derivation(mut self, enable_derivation: bool) -> Self {
        self.enable_derivation = enable_derivation;
        self
    }

    /// Replaces the in-memory user stem lines (`"<lemma>"` or `"<lemma>\t<NOUN|VERB|ADJ>"`).
    #[must_use]
    pub fn with_user_stems<I, S>(mut self, stems: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.user_stems = stems.into_iter().map(Into::into).collect();
        self
    }

    /// Appends a single in-memory user stem line.
    #[must_use]
    pub fn add_user_stem(mut self, stem: impl Into<String>) -> Self {
        self.user_stems.push(stem.into());
        self
    }

    /// Configures an external UTF-8 user stem lexicon file loaded via [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_user_stem_lexicon_path(mut self, path: impl AsRef<Path>) -> Self {
        self.user_stem_lexicon_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Overrides the [`SegmenterLimits`] enforced on external user stem files.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` if [`Self::user_stem_lexicon_path`] references an external filesystem path.
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.user_stem_lexicon_path.is_some()
    }
}

/// Non-splitting rule-based Hindi morphological paradigm analyzer (`impl` [`MorphParadigmAnalyzer`]).
///
/// Restores nominal (`लड़के -> लड़का`, `कहानियाँ -> कहानी`, `किताबें -> किताब`), verbal
/// (`करता -> कर`, `पढ़ने -> पढ़`, `गया -> जा`), closed-class pronoun/postposition, and derivational
/// (`सुंदरता -> सुंदर`, `बचपन -> बच्चा`, `दूधवाला -> दूध`, `बेईमान -> ईमान`) lemmas and Universal
/// Dependencies morphological features using deterministic `i64` milli-unit scoring.
#[derive(Debug, Clone)]
pub struct HindiMorphAnalyzer {
    enable_inflection: bool,
    enable_derivation: bool,
    masc_aa_nouns: Arc<BTreeSet<Box<str>>>,
    fem_ii_nouns: Arc<BTreeSet<Box<str>>>,
    fem_other_nouns: Arc<BTreeSet<Box<str>>>,
    masc_unmarked_nouns: Arc<BTreeSet<Box<str>>>,
    adjectives: Arc<BTreeSet<Box<str>>>,
    verb_roots: Arc<BTreeSet<Box<str>>>,
    user_stems: Arc<BTreeMap<Box<str>, StemClass>>,
}

impl Default for HindiMorphAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl HindiMorphAnalyzer {
    /// Constructs a [`HindiMorphAnalyzer`] with default [`HindiMorphOptions`] and built-in paradigm tables.
    #[must_use]
    pub fn new() -> Self {
        Self::build_from_parsed(true, true, BTreeMap::new())
    }

    /// Constructs a [`HindiMorphAnalyzer`] from explicit [`HindiMorphOptions`], loading any
    /// configured external user stem file through [`BoundedResourceLoader`].
    ///
    /// # Errors
    ///
    /// - Returns [`SpacyError::Io`] if [`HindiMorphOptions::user_stem_lexicon_path`] cannot be opened.
    /// - Returns [`SpacyError::InvalidInput`] if an in-memory or external user stem line is
    ///   malformed or violates [`HindiMorphOptions::limits`] byte or entry caps.
    pub fn with_options(options: HindiMorphOptions) -> Result<Self> {
        let mut user_map: BTreeMap<Box<str>, StemClass> = BTreeMap::new();

        if options.user_stems.len() > options.limits.max_lexicon_entries {
            return Err(SpacyError::InvalidInput(format!(
                "HindiMorphOptions::user_stems count ({}) exceeds max_lexicon_entries ({})",
                options.user_stems.len(),
                options.limits.max_lexicon_entries
            )));
        }

        for (idx, raw) in options.user_stems.iter().enumerate() {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let (stem, class) = parse_user_stem_entry(trimmed).ok_or_else(|| {
                SpacyError::InvalidInput(format!(
                    "invalid HindiMorphOptions user_stems[{idx}] entry '{trimmed}'"
                ))
            })?;
            let norm_stem = normalize_hi_lookup(&stem);
            user_map.insert(norm_stem.into_boxed_str(), class);
        }

        if let Some(ref path) = options.user_stem_lexicon_path {
            let loader = BoundedResourceLoader::new(options.limits);
            let lines = loader.read_lines_from_file(path)?;
            if user_map.len().saturating_add(lines.len()) > options.limits.max_lexicon_entries {
                return Err(SpacyError::InvalidInput(format!(
                    "combined Hindi user stem count exceeds max_lexicon_entries ({})",
                    options.limits.max_lexicon_entries
                )));
            }
            for (line_idx, line) in lines.iter().enumerate() {
                let (stem, class) = parse_user_stem_entry(line).ok_or_else(|| {
                    SpacyError::InvalidInput(format!(
                        "invalid Hindi user stem entry at '{}' non-comment line {}: '{}'",
                        path.display(),
                        line_idx + 1,
                        line
                    ))
                })?;
                let norm_stem = normalize_hi_lookup(&stem);
                user_map.insert(norm_stem.into_boxed_str(), class);
            }
        }

        Ok(Self::build_from_parsed(
            options.enable_inflection,
            options.enable_derivation,
            user_map,
        ))
    }

    fn build_from_parsed(
        enable_inflection: bool,
        enable_derivation: bool,
        user_map: BTreeMap<Box<str>, StemClass>,
    ) -> Self {
        let mut masc_aa: BTreeSet<Box<str>> = MASC_AA_NOUNS
            .iter()
            .map(|s| normalize_hi_lookup(s).into_boxed_str())
            .collect();
        let mut fem_ii: BTreeSet<Box<str>> = FEM_II_NOUNS
            .iter()
            .map(|s| normalize_hi_lookup(s).into_boxed_str())
            .collect();
        let mut fem_other: BTreeSet<Box<str>> = FEM_OTHER_NOUNS
            .iter()
            .map(|s| normalize_hi_lookup(s).into_boxed_str())
            .collect();
        let mut masc_unmarked: BTreeSet<Box<str>> = MASC_UNMARKED_NOUNS
            .iter()
            .map(|s| normalize_hi_lookup(s).into_boxed_str())
            .collect();
        let mut adjs: BTreeSet<Box<str>> = ADJECTIVE_LEMMAS
            .iter()
            .map(|s| normalize_hi_lookup(s).into_boxed_str())
            .collect();
        let mut verbs: BTreeSet<Box<str>> = VERB_ROOTS
            .iter()
            .map(|s| normalize_hi_lookup(s).into_boxed_str())
            .collect();

        for (stem, class) in &user_map {
            match class {
                StemClass::MascAaNoun => {
                    masc_aa.insert(stem.clone());
                }
                StemClass::FemIiNoun => {
                    fem_ii.insert(stem.clone());
                }
                StemClass::FemNoun => {
                    fem_other.insert(stem.clone());
                }
                StemClass::MascUnmarkedNoun => {
                    masc_unmarked.insert(stem.clone());
                }
                StemClass::Adjective => {
                    adjs.insert(stem.clone());
                }
                StemClass::VerbRoot => {
                    verbs.insert(stem.clone());
                }
            }
        }

        Self {
            enable_inflection,
            enable_derivation,
            masc_aa_nouns: Arc::new(masc_aa),
            fem_ii_nouns: Arc::new(fem_ii),
            fem_other_nouns: Arc::new(fem_other),
            masc_unmarked_nouns: Arc::new(masc_unmarked),
            adjectives: Arc::new(adjs),
            verb_roots: Arc::new(verbs),
            user_stems: Arc::new(user_map),
        }
    }

    fn is_user_stem(&self, lemma: &str) -> bool {
        self.user_stems.contains_key(lemma)
    }

    fn is_known_nominal_or_adj(&self, lemma: &str) -> bool {
        self.masc_aa_nouns.contains(lemma)
            || self.fem_ii_nouns.contains(lemma)
            || self.fem_other_nouns.contains(lemma)
            || self.masc_unmarked_nouns.contains(lemma)
            || self.adjectives.contains(lemma)
    }

    fn is_known_verb_root(&self, root: &str) -> bool {
        self.verb_roots.contains(root)
    }

    fn analyze_closed_class(&self, norm: &str, out: &mut Vec<MorphParadigmCandidate>) {
        if let Ok(mut idx) = CLOSED_CLASS_FORMS.binary_search_by_key(&norm, |e| e.surface) {
            while idx > 0 && CLOSED_CLASS_FORMS[idx - 1].surface == norm {
                idx -= 1;
            }
            while idx < CLOSED_CLASS_FORMS.len() && CLOSED_CLASS_FORMS[idx].surface == norm {
                out.push(closed_entry_to_candidate(&CLOSED_CLASS_FORMS[idx]));
                idx += 1;
            }
        }
    }

    fn analyze_direct_lexicon(&self, norm: &str, out: &mut Vec<MorphParadigmCandidate>) {
        let user_bonus = if self.is_user_stem(norm) { 90 } else { 0 };
        if let Some(&u_class) = self.user_stems.get(norm) {
            let mut cand = MorphParadigmCandidate::new(
                norm,
                Some(u_class.upos()),
                960 + user_bonus,
                "hi:user_lexicon",
            );
            match u_class {
                StemClass::MascAaNoun | StemClass::MascUnmarkedNoun => {
                    cand = cand
                        .with_feat("Case", "Nom")
                        .with_feat("Gender", "Masc")
                        .with_feat("Number", "Sing");
                }
                StemClass::FemIiNoun | StemClass::FemNoun => {
                    cand = cand
                        .with_feat("Case", "Nom")
                        .with_feat("Gender", "Fem")
                        .with_feat("Number", "Sing");
                }
                StemClass::Adjective | StemClass::VerbRoot => {}
            }
            out.push(cand);
        }

        if self.masc_aa_nouns.contains(norm) && !self.is_user_stem(norm) {
            out.push(
                MorphParadigmCandidate::new(norm, Some(Pos::Noun), 950, "hi:noun_masc_aa_nom")
                    .with_feat("Case", "Nom")
                    .with_feat("Gender", "Masc")
                    .with_feat("Number", "Sing"),
            );
        }
        if self.fem_ii_nouns.contains(norm) && !self.is_user_stem(norm) {
            out.push(
                MorphParadigmCandidate::new(norm, Some(Pos::Noun), 950, "hi:noun_fem_ii_nom")
                    .with_feat("Case", "Nom")
                    .with_feat("Gender", "Fem")
                    .with_feat("Number", "Sing"),
            );
        }
        if self.fem_other_nouns.contains(norm) && !self.is_user_stem(norm) {
            out.push(
                MorphParadigmCandidate::new(norm, Some(Pos::Noun), 945, "hi:noun_fem_nom")
                    .with_feat("Case", "Nom")
                    .with_feat("Gender", "Fem")
                    .with_feat("Number", "Sing"),
            );
        }
        if self.masc_unmarked_nouns.contains(norm) && !self.is_user_stem(norm) {
            out.push(
                MorphParadigmCandidate::new(norm, Some(Pos::Noun), 945, "hi:noun_masc_nom")
                    .with_feat("Case", "Nom")
                    .with_feat("Gender", "Masc")
                    .with_feat("Number", "Sing"),
            );
        }
        if self.adjectives.contains(norm) && !self.is_user_stem(norm) {
            out.push(MorphParadigmCandidate::new(
                norm,
                Some(Pos::Adj),
                935,
                "hi:adj_base",
            ));
        }
        if self.verb_roots.contains(norm) && !self.is_user_stem(norm) {
            out.push(
                MorphParadigmCandidate::new(norm, Some(Pos::Verb), 910, "hi:verb_root")
                    .with_feat("Mood", "Imp")
                    .with_feat("Number", "Sing")
                    .with_feat("Person", "2"),
            );
        }
    }

    fn analyze_inflection(
        &self,
        norm: &str,
        followed_by_postp: bool,
        out: &mut Vec<MorphParadigmCandidate>,
    ) {
        // 1. Feminine -ई nouns: -इयाँ / -ियां (Nom Plur) and -इयों (Acc Plur) -> stem + ई.
        for (suf, case_val, tag) in [
            (
                "\u{093F}\u{092F}\u{093E}\u{0901}",
                "Nom",
                "hi:noun_fem_ii_pl",
            ),
            (
                "\u{093F}\u{092F}\u{093E}\u{0902}",
                "Nom",
                "hi:noun_fem_ii_pl",
            ),
            (
                "\u{093F}\u{092F}\u{094B}\u{0902}",
                "Acc",
                "hi:noun_fem_ii_obl_pl",
            ),
        ] {
            if let Some(base) = norm.strip_suffix(suf)
                && has_devanagari_letter(base)
            {
                let lemma = format!("{base}\u{0940}");
                let score = if self.fem_ii_nouns.contains(lemma.as_str()) {
                    990 + self.user_bonus(&lemma)
                } else {
                    925
                };
                out.push(
                    MorphParadigmCandidate::new(lemma, Some(Pos::Noun), score, tag)
                        .with_feat("Case", case_val)
                        .with_feat("Gender", "Fem")
                        .with_feat("Number", "Plur"),
                );
            }
        }

        // 2. Feminine -आएँ / -ाएं / -ाओं -> stem + ा.
        for (suf, case_val, tag) in [
            ("\u{093E}\u{090F}\u{0901}", "Nom", "hi:noun_fem_aa_pl"),
            ("\u{093E}\u{090F}\u{0902}", "Nom", "hi:noun_fem_aa_pl"),
            ("\u{093E}\u{0913}\u{0902}", "Acc", "hi:noun_fem_aa_obl_pl"),
        ] {
            if let Some(base) = norm.strip_suffix(suf)
                && has_devanagari_letter(base)
            {
                let lemma = format!("{base}\u{093E}");
                let score = if self.fem_other_nouns.contains(lemma.as_str()) {
                    980 + self.user_bonus(&lemma)
                } else {
                    900
                };
                out.push(
                    MorphParadigmCandidate::new(lemma, Some(Pos::Noun), score, tag)
                        .with_feat("Case", case_val)
                        .with_feat("Gender", "Fem")
                        .with_feat("Number", "Plur"),
                );
            }
        }

        // 3. Feminine consonant-final plural -ें (किताबें -> किताब, कारें -> कार).
        if let Some(stem) = norm.strip_suffix("\u{0947}\u{0902}")
            && stem.chars().count() >= 2
            && has_devanagari_letter(stem)
        {
            let score = if self.fem_other_nouns.contains(stem) {
                985 + self.user_bonus(stem)
            } else {
                895
            };
            out.push(
                MorphParadigmCandidate::new(stem, Some(Pos::Noun), score, "hi:noun_fem_cons_pl")
                    .with_feat("Case", "Nom")
                    .with_feat("Gender", "Fem")
                    .with_feat("Number", "Plur"),
            );
        }

        // 4. Oblique plural -ों and vocative plural -ो:
        for (suf, case_val, tag) in [
            ("\u{094B}\u{0902}", "Acc", "hi:noun_obl_pl"),
            ("\u{094B}", "Voc", "hi:noun_voc_pl"),
        ] {
            if let Some(base) = norm.strip_suffix(suf)
                && base.chars().count() >= 2
                && has_devanagari_letter(base)
            {
                let aa_lemma = format!("{base}\u{093E}");
                if self.masc_aa_nouns.contains(aa_lemma.as_str()) {
                    let score = 985 + self.user_bonus(&aa_lemma);
                    out.push(
                        MorphParadigmCandidate::new(aa_lemma, Some(Pos::Noun), score, tag)
                            .with_feat("Case", case_val)
                            .with_feat("Gender", "Masc")
                            .with_feat("Number", "Plur"),
                    );
                } else if case_val == "Acc" || self.is_known_nominal_or_adj(base) {
                    let gender = if self.fem_other_nouns.contains(base) {
                        Some("Fem")
                    } else if self.masc_unmarked_nouns.contains(base) {
                        Some("Masc")
                    } else {
                        None
                    };
                    let score = if self.is_known_nominal_or_adj(base) {
                        975 + self.user_bonus(base)
                    } else {
                        890
                    };
                    let mut cand = MorphParadigmCandidate::new(base, Some(Pos::Noun), score, tag)
                        .with_feat("Case", case_val)
                        .with_feat("Number", "Plur");
                    if let Some(g) = gender {
                        cand = cand.with_feat("Gender", g);
                    }
                    out.push(cand);
                }
            }
        }

        // 5. Masculine -आ nouns/adjectives inflected to -ए (लड़के -> लड़का, छोटे -> छोटा):
        if let Some(base) = norm.strip_suffix('\u{0947}')
            && base.chars().count() >= 2
            && has_devanagari_letter(base)
        {
            let aa_lemma = format!("{base}\u{093E}");
            if self.masc_aa_nouns.contains(aa_lemma.as_str()) {
                let bonus = self.user_bonus(&aa_lemma);
                let (primary_case, primary_num, secondary_case, secondary_num) =
                    if followed_by_postp {
                        ("Acc", "Sing", "Nom", "Plur")
                    } else {
                        ("Nom", "Plur", "Acc", "Sing")
                    };
                out.push(
                    MorphParadigmCandidate::new(
                        aa_lemma.clone(),
                        Some(Pos::Noun),
                        985 + bonus,
                        "hi:noun_masc_aa_infl",
                    )
                    .with_feat("Case", primary_case)
                    .with_feat("Gender", "Masc")
                    .with_feat("Number", primary_num),
                );
                out.push(
                    MorphParadigmCandidate::new(
                        aa_lemma,
                        Some(Pos::Noun),
                        940 + bonus,
                        "hi:noun_masc_aa_infl",
                    )
                    .with_feat("Case", secondary_case)
                    .with_feat("Gender", "Masc")
                    .with_feat("Number", secondary_num),
                );
            } else if self.adjectives.contains(aa_lemma.as_str()) {
                out.push(
                    MorphParadigmCandidate::new(
                        aa_lemma,
                        Some(Pos::Adj),
                        960 + self.user_bonus(&format!("{base}\u{093E}")),
                        "hi:adj_masc_infl",
                    )
                    .with_feat("Gender", "Masc"),
                );
            }
        }

        // 6. Masculine -आ adjectives inflected to feminine -ई (छोटी -> छोटा, अच्छी -> अच्छा):
        if let Some(base) = norm.strip_suffix('\u{0940}')
            && base.chars().count() >= 2
        {
            let aa_lemma = format!("{base}\u{093E}");
            if self.adjectives.contains(aa_lemma.as_str()) {
                out.push(
                    MorphParadigmCandidate::new(aa_lemma, Some(Pos::Adj), 955, "hi:adj_fem_infl")
                        .with_feat("Gender", "Fem"),
                );
            }
        }

        // 7. Verbal inflectional paradigms:
        self.analyze_verb_inflections(norm, out);
    }

    fn analyze_verb_inflections(&self, norm: &str, out: &mut Vec<MorphParadigmCandidate>) {
        // Habitual participles (-ता, -ती, -ते, -तीं): करता -> कर, चलती -> चल.
        for (suf, gender, num) in [
            ("\u{0924}\u{0940}\u{0902}", "Fem", "Plur"),
            ("\u{0924}\u{093E}", "Masc", "Sing"),
            ("\u{0924}\u{0940}", "Fem", "Sing"),
            ("\u{0924}\u{0947}", "Masc", "Plur"),
        ] {
            if let Some(root) = norm.strip_suffix(suf)
                && has_devanagari_letter(root)
            {
                let known = self.is_known_verb_root(root);
                if known || root.chars().count() >= 2 {
                    let score = if known {
                        985 + self.user_bonus(root)
                    } else {
                        870
                    };
                    out.push(
                        MorphParadigmCandidate::new(root, Some(Pos::Verb), score, "hi:verb_hab")
                            .with_feat("Aspect", "Imp")
                            .with_feat("Gender", gender)
                            .with_feat("Number", num)
                            .with_feat("VerbForm", "Part"),
                    );
                }
            }
        }

        // Infinitives / gerunds (-ना, -ने, -नी): करना/करने -> कर, पढ़ने -> पढ़.
        for (suf, case_val, gender) in [
            ("\u{0928}\u{093E}", "Nom", Some("Masc")),
            ("\u{0928}\u{0947}", "Acc", None),
            ("\u{0928}\u{0940}", "Nom", Some("Fem")),
        ] {
            if let Some(root) = norm.strip_suffix(suf)
                && has_devanagari_letter(root)
                && (self.is_known_verb_root(root) || root.chars().count() >= 2)
            {
                let known = self.is_known_verb_root(root);
                let score = if known {
                    975 + self.user_bonus(root)
                } else {
                    855
                };
                let mut cand =
                    MorphParadigmCandidate::new(root, Some(Pos::Verb), score, "hi:verb_inf")
                        .with_feat("Case", case_val)
                        .with_feat("VerbForm", "Inf");
                if let Some(g) = gender {
                    cand = cand.with_feat("Gender", g);
                }
                out.push(cand);
            }
        }

        // Future finite endings: करेगा -> कर, पढ़ेंगे -> पढ़, जाऊँगा -> जा.
        for (suf, person, num, gender) in [
            ("\u{090A}\u{0901}\u{0917}\u{093E}", "1", "Sing", "Masc"),
            ("\u{090A}\u{0902}\u{0917}\u{093E}", "1", "Sing", "Masc"),
            ("\u{090A}\u{0901}\u{0917}\u{0940}", "1", "Sing", "Fem"),
            ("\u{090A}\u{0902}\u{0917}\u{0940}", "1", "Sing", "Fem"),
            ("\u{0942}\u{0901}\u{0917}\u{093E}", "1", "Sing", "Masc"),
            ("\u{0942}\u{0902}\u{0917}\u{093E}", "1", "Sing", "Masc"),
            ("\u{0942}\u{0901}\u{0917}\u{0940}", "1", "Sing", "Fem"),
            ("\u{0942}\u{0902}\u{0917}\u{0940}", "1", "Sing", "Fem"),
            ("\u{090F}\u{0901}\u{0917}\u{0947}", "3", "Plur", "Masc"),
            ("\u{090F}\u{0902}\u{0917}\u{0947}", "3", "Plur", "Masc"),
            ("\u{0947}\u{0901}\u{0917}\u{0947}", "3", "Plur", "Masc"),
            ("\u{0947}\u{0902}\u{0917}\u{0947}", "3", "Plur", "Masc"),
            ("\u{090F}\u{0901}\u{0917}\u{0940}", "3", "Plur", "Fem"),
            ("\u{090F}\u{0902}\u{0917}\u{0940}", "3", "Plur", "Fem"),
            ("\u{0947}\u{0901}\u{0917}\u{0940}", "3", "Plur", "Fem"),
            ("\u{0947}\u{0902}\u{0917}\u{0940}", "3", "Plur", "Fem"),
            ("\u{094B}\u{0917}\u{0947}", "2", "Plur", "Masc"),
            ("\u{094B}\u{0917}\u{0940}", "2", "Plur", "Fem"),
            ("\u{090F}\u{0917}\u{093E}", "3", "Sing", "Masc"),
            ("\u{0947}\u{0917}\u{093E}", "3", "Sing", "Masc"),
            ("\u{090F}\u{0917}\u{0940}", "3", "Sing", "Fem"),
            ("\u{0947}\u{0917}\u{0940}", "3", "Sing", "Fem"),
        ] {
            if let Some(root) = norm.strip_suffix(suf)
                && has_devanagari_letter(root)
                && (self.is_known_verb_root(root) || root.chars().count() >= 2)
            {
                let score = if self.is_known_verb_root(root) {
                    980 + self.user_bonus(root)
                } else {
                    880
                };
                out.push(
                    MorphParadigmCandidate::new(root, Some(Pos::Verb), score, "hi:verb_fut")
                        .with_feat("Gender", gender)
                        .with_feat("Mood", "Ind")
                        .with_feat("Number", num)
                        .with_feat("Person", person)
                        .with_feat("Tense", "Fut")
                        .with_feat("VerbForm", "Fin"),
                );
            }
        }

        // Conjunctive participle (-कर) and polite imperative (-इए / -इये):
        if let Some(root) = norm.strip_suffix("कर")
            && !root.is_empty()
            && has_devanagari_letter(root)
            && (self.is_known_verb_root(root) || root.chars().count() >= 2)
        {
            let score = if self.is_known_verb_root(root) {
                975 + self.user_bonus(root)
            } else {
                860
            };
            out.push(
                MorphParadigmCandidate::new(root, Some(Pos::Verb), score, "hi:verb_conv")
                    .with_feat("VerbForm", "Conv"),
            );
        }

        for imp_suf in [
            "\u{093F}\u{090F}",
            "\u{093F}\u{092F}\u{0947}",
            "\u{0907}\u{090F}",
        ] {
            if let Some(root) = norm.strip_suffix(imp_suf)
                && has_devanagari_letter(root)
                && (self.is_known_verb_root(root) || root.chars().count() >= 2)
            {
                let score = if self.is_known_verb_root(root) {
                    975 + self.user_bonus(root)
                } else {
                    865
                };
                out.push(
                    MorphParadigmCandidate::new(root, Some(Pos::Verb), score, "hi:verb_imp_hon")
                        .with_feat("Mood", "Imp")
                        .with_feat("Person", "2")
                        .with_feat("Polite", "Form")
                        .with_feat("VerbForm", "Fin"),
                );
            }
        }

        // Regular perfective participles on verified verb roots (चला -> चल, पढ़ा -> पढ़, आया -> आ):
        for (suf, gender, num) in [
            ("या", "Masc", "Sing"),
            ("यी", "Fem", "Sing"),
            ("ये", "Masc", "Plur"),
            ("\u{093E}", "Masc", "Sing"),
            ("\u{0940}\u{0902}", "Fem", "Plur"),
            ("\u{0940}", "Fem", "Sing"),
            ("\u{0947}", "Masc", "Plur"),
        ] {
            if let Some(root) = norm.strip_suffix(suf)
                && self.is_known_verb_root(root)
            {
                out.push(
                    MorphParadigmCandidate::new(
                        root,
                        Some(Pos::Verb),
                        960 + self.user_bonus(root),
                        "hi:verb_perf",
                    )
                    .with_feat("Aspect", "Perf")
                    .with_feat("Gender", gender)
                    .with_feat("Number", num)
                    .with_feat("VerbForm", "Part"),
                );
            }
        }
    }

    fn analyze_derivation(&self, norm: &str, out: &mut Vec<MorphParadigmCandidate>) {
        // 1. Agentive / attributive -वाला / -वाली / -वाले / -वालों:
        for (suf, gender, num, case_val) in [
            ("वालों", None, "Plur", "Acc"),
            ("वाला", Some("Masc"), "Sing", "Nom"),
            ("वाली", Some("Fem"), "Sing", "Nom"),
            ("वाले", Some("Masc"), "Plur", "Nom"),
        ] {
            if let Some(base) = norm.strip_suffix(suf)
                && base.chars().count() >= 2
                && has_devanagari_letter(base)
            {
                let resolved_base = if let Some(v_root) = base.strip_suffix("\u{0928}\u{0947}")
                    && self.is_known_verb_root(v_root)
                {
                    String::from(v_root)
                } else {
                    String::from(base)
                };
                let known = self.is_known_nominal_or_adj(&resolved_base)
                    || self.is_known_verb_root(&resolved_base);
                let score = if known {
                    970 + self.user_bonus(&resolved_base)
                } else {
                    885
                };
                let mut cand = MorphParadigmCandidate::new(
                    resolved_base,
                    Some(Pos::Noun),
                    score,
                    "hi:deriv_vala",
                )
                .with_feat("Case", case_val)
                .with_feat("Derivation", "Agent")
                .with_feat("Number", num);
                if let Some(g) = gender {
                    cand = cand.with_feat("Gender", g);
                }
                out.push(cand);
            }
        }

        // 2. Abstract noun suffix -ता (सुंदरता -> सुंदर, समानता -> समान, मानवता -> मानव):
        if let Some(base) = norm.strip_suffix("ता")
            && base.chars().count() >= 2
            && has_devanagari_letter(base)
            && (self.adjectives.contains(base) || self.masc_unmarked_nouns.contains(base))
        {
            out.push(
                MorphParadigmCandidate::new(
                    base,
                    Some(Pos::Noun),
                    975 + self.user_bonus(base),
                    "hi:deriv_abstract_ta",
                )
                .with_feat("Derivation", "Abstract")
                .with_feat("Gender", "Fem")
                .with_feat("Number", "Sing"),
            );
        }

        // 3. Abstract noun suffix -पन (बचपन -> बच्चा, अकेलापन -> अकेला, पागलपन -> पागल):
        if let Some(base) = norm.strip_suffix("पन")
            && base.chars().count() >= 2
            && has_devanagari_letter(base)
        {
            let lemma = if base == "बच" || base == "बच्च" {
                String::from("बच्चा")
            } else if base == "लड़क" {
                String::from("लड़का")
            } else {
                String::from(base)
            };
            let known = self.is_known_nominal_or_adj(&lemma);
            let score = if known {
                975 + self.user_bonus(&lemma)
            } else {
                880
            };
            out.push(
                MorphParadigmCandidate::new(lemma, Some(Pos::Noun), score, "hi:deriv_abstract_pan")
                    .with_feat("Derivation", "Abstract")
                    .with_feat("Gender", "Masc")
                    .with_feat("Number", "Sing"),
            );
        }

        // 4. Verbal/adjectival action/abstract noun -आई (पढ़ाई -> पढ़, लिखाई -> लिख, सच्चाई -> सच्चा):
        if let Some(base) = norm.strip_suffix("\u{093E}\u{0908}")
            && base.chars().count() >= 1
            && has_devanagari_letter(base)
        {
            let aa_adj = format!("{base}\u{093E}");
            if self.is_known_verb_root(base) {
                out.push(
                    MorphParadigmCandidate::new(
                        base,
                        Some(Pos::Noun),
                        975 + self.user_bonus(base),
                        "hi:deriv_verbal_aai",
                    )
                    .with_feat("Derivation", "Abstract")
                    .with_feat("Gender", "Fem")
                    .with_feat("Number", "Sing"),
                );
            } else if self.adjectives.contains(aa_adj.as_str()) {
                out.push(
                    MorphParadigmCandidate::new(aa_adj, Some(Pos::Noun), 970, "hi:deriv_adj_aai")
                        .with_feat("Derivation", "Abstract")
                        .with_feat("Gender", "Fem")
                        .with_feat("Number", "Sing"),
                );
            }
        }

        // 5. Adjectival/nominal abstract suffix -ई (खुशी -> खुश, दोस्ती -> दोस्त, गरीबी -> गरीब):
        if let Some(base) = norm.strip_suffix('\u{0940}')
            && base.chars().count() >= 2
            && (self.adjectives.contains(base) || self.masc_unmarked_nouns.contains(base))
        {
            out.push(
                MorphParadigmCandidate::new(
                    base,
                    Some(Pos::Noun),
                    965 + self.user_bonus(base),
                    "hi:deriv_abstract_ii",
                )
                .with_feat("Derivation", "Abstract")
                .with_feat("Gender", "Fem")
                .with_feat("Number", "Sing"),
            );
        }

        // 6. Negative / privative prefixes बे-, अन-, अ-:
        for (pref, tag) in [
            ("बे", "hi:deriv_pref_be"),
            ("अन", "hi:deriv_pref_an"),
            ("अ", "hi:deriv_pref_a"),
        ] {
            if let Some(base) = norm.strip_prefix(pref)
                && base.chars().count() >= 2
                && has_devanagari_letter(base)
            {
                let base_known =
                    self.is_known_nominal_or_adj(base) || self.is_known_verb_root(base);
                // Require lexicon verification for single-character `अ-` to prevent over-stripping words like `अपना`/`अगर`.
                if base_known || (pref != "अ" && base.chars().count() >= 3) {
                    let score = if base_known {
                        965 + self.user_bonus(base)
                    } else {
                        860
                    };
                    out.push(
                        MorphParadigmCandidate::new(base, Some(Pos::Adj), score, tag)
                            .with_feat("Polarity", "Neg"),
                    );
                }
            }
        }
    }

    fn user_bonus(&self, lemma: &str) -> i64 {
        if self.is_user_stem(lemma) { 80 } else { 0 }
    }
}

impl MorphParadigmAnalyzer for HindiMorphAnalyzer {
    fn lang_code(&self) -> &'static str {
        "hi"
    }

    fn analyze_token(
        &self,
        surface: &str,
        _left_context: Option<&str>,
        right_context: Option<&str>,
    ) -> Result<Vec<MorphParadigmCandidate>> {
        if surface.is_empty() || !has_devanagari_letter(surface) {
            return Ok(Vec::new());
        }

        let norm = normalize_hi_lookup(surface);
        let followed_by_postp = right_context.is_some_and(|rc| {
            let rc_norm = normalize_hi_lookup(rc);
            OBLIQUE_POSTPOSITIONS
                .binary_search(&rc_norm.as_str())
                .is_ok()
        });

        let mut raw_candidates = Vec::new();
        if self.enable_inflection {
            self.analyze_closed_class(&norm, &mut raw_candidates);
        }
        self.analyze_direct_lexicon(&norm, &mut raw_candidates);
        if self.enable_inflection {
            self.analyze_inflection(&norm, followed_by_postp, &mut raw_candidates);
        }
        if self.enable_derivation {
            self.analyze_derivation(&norm, &mut raw_candidates);
        }

        if raw_candidates.is_empty() {
            raw_candidates.push(MorphParadigmCandidate::new(
                norm,
                None,
                700,
                "hi:identity_fallback",
            ));
        }

        // Deduplicate identical `(lemma, upos, feats)` readings while keeping the highest score.
        type CandidateKey = (Box<str>, Option<Pos>, BTreeMap<Box<str>, Box<str>>);
        let mut dedup: BTreeMap<CandidateKey, (i64, &'static str)> = BTreeMap::new();
        for cand in raw_candidates {
            let key = (cand.lemma, cand.upos, cand.feats);
            match dedup.get_mut(&key) {
                Some(slot) => {
                    if cand.score_milli > slot.0
                        || (cand.score_milli == slot.0 && cand.rule_tag < slot.1)
                    {
                        *slot = (cand.score_milli, cand.rule_tag);
                    }
                }
                None => {
                    dedup.insert(key, (cand.score_milli, cand.rule_tag));
                }
            }
        }

        let mut out = Vec::with_capacity(dedup.len());
        for ((lemma, upos, feats), (score_milli, rule_tag)) in dedup {
            let mut cand = MorphParadigmCandidate::new(lemma, upos, score_milli, rule_tag);
            cand.feats = feats;
            out.push(cand);
        }
        Ok(out)
    }
}

fn closed_entry_to_candidate(entry: &ClosedClassEntry) -> MorphParadigmCandidate {
    let mut cand = MorphParadigmCandidate::new(
        entry.lemma,
        Some(entry.upos),
        entry.score_milli,
        entry.rule_tag,
    );
    for &(k, v) in entry.feats {
        cand = cand.with_feat(k, v);
    }
    cand
}

fn normalize_hi_lookup(text: &str) -> String {
    let view = indic_normalize_view(text, IndicScript::Devanagari, &IndicNormOptions::new());
    String::from(view.as_str())
}

fn has_devanagari_letter(text: &str) -> bool {
    text.chars()
        .any(|c| matches!(c, '\u{0904}'..='\u{0939}' | '\u{0958}'..='\u{0961}' | '\u{0972}'..='\u{097F}'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hindi_tables_are_sorted_and_baseline_norm_preserves_function_words() {
        assert_eq!(HI_STOP_WORDS.len(), 230);
        for pair in HI_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted HI_STOP_WORDS: {:?}", pair);
        }
        for pair in HI_CARDINAL_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted HI_CARDINAL_WORDS: {:?}", pair);
        }
        for pair in HI_ORDINAL_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted HI_ORDINAL_WORDS: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(
                pair[0].surface < pair[1].surface,
                "unsorted EXCEPTIONS: {} vs {}",
                pair[0].surface,
                pair[1].surface
            );
        }
        for pair in CLOSED_CLASS_FORMS.windows(2) {
            assert!(
                pair[0].surface <= pair[1].surface,
                "unsorted CLOSED_CLASS_FORMS: {} vs {}",
                pair[0].surface,
                pair[1].surface
            );
        }
        for pair in OBLIQUE_POSTPOSITIONS.windows(2) {
            assert!(pair[0] < pair[1]);
        }

        // Verify "उन्यासी" and "अस्सी" are both distinct valid numerals!
        assert!(hi_like_num("उन्यासी"));
        assert!(hi_like_num("अस्सी"));
        assert!(hi_like_num("१९८७"));
        assert!(hi_like_num("१२,२६७"));
        assert!(hi_like_num("५/१०"));
        assert!(hi_like_num("निन्यानवेवाँ"));
        assert!(!hi_like_num("कहानी"));

        let spec = hi_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();
        let doc = tok
            .tokenize("डॉ. शर्मा और उ॰प्र॰ के १० छात्र यू.के. गए। हुए.")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "डॉ.",
                "शर्मा",
                "और",
                "उ॰प्र॰",
                "के",
                "१०",
                "छात्र",
                "यू.के.",
                "गए",
                "।",
                "हुए",
                "."
            ]
        );
        // Baseline NORM preserves postpositions/verbs without destructive suffix truncation, while expanding abbreviations.
        assert_eq!(doc.get(0).unwrap().norm_().unwrap().as_ref(), "डॉक्टर");
        assert_eq!(doc.get(3).unwrap().norm_().unwrap().as_ref(), "उत्तर प्रदेश");
        assert_eq!(doc.get(4).unwrap().norm_().unwrap().as_ref(), "के");
    }

    #[test]
    fn hindi_morph_analyzer_restores_nominal_verbal_and_derivational_lemmas() {
        let analyzer = HindiMorphAnalyzer::new();
        for (surface, right, expected_lemma) in [
            ("लड़के", Some("ने"), "लड़का"),
            ("कहानियाँ", None, "कहानी"),
            ("किताबें", None, "किताब"),
            ("करता", Some("है"), "कर"),
            ("पढ़ने", Some("के"), "पढ़"),
            ("गया", Some("था"), "जा"),
            ("उन्होंने", None, "वह"),
            ("सुंदरता", None, "सुंदर"),
            ("बचपन", None, "बच्चा"),
            ("दूधवाला", None, "दूध"),
            ("बेईमान", None, "ईमान"),
        ] {
            let mut cands = analyzer.analyze_token(surface, None, right).unwrap();
            cands.sort_by_key(|b| std::cmp::Reverse(b.score_milli));
            assert_eq!(
                &*cands[0].lemma, expected_lemma,
                "unexpected top lemma for {surface}"
            );
        }
    }
}
