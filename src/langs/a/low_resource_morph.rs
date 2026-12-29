//! Optional stem-lexicon-backed morphological paradigm analyzer across the three scheduled
//! low-resource Indic language families ([`IndicMorphFamily`], [`IndicLowResourceMorphOptions`],
//! [`IndicLowResourceMorphAnalyzer`]).
//!
//! Preserves surface token byte spans without blind dictionary-free stem truncation while peeling
//! Indo-Aryan, Tibeto-Burman, and Munda case, number, and verbal inflectional suffixes whenever
//! the resulting stem is verified in the caller's in-memory or bounded external stem lexicon.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_core::Pos;
use spacy_infra::error::{Result, SpacyError};

use crate::engines::rule_pack::{MorphParadigmAnalyzer, MorphParadigmCandidate};
use crate::langs::resolve_segmenter_lang_alias;
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::{
    IndicNormOptions, IndicScript, indic_normalize_view, ks_normalize_view_with_options,
    sd_normalize_view_with_options,
};

// DD:F-2 — Rank low-resource Indic paradigm readings with deterministic fixed-point i64 milli-unit scores.
// DD:F-4 — Enforce bounded external lexicon loading and deterministic BTreeMap lookup without unsafe code.
// DD:DQ-83 — Keep internal suffix paradigm tables and stem-entry helpers private to this module.
// DD:DQ-88 — Avoid bundled .zlib archives for Archetype A Indic languages while supporting BoundedResourceLoader user lexicons.
// DD:DQ-104 — Provide three-family (Indo-Aryan, Tibeto-Burman, Munda) stem-verified MorphParadigmAnalyzer for sd, ks, gom, sat, mni, mai, doi, and brx.

/// Language-family morphological profile governing [`IndicLowResourceMorphAnalyzer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndicMorphFamily {
    /// Indo-Aryan scheduled languages (`sd`, `ks`, `gom`, `mai`, `doi`).
    IndoAryan,
    /// Sino-Tibetan (Tibeto-Burman) scheduled languages (`mni`, `brx`).
    TibetoBurman,
    /// Austroasiatic (Munda) scheduled language (`sat`).
    Munda,
}

impl IndicMorphFamily {
    /// Returns the canonical snake_case identifier for this language family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IndoAryan => "indo_aryan",
            Self::TibetoBurman => "tibeto_burman",
            Self::Munda => "munda",
        }
    }

    /// Resolves `lang` (including ISO 639-2/3 aliases `snd`, `kas`, `kok`, `dgo`) to its
    /// canonical low-resource Indic language code if `lang` belongs to the 8 supported packs.
    #[must_use]
    pub fn canonical_lang_code(lang: &str) -> Option<&'static str> {
        match resolve_segmenter_lang_alias(lang) {
            "sd" => Some("sd"),
            "ks" => Some("ks"),
            "gom" => Some("gom"),
            "mai" => Some("mai"),
            "doi" => Some("doi"),
            "mni" => Some("mni"),
            "brx" => Some("brx"),
            "sat" => Some("sat"),
            _ => None,
        }
    }

    /// Maps `lang` (accepting three-letter aliases via [`resolve_segmenter_lang_alias`]) to its
    /// [`IndicMorphFamily`], returning `None` for languages outside the 8 low-resource Indic packs.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use morpheme_segmentation::IndicMorphFamily;
    ///
    /// assert_eq!(IndicMorphFamily::from_lang_code("kok"), Some(IndicMorphFamily::IndoAryan));
    /// assert_eq!(IndicMorphFamily::from_lang_code("snd"), Some(IndicMorphFamily::IndoAryan));
    /// assert_eq!(IndicMorphFamily::from_lang_code("brx"), Some(IndicMorphFamily::TibetoBurman));
    /// assert_eq!(IndicMorphFamily::from_lang_code("mni"), Some(IndicMorphFamily::TibetoBurman));
    /// assert_eq!(IndicMorphFamily::from_lang_code("sat"), Some(IndicMorphFamily::Munda));
    /// assert_eq!(IndicMorphFamily::from_lang_code("hi"), None);
    /// ```
    #[must_use]
    pub fn from_lang_code(lang: &str) -> Option<Self> {
        match Self::canonical_lang_code(lang)? {
            "sd" | "ks" | "gom" | "mai" | "doi" => Some(Self::IndoAryan),
            "mni" | "brx" => Some(Self::TibetoBurman),
            "sat" => Some(Self::Munda),
            _ => None,
        }
    }

    const fn default_lang_code(self) -> &'static str {
        match self {
            Self::IndoAryan => "gom",
            Self::TibetoBurman => "brx",
            Self::Munda => "sat",
        }
    }
}

/// Configuration options for [`IndicLowResourceMorphAnalyzer`] and
/// [`BlankOptions::low_resource_indic_morph_options`](crate::BlankOptions::low_resource_indic_morph_options).
///
/// Accepts plain stem lines (`"<stem>"`), two-column stem/lemma lines (`"<stem>\t<lemma>"`), or
/// three-column TSV lines (`"<stem>\t<lemma>\t<UPOS>"`) in memory or via an external UTF-8 file
/// loaded through [`BoundedResourceLoader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndicLowResourceMorphOptions {
    /// Optional target ISO language code (`sd`, `ks`, `gom`, `sat`, `mni`, `mai`, `doi`, `brx` or alias).
    ///
    /// When omitted (`None`) inside `BlankOptions`, binds automatically to the pipeline language.
    pub lang_code: Option<String>,
    /// Optional explicit [`IndicMorphFamily`] override validated against [`Self::lang_code`].
    pub family: Option<IndicMorphFamily>,
    /// In-memory stem entries (`"<stem>"`, `"<stem>\t<lemma>"`, or `"<stem>\t<lemma>\t<UPOS>"`).
    pub extra_stems: Vec<String>,
    /// Optional external UTF-8 stem lexicon file loaded via [`BoundedResourceLoader`].
    pub user_stem_lexicon_path: Option<PathBuf>,
    /// Resource byte and entry caps enforced on in-memory and external stem lexicons.
    pub limits: SegmenterLimits,
}

impl Default for IndicLowResourceMorphOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl IndicLowResourceMorphOptions {
    /// Creates empty [`IndicLowResourceMorphOptions`] with default [`SegmenterLimits`] (64 MiB cap).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lang_code: None,
            family: None,
            extra_stems: Vec::new(),
            user_stem_lexicon_path: None,
            limits: SegmenterLimits::new(),
        }
    }

    /// Creates [`IndicLowResourceMorphOptions`] targeting `lang_code`.
    #[must_use]
    pub fn for_lang(lang_code: impl Into<String>) -> Self {
        Self::new().with_lang_code(lang_code)
    }

    /// Sets the target language code (`sd`, `ks`, `gom`, `sat`, `mni`, `mai`, `doi`, `brx` or alias).
    #[must_use]
    pub fn with_lang_code(mut self, lang_code: impl Into<String>) -> Self {
        self.lang_code = Some(lang_code.into());
        self
    }

    /// Sets an explicit [`IndicMorphFamily`] (must agree with [`Self::lang_code`] when both are set).
    #[must_use]
    pub const fn with_family(mut self, family: IndicMorphFamily) -> Self {
        self.family = Some(family);
        self
    }

    /// Replaces the in-memory stem list (`"<stem>"`, `"<stem>\t<lemma>"`, or `"<stem>\t<lemma>\t<UPOS>"`).
    #[must_use]
    pub fn with_extra_stems<I, S>(mut self, stems: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_stems = stems.into_iter().map(Into::into).collect();
        self
    }

    /// Appends a single in-memory stem entry.
    #[must_use]
    pub fn add_extra_stem(mut self, stem: impl Into<String>) -> Self {
        self.extra_stems.push(stem.into());
        self
    }

    /// Configures an external UTF-8 plain-text or TSV stem lexicon file loaded via [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_user_stem_lexicon_path(mut self, path: impl AsRef<Path>) -> Self {
        self.user_stem_lexicon_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Overrides the [`SegmenterLimits`] enforced on stem loading.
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct UserStemRecord {
    lemma: Box<str>,
    declared_upos: Option<Pos>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuleCategory {
    Nominal,
    Verbal,
}

impl RuleCategory {
    const fn default_pos(self) -> Pos {
        match self {
            Self::Nominal => Pos::Noun,
            Self::Verbal => Pos::Verb,
        }
    }

    const fn accepts(self, declared: Option<Pos>) -> bool {
        matches!(
            (self, declared),
            (_, None)
                | (
                    Self::Nominal,
                    Some(Pos::Noun | Pos::Propn | Pos::Pron | Pos::Adj | Pos::Num)
                )
                | (Self::Verbal, Some(Pos::Verb | Pos::Aux))
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct SuffixParadigmRule {
    suffix: &'static str,
    restore_ending: &'static str,
    category: RuleCategory,
    feats: &'static [(&'static str, &'static str)],
    score_milli: i64,
    oblique_sensitive: bool,
    rule_tag: &'static str,
}

const INDO_ARYAN_OBLIQUE_POSTPOSITIONS: &[&str] = &[
    // Devanagari (sd, ks, gom, mai, doi)
    "क",
    "कने",
    "के",
    "केँ",
    "को",
    "खां",
    "खातीर",
    "खे",
    "खों",
    "ख्वतॖ",
    "जा",
    "जी",
    "जे",
    "जो",
    "ताईं",
    "ताम",
    "तामथ",
    "ते",
    "ने",
    "पॆठ",
    "फुडें",
    "बापथ",
    "भितर",
    "भायर",
    "मंज़",
    "मदी",
    "मुखार",
    "मे",
    "में",
    "लागीं",
    "लागून",
    "लेल",
    "वटि",
    "शिवाय",
    "सं",
    "सँ",
    "सां",
    "से",
    // Perso-Arabic (sd, ks)
    "اَنٛدَر",
    "باپَتھ",
    "تائين",
    "تان",
    "تي",
    "جا",
    "جو",
    "جي",
    "سان",
    "سٟتؠ",
    "سوڌو",
    "لاءِ",
    "مان",
    "منز",
    "مَنٛز",
    "نِش",
    "وٽ",
    "کان",
    "کون",
    "کي",
    "۾",
    // Romi Konkani (gom)
    "bhitar",
    "bhitor",
    "bhayar",
    "fuddem",
    "lagim",
    "lagun",
    "madi",
];

const INDO_ARYAN_RULES: &[SuffixParadigmRule] = &[
    // Compound plural + case / postpositional clitics (Maithili, Konkani, Dogri)
    SuffixParadigmRule {
        suffix: "सभक",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Number", "Plur")],
        score_milli: 980,
        oblique_sensitive: false,
        rule_tag: "ia:plur_gen_sabhak",
    },
    SuffixParadigmRule {
        suffix: "सभकेँ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "ia:plur_acc_sabhaken",
    },
    SuffixParadigmRule {
        suffix: "सभमे",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "ia:plur_loc_sabhme",
    },
    SuffixParadigmRule {
        suffix: "सभसँ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "ia:plur_abl_sabhsan",
    },
    SuffixParadigmRule {
        suffix: "लोकनिक",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Number", "Plur"), ("Polite", "Form")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "ia:plur_hon_gen",
    },
    // Konkani / Devanagari nominal case & plural suffixes
    SuffixParadigmRule {
        suffix: "ांनी",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Erg"), ("Number", "Plur")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "ia:erg_plur_anni",
    },
    SuffixParadigmRule {
        suffix: "ांक",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "ia:acc_plur_ank",
    },
    SuffixParadigmRule {
        suffix: "ांत",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc"), ("Number", "Sing")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia:loc_ant",
    },
    SuffixParadigmRule {
        suffix: "ाक",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Sing")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia:acc_ak",
    },
    SuffixParadigmRule {
        suffix: "ान",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Ins"), ("Number", "Sing")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia:ins_an",
    },
    SuffixParadigmRule {
        suffix: "ाचो",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Gender", "Masc"), ("Number", "Sing")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia:gen_acho",
    },
    SuffixParadigmRule {
        suffix: "ाची",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Gender", "Fem"), ("Number", "Sing")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia:gen_achi",
    },
    SuffixParadigmRule {
        suffix: "ाचें",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Gender", "Neut"), ("Number", "Sing")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia:gen_achem",
    },
    SuffixParadigmRule {
        suffix: "ाचे",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Number", "Plur")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia:gen_ache",
    },
    // Maithili / Dogri / Devanagari Sindhi-Kashmiri fused case & plural endings
    SuffixParadigmRule {
        suffix: "सभ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Number", "Plur")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia:plur_sabh",
    },
    SuffixParadigmRule {
        suffix: "लोकनि",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Number", "Plur"), ("Polite", "Form")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia:plur_lokani",
    },
    SuffixParadigmRule {
        suffix: "केँ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia:acc_ken",
    },
    SuffixParadigmRule {
        suffix: "मे",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia:loc_me",
    },
    SuffixParadigmRule {
        suffix: "सँ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia:abl_san",
    },
    SuffixParadigmRule {
        suffix: "लेल",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Ben")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia:ben_lel",
    },
    SuffixParadigmRule {
        suffix: "ें",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 950,
        oblique_sensitive: true,
        rule_tag: "ia:obl_plur_en",
    },
    SuffixParadigmRule {
        suffix: "ें",
        restore_ending: "ा",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 945,
        oblique_sensitive: true,
        rule_tag: "ia:obl_plur_aa_en",
    },
    SuffixParadigmRule {
        suffix: "ां",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 950,
        oblique_sensitive: true,
        rule_tag: "ia:obl_plur_aan",
    },
    SuffixParadigmRule {
        suffix: "ों",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 950,
        oblique_sensitive: true,
        rule_tag: "ia:obl_plur_on",
    },
    SuffixParadigmRule {
        suffix: "े",
        restore_ending: "ा",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Sing")],
        score_milli: 935,
        oblique_sensitive: true,
        rule_tag: "ia:obl_aa_to_e",
    },
    SuffixParadigmRule {
        suffix: "क",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen")],
        score_milli: 930,
        oblique_sensitive: false,
        rule_tag: "ia:gen_k",
    },
    // Perso-Arabic Sindhi & Kashmiri nominal oblique, dative, plural, and postpositional suffixes
    SuffixParadigmRule {
        suffix: "يون",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Nom"), ("Gender", "Fem"), ("Number", "Plur")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia_rtl:plur_yun",
    },
    SuffixParadigmRule {
        suffix: "ون",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Nom"), ("Number", "Plur")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia_rtl:plur_un",
    },
    SuffixParadigmRule {
        suffix: "ين",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 955,
        oblique_sensitive: true,
        rule_tag: "ia_rtl:obl_plur_in",
    },
    SuffixParadigmRule {
        suffix: "َن",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Dat"), ("Number", "Plur")],
        score_milli: 965,
        oblique_sensitive: true,
        rule_tag: "ia_rtl:dat_plur_an",
    },
    SuffixParadigmRule {
        suffix: "َس",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Dat"), ("Number", "Sing")],
        score_milli: 965,
        oblique_sensitive: true,
        rule_tag: "ia_rtl:dat_sing_as",
    },
    SuffixParadigmRule {
        suffix: "َو",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl"), ("Number", "Plur")],
        score_milli: 960,
        oblique_sensitive: true,
        rule_tag: "ia_rtl:abl_plur_av",
    },
    SuffixParadigmRule {
        suffix: "ن",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 940,
        oblique_sensitive: true,
        rule_tag: "ia_rtl:obl_plur_n",
    },
    SuffixParadigmRule {
        suffix: "س",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Dat"), ("Number", "Sing")],
        score_milli: 935,
        oblique_sensitive: true,
        rule_tag: "ia_rtl:dat_sing_s",
    },
    SuffixParadigmRule {
        suffix: "کي",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia_rtl:acc_khe",
    },
    SuffixParadigmRule {
        suffix: "کان",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia_rtl:abl_khan",
    },
    // Romi (Latin) Konkani nominal case & plural suffixes
    SuffixParadigmRule {
        suffix: "anni",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Erg"), ("Number", "Plur")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia_latn:erg_plur_anni",
    },
    SuffixParadigmRule {
        suffix: "ank",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "ia_latn:acc_plur_ank",
    },
    SuffixParadigmRule {
        suffix: "ant",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc"), ("Number", "Sing")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia_latn:loc_ant",
    },
    SuffixParadigmRule {
        suffix: "ak",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Sing")],
        score_milli: 955,
        oblique_sensitive: false,
        rule_tag: "ia_latn:acc_ak",
    },
    SuffixParadigmRule {
        suffix: "acho",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Gender", "Masc"), ("Number", "Sing")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia_latn:gen_acho",
    },
    // Indo-Aryan verbal inflectional endings (Devanagari & Perso-Arabic)
    SuffixParadigmRule {
        suffix: "ता",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Imp"), ("VerbForm", "Part")],
        score_milli: 945,
        oblique_sensitive: false,
        rule_tag: "ia:verb_imp_ta",
    },
    SuffixParadigmRule {
        suffix: "लो",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Perf"), ("Gender", "Masc"), ("Number", "Sing")],
        score_milli: 945,
        oblique_sensitive: false,
        rule_tag: "ia:verb_perf_lo",
    },
    SuffixParadigmRule {
        suffix: "ली",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Perf"), ("Gender", "Fem")],
        score_milli: 945,
        oblique_sensitive: false,
        rule_tag: "ia:verb_perf_li",
    },
    SuffixParadigmRule {
        suffix: "प",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("VerbForm", "Inf")],
        score_milli: 935,
        oblique_sensitive: false,
        rule_tag: "ia:verb_inf_p",
    },
    SuffixParadigmRule {
        suffix: "ڻ",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("VerbForm", "Inf")],
        score_milli: 955,
        oblique_sensitive: false,
        rule_tag: "ia_rtl:verb_inf_sd",
    },
    SuffixParadigmRule {
        suffix: "ُن",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("VerbForm", "Inf")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "ia_rtl:verb_inf_ks",
    },
];

const TIBETO_BURMAN_RULES: &[SuffixParadigmRule] = &[
    // Bodo (brx, Devanagari) 2-slot plural + case agglutination
    SuffixParadigmRule {
        suffix: "फोरनिफ्राय",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl"), ("Number", "Plur")],
        score_milli: 990,
        oblique_sensitive: false,
        rule_tag: "tb_brx:plur_abl",
    },
    SuffixParadigmRule {
        suffix: "फोरखौ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_brx:plur_acc",
    },
    SuffixParadigmRule {
        suffix: "फोरजों",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Ins"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_brx:plur_ins",
    },
    SuffixParadigmRule {
        suffix: "फोरनि",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_brx:plur_gen",
    },
    SuffixParadigmRule {
        suffix: "फोराव",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_brx:plur_loc",
    },
    SuffixParadigmRule {
        suffix: "फोरनो",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Dat"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_brx:plur_dat",
    },
    // Bodo (brx) single-slot nominal plural & case markers
    SuffixParadigmRule {
        suffix: "निफ्राय",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "tb_brx:abl_niphrai",
    },
    SuffixParadigmRule {
        suffix: "फोर",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Number", "Plur")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_brx:plur_phor",
    },
    SuffixParadigmRule {
        suffix: "खौ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_brx:acc_khou",
    },
    SuffixParadigmRule {
        suffix: "जों",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Ins")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_brx:ins_jong",
    },
    SuffixParadigmRule {
        suffix: "नि",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "tb_brx:gen_ni",
    },
    SuffixParadigmRule {
        suffix: "नो",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Dat")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "tb_brx:dat_no",
    },
    SuffixParadigmRule {
        suffix: "आव",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "tb_brx:loc_ao",
    },
    SuffixParadigmRule {
        suffix: "याव",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "tb_brx:loc_yao",
    },
    SuffixParadigmRule {
        suffix: "ाव",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "tb_brx:loc_matra_ao",
    },
    SuffixParadigmRule {
        suffix: "या",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Nom")],
        score_milli: 955,
        oblique_sensitive: false,
        rule_tag: "tb_brx:nom_ya",
    },
    // Bodo (brx) verbal aspect/tense/negation markers
    SuffixParadigmRule {
        suffix: "दोंमोन",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Prog"), ("Tense", "Past")],
        score_milli: 980,
        oblique_sensitive: false,
        rule_tag: "tb_brx:verb_past_prog",
    },
    SuffixParadigmRule {
        suffix: "आखै",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Perf"), ("Polarity", "Neg")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "tb_brx:verb_neg_perf",
    },
    SuffixParadigmRule {
        suffix: "दों",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Prog"), ("Tense", "Pres")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "tb_brx:verb_pres_prog",
    },
    SuffixParadigmRule {
        suffix: "बाय",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Perf")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "tb_brx:verb_perf_bai",
    },
    SuffixParadigmRule {
        suffix: "गोन",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Tense", "Fut")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "tb_brx:verb_fut_gon",
    },
    // Manipuri (mni, Meetei Mayek) 2-slot plural (-ꯁꯤꯡ) + case markers
    SuffixParadigmRule {
        suffix: "ꯁꯤꯡꯗꯒꯤ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl"), ("Number", "Plur")],
        score_milli: 990,
        oblique_sensitive: false,
        rule_tag: "tb_mni:plur_abl",
    },
    SuffixParadigmRule {
        suffix: "ꯁꯤꯡꯒꯤ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni:plur_gen",
    },
    SuffixParadigmRule {
        suffix: "ꯁꯤꯡꯗꯥ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni:plur_loc_da",
    },
    SuffixParadigmRule {
        suffix: "ꯁꯤꯡꯗ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni:plur_loc_d",
    },
    SuffixParadigmRule {
        suffix: "ꯁꯤꯡꯅꯥ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Erg"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni:plur_erg_na",
    },
    SuffixParadigmRule {
        suffix: "ꯁꯤꯡꯅ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Erg"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni:plur_erg_n",
    },
    SuffixParadigmRule {
        suffix: "ꯁꯤꯡꯕꯨ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni:plur_acc",
    },
    // Manipuri (mni, Meetei Mayek) single-slot plural & case markers (voiced/voiceless allomorphs)
    SuffixParadigmRule {
        suffix: "ꯁꯤꯡ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Number", "Plur")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "tb_mni:plur_sing",
    },
    SuffixParadigmRule {
        suffix: "ꯗꯒꯤ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "tb_mni:abl_dagi",
    },
    SuffixParadigmRule {
        suffix: "ꯇꯒꯤ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "tb_mni:abl_tagi",
    },
    SuffixParadigmRule {
        suffix: "ꯒꯤ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni:gen_gi",
    },
    SuffixParadigmRule {
        suffix: "ꯀꯤ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni:gen_ki",
    },
    SuffixParadigmRule {
        suffix: "ꯗꯥ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni:loc_daa",
    },
    SuffixParadigmRule {
        suffix: "ꯇꯥ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni:loc_taa",
    },
    SuffixParadigmRule {
        suffix: "ꯗ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "tb_mni:loc_da",
    },
    SuffixParadigmRule {
        suffix: "ꯇ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "tb_mni:loc_ta",
    },
    SuffixParadigmRule {
        suffix: "ꯅꯥ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Erg")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni:erg_naa",
    },
    SuffixParadigmRule {
        suffix: "ꯅ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Erg")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "tb_mni:erg_na",
    },
    SuffixParadigmRule {
        suffix: "ꯕꯨ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni:acc_bu",
    },
    SuffixParadigmRule {
        suffix: "ꯄꯨ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni:acc_pu",
    },
    SuffixParadigmRule {
        suffix: "ꯒꯥ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Com")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "tb_mni:com_gaa",
    },
    // Manipuri (mni, co-used Bengali-Assamese script) plural & case markers
    SuffixParadigmRule {
        suffix: "শিংগী",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:plur_gen",
    },
    SuffixParadigmRule {
        suffix: "শিংদা",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:plur_loc",
    },
    SuffixParadigmRule {
        suffix: "শিংনা",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Erg"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:plur_erg",
    },
    SuffixParadigmRule {
        suffix: "শিংবু",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:plur_acc",
    },
    SuffixParadigmRule {
        suffix: "শিং",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Number", "Plur")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:plur_sing",
    },
    SuffixParadigmRule {
        suffix: "দগী",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:abl_dagi",
    },
    SuffixParadigmRule {
        suffix: "গী",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:gen_gi",
    },
    SuffixParadigmRule {
        suffix: "কী",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:gen_ki",
    },
    SuffixParadigmRule {
        suffix: "দা",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:loc_da",
    },
    SuffixParadigmRule {
        suffix: "তা",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:loc_ta",
    },
    SuffixParadigmRule {
        suffix: "না",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Erg")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:erg_na",
    },
    SuffixParadigmRule {
        suffix: "বু",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:acc_bu",
    },
    SuffixParadigmRule {
        suffix: "পু",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Acc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni_beng:acc_pu",
    },
    // Manipuri verbal suffixes
    SuffixParadigmRule {
        suffix: "ꯒꯅꯤ",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Tense", "Fut")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "tb_mni:verb_fut_gani",
    },
    SuffixParadigmRule {
        suffix: "ꯈ꯭ꯔꯦ",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Perf")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "tb_mni:verb_perf_khre",
    },
    SuffixParadigmRule {
        suffix: "ꯕꯥ",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("VerbForm", "Vnoun")],
        score_milli: 955,
        oblique_sensitive: false,
        rule_tag: "tb_mni:verb_vnoun_baa",
    },
    SuffixParadigmRule {
        suffix: "ꯄꯥ",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("VerbForm", "Vnoun")],
        score_milli: 955,
        oblique_sensitive: false,
        rule_tag: "tb_mni:verb_vnoun_paa",
    },
];

const MUNDA_RULES: &[SuffixParadigmRule] = &[
    // Santali (sat, Ol Chiki) 2-slot plural/dual (-ᱠᱚ / -ᱠᱤᱱ) + case agglutination
    SuffixParadigmRule {
        suffix: "ᱠᱚᱠᱷᱚᱱ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl"), ("Number", "Plur")],
        score_milli: 990,
        oblique_sensitive: false,
        rule_tag: "munda_sat:plur_abl",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱚᱨᱮᱱ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "munda_sat:plur_gen",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱚᱨᱮ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "munda_sat:plur_loc",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱚᱛᱮ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Ins"), ("Number", "Plur")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "munda_sat:plur_ins",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱤᱱᱨᱮᱱ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen"), ("Number", "Dual")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "munda_sat:dual_gen",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱤᱱᱨᱮ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc"), ("Number", "Dual")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "munda_sat:dual_loc",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱤᱱᱛᱮ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Ins"), ("Number", "Dual")],
        score_milli: 985,
        oblique_sensitive: false,
        rule_tag: "munda_sat:dual_ins",
    },
    // Santali single-slot number, case, and possessive suffixes
    SuffixParadigmRule {
        suffix: "ᱠᱤᱱ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Number", "Dual")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "munda_sat:dual_kin",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱚ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Number", "Plur")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "munda_sat:plur_ko",
    },
    SuffixParadigmRule {
        suffix: "ᱨᱮᱭᱟᱜ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "munda_sat:gen_reyag",
    },
    SuffixParadigmRule {
        suffix: "ᱞᱟᱹᱜᱤᱫ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Ben")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "munda_sat:ben_lagid",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱷᱚᱱ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "munda_sat:abl_khon",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱷᱚᱡ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Abl")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "munda_sat:abl_khoj",
    },
    SuffixParadigmRule {
        suffix: "ᱨᱮᱱ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Gen")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "munda_sat:gen_ren",
    },
    SuffixParadigmRule {
        suffix: "ᱴᱷᱮᱱ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Dat")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "munda_sat:dat_then",
    },
    SuffixParadigmRule {
        suffix: "ᱨᱮ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Loc")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "munda_sat:loc_re",
    },
    SuffixParadigmRule {
        suffix: "ᱛᱮ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Ins")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "munda_sat:ins_te",
    },
    SuffixParadigmRule {
        suffix: "ᱥᱟᱶ",
        restore_ending: "",
        category: RuleCategory::Nominal,
        feats: &[("Case", "Com")],
        score_milli: 965,
        oblique_sensitive: false,
        rule_tag: "munda_sat:com_sao",
    },
    // Santali verbal aspect/finisher suffixes (including Phaarkaa `ᱼ` U+1C7C forms)
    SuffixParadigmRule {
        suffix: "ᱠᱮᱫᱼᱟ",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Perf"), ("VerbForm", "Fin")],
        score_milli: 980,
        oblique_sensitive: false,
        rule_tag: "munda_sat:verb_perf_keda",
    },
    SuffixParadigmRule {
        suffix: "ᱮᱫᱼᱟ",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Imp"), ("VerbForm", "Fin")],
        score_milli: 975,
        oblique_sensitive: false,
        rule_tag: "munda_sat:verb_imp_eda",
    },
    SuffixParadigmRule {
        suffix: "ᱠᱟᱱᱟ",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("Aspect", "Prog"), ("VerbForm", "Fin")],
        score_milli: 970,
        oblique_sensitive: false,
        rule_tag: "munda_sat:verb_prog_kana",
    },
    SuffixParadigmRule {
        suffix: "ᱼᱟ",
        restore_ending: "",
        category: RuleCategory::Verbal,
        feats: &[("VerbForm", "Fin")],
        score_milli: 960,
        oblique_sensitive: false,
        rule_tag: "munda_sat:verb_fin_phaarkaa_a",
    },
];

/// Stem-lexicon-backed, non-splitting morphological paradigm analyzer (`impl`
/// [`MorphParadigmAnalyzer`]) for the 8 low-resource Indic Archetype A languages (`sd`, `ks`,
/// `gom`, `sat`, `mni`, `mai`, `doi`, `brx`).
///
/// Emits candidates only when the surface word or its suffix-stripped base matches a verified stem
/// in [`IndicLowResourceMorphOptions`], preventing destructive blind suffix truncation across
/// Indo-Aryan, Tibeto-Burman, and Munda vocabularies.
///
/// # Thread Safety & Determinism
///
/// Immutable and `Send + Sync` after construction (`Arc<BTreeMap<...>>`), scoring every reading
/// with deterministic `i64` milli-unit priorities.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::{
///     IndicLowResourceMorphAnalyzer, IndicLowResourceMorphOptions, IndicMorphFamily,
///     MorphParadigmAnalyzer,
/// };
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let analyzer = IndicLowResourceMorphAnalyzer::with_options(
///     IndicLowResourceMorphOptions::for_lang("sat").with_extra_stems(["ᱚᱲᱟᱜ\tᱚᱲᱟᱜ\tNOUN"]),
/// )?;
/// assert_eq!(analyzer.family(), IndicMorphFamily::Munda);
/// let cands = analyzer.analyze_token("ᱚᱲᱟᱜᱠᱚᱨᱮ", None, None)?;
/// assert_eq!(&*cands[0].lemma, "ᱚᱲᱟᱜ");
/// assert_eq!(cands[0].feats.get("Number").map(AsRef::as_ref), Some("Plur"));
/// assert_eq!(cands[0].feats.get("Case").map(AsRef::as_ref), Some("Loc"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct IndicLowResourceMorphAnalyzer {
    lang_code: &'static str,
    family: IndicMorphFamily,
    stems: Arc<BTreeMap<Box<str>, Vec<UserStemRecord>>>,
    limits: SegmenterLimits,
}

impl IndicLowResourceMorphAnalyzer {
    /// Constructs an [`IndicLowResourceMorphAnalyzer`] from [`IndicLowResourceMorphOptions`],
    /// loading any external plain-text or TSV stem lexicon through [`BoundedResourceLoader`].
    ///
    /// # Errors
    ///
    /// - Returns [`SpacyError::Config`] if neither [`IndicLowResourceMorphOptions::lang_code`] nor
    ///   [`IndicLowResourceMorphOptions::family`] is specified, if `lang_code` is not one of the 8
    ///   supported low-resource Indic languages, or if `lang_code` and `family` disagree.
    /// - Returns [`SpacyError::Io`] if [`IndicLowResourceMorphOptions::user_stem_lexicon_path`]
    ///   cannot be read.
    /// - Returns [`SpacyError::InvalidInput`] if any stem entry is malformed or exceeds
    ///   [`IndicLowResourceMorphOptions::limits`] byte or entry caps.
    pub fn with_options(options: IndicLowResourceMorphOptions) -> Result<Self> {
        let (canonical_lang, resolved_family) =
            resolve_lang_and_family(options.lang_code.as_deref(), options.family)?;

        if options.extra_stems.len() > options.limits.max_lexicon_entries {
            return Err(SpacyError::InvalidInput(format!(
                "IndicLowResourceMorphOptions::extra_stems count ({}) exceeds max_lexicon_entries ({})",
                options.extra_stems.len(),
                options.limits.max_lexicon_entries
            )));
        }

        let mut stem_map: BTreeMap<Box<str>, Vec<UserStemRecord>> = BTreeMap::new();
        let mut loaded_entries = 0usize;

        for (idx, raw) in options.extra_stems.iter().enumerate() {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let (surface_stem, record) =
                parse_low_resource_stem_line(trimmed).ok_or_else(|| {
                    SpacyError::InvalidInput(format!(
                        "invalid IndicLowResourceMorphOptions extra_stems[{idx}] entry '{trimmed}'"
                    ))
                })?;
            loaded_entries = loaded_entries.saturating_add(1);
            if loaded_entries > options.limits.max_lexicon_entries {
                return Err(SpacyError::InvalidInput(format!(
                    "IndicLowResourceMorphOptions stem count exceeds max_lexicon_entries ({})",
                    options.limits.max_lexicon_entries
                )));
            }
            let norm_key = normalize_lookup_key(canonical_lang, surface_stem, &options.limits)?;
            insert_stem_record(&mut stem_map, norm_key, record);
        }

        if let Some(ref path) = options.user_stem_lexicon_path {
            let loader = BoundedResourceLoader::new(options.limits);
            let lines = loader.read_lines_from_file(path)?;
            if loaded_entries.saturating_add(lines.len()) > options.limits.max_lexicon_entries {
                return Err(SpacyError::InvalidInput(format!(
                    "combined low-resource Indic stem count exceeds max_lexicon_entries ({})",
                    options.limits.max_lexicon_entries
                )));
            }
            for (line_idx, line) in lines.iter().enumerate() {
                let (surface_stem, record) =
                    parse_low_resource_stem_line(line).ok_or_else(|| {
                        SpacyError::InvalidInput(format!(
                            "invalid low-resource Indic stem entry at '{}' non-comment line {}: '{}'",
                            path.display(),
                            line_idx + 1,
                            line
                        ))
                    })?;
                let norm_key = normalize_lookup_key(canonical_lang, surface_stem, &options.limits)?;
                insert_stem_record(&mut stem_map, norm_key, record);
            }
        }

        Ok(Self {
            lang_code: canonical_lang,
            family: resolved_family,
            stems: Arc::new(stem_map),
            limits: options.limits,
        })
    }

    /// Returns the resolved [`IndicMorphFamily`] handled by this analyzer.
    #[must_use]
    pub const fn family(&self) -> IndicMorphFamily {
        self.family
    }

    /// Returns the number of unique normalized stem keys loaded into this analyzer.
    #[must_use]
    pub fn stem_count(&self) -> usize {
        self.stems.len()
    }
}

impl MorphParadigmAnalyzer for IndicLowResourceMorphAnalyzer {
    fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    fn analyze_token(
        &self,
        surface: &str,
        _left_context: Option<&str>,
        right_context: Option<&str>,
    ) -> Result<Vec<MorphParadigmCandidate>> {
        let trimmed = surface.trim();
        if trimmed.is_empty() || self.stems.is_empty() {
            return Ok(Vec::new());
        }

        let norm_surface = normalize_lookup_key(self.lang_code, trimmed, &self.limits)?;
        if norm_surface.is_empty() {
            return Ok(Vec::new());
        }

        let has_oblique_postp = self.family == IndicMorphFamily::IndoAryan
            && right_context.is_some_and(|rc| {
                INDO_ARYAN_OBLIQUE_POSTPOSITIONS.binary_search(&rc).is_ok()
                    || INDO_ARYAN_OBLIQUE_POSTPOSITIONS.contains(&rc)
            });

        let mut candidates = Vec::new();

        // 1. Exact verified stem match without suffix stripping.
        if let Some(records) = self.stems.get(norm_surface.as_str()) {
            let exact_tag = match self.family {
                IndicMorphFamily::IndoAryan => "ia:exact_stem",
                IndicMorphFamily::TibetoBurman => "tb:exact_stem",
                IndicMorphFamily::Munda => "munda:exact_stem",
            };
            for rec in records {
                let upos = rec.declared_upos.unwrap_or(Pos::Noun);
                candidates.push(MorphParadigmCandidate::new(
                    rec.lemma.as_ref(),
                    Some(upos),
                    1050,
                    exact_tag,
                ));
            }
        }

        // 2. Family-specific suffix peeling gated strictly on verified stems.
        let rules = match self.family {
            IndicMorphFamily::IndoAryan => INDO_ARYAN_RULES,
            IndicMorphFamily::TibetoBurman => TIBETO_BURMAN_RULES,
            IndicMorphFamily::Munda => MUNDA_RULES,
        };

        for rule in rules {
            let Some(stripped) = norm_surface.strip_suffix(rule.suffix) else {
                continue;
            };
            if stripped.is_empty() {
                continue;
            }
            let probe = if rule.restore_ending.is_empty() {
                CowStr::Borrowed(stripped)
            } else {
                let mut s = String::with_capacity(stripped.len() + rule.restore_ending.len());
                s.push_str(stripped);
                s.push_str(rule.restore_ending);
                CowStr::Owned(s)
            };

            let Some(records) = self.stems.get(probe.as_str()) else {
                continue;
            };

            for rec in records {
                if !rule.category.accepts(rec.declared_upos) {
                    continue;
                }
                let upos = rec
                    .declared_upos
                    .unwrap_or_else(|| rule.category.default_pos());
                let mut score = rule.score_milli;
                if rule.oblique_sensitive && has_oblique_postp {
                    score = score.saturating_add(40);
                }
                let mut cand = MorphParadigmCandidate::new(
                    rec.lemma.as_ref(),
                    Some(upos),
                    score,
                    rule.rule_tag,
                );
                for &(k, v) in rule.feats {
                    cand = cand.with_feat(k, v);
                }
                candidates.push(cand);
            }
        }

        candidates.sort_by(|a, b| {
            b.score_milli
                .cmp(&a.score_milli)
                .then_with(|| a.lemma.cmp(&b.lemma))
                .then_with(|| {
                    a.upos
                        .map(Pos::as_str)
                        .unwrap_or("")
                        .cmp(b.upos.map(Pos::as_str).unwrap_or(""))
                })
                .then_with(|| a.feats.cmp(&b.feats))
                .then_with(|| a.rule_tag.cmp(b.rule_tag))
        });
        candidates.dedup();
        Ok(candidates)
    }
}

enum CowStr<'a> {
    Borrowed(&'a str),
    Owned(String),
}

impl CowStr<'_> {
    fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(s) => s.as_str(),
        }
    }
}

fn resolve_lang_and_family(
    raw_lang: Option<&str>,
    explicit_family: Option<IndicMorphFamily>,
) -> Result<(&'static str, IndicMorphFamily)> {
    match (raw_lang, explicit_family) {
        (Some(lang), Some(fam)) => {
            let Some(canon) = IndicMorphFamily::canonical_lang_code(lang) else {
                return Err(SpacyError::Config(format!(
                    "IndicLowResourceMorphOptions is only valid for low-resource Indic languages ('sd', 'ks', 'gom', 'sat', 'mni', 'mai', 'doi', 'brx'), found '{lang}'"
                )));
            };
            let expected = IndicMorphFamily::from_lang_code(canon).ok_or_else(|| {
                SpacyError::Config(format!("unsupported low-resource Indic code '{canon}'"))
            })?;
            if expected != fam {
                return Err(SpacyError::Config(format!(
                    "IndicLowResourceMorphOptions family '{}' does not match language '{canon}' ('{}')",
                    fam.as_str(),
                    expected.as_str()
                )));
            }
            Ok((canon, fam))
        }
        (Some(lang), None) => {
            let Some(canon) = IndicMorphFamily::canonical_lang_code(lang) else {
                return Err(SpacyError::Config(format!(
                    "IndicLowResourceMorphOptions is only valid for low-resource Indic languages ('sd', 'ks', 'gom', 'sat', 'mni', 'mai', 'doi', 'brx'), found '{lang}'"
                )));
            };
            let fam = IndicMorphFamily::from_lang_code(canon).ok_or_else(|| {
                SpacyError::Config(format!("unsupported low-resource Indic code '{canon}'"))
            })?;
            Ok((canon, fam))
        }
        (None, Some(fam)) => Ok((fam.default_lang_code(), fam)),
        (None, None) => Err(SpacyError::Config(String::from(
            "IndicLowResourceMorphOptions requires either `lang_code` or `family` when constructed outside `blank_with_options`",
        ))),
    }
}

fn normalize_lookup_key(lang_code: &str, text: &str, limits: &SegmenterLimits) -> Result<String> {
    let opts = IndicNormOptions::new();
    let view = match lang_code {
        "sd" => sd_normalize_view_with_options(text, &opts, limits)?,
        "ks" => ks_normalize_view_with_options(text, &opts, limits)?,
        "sat" => {
            limits.validate_input_len(text)?;
            indic_normalize_view(text, IndicScript::OlChiki, &opts)
        }
        "mni" => {
            limits.validate_input_len(text)?;
            indic_normalize_view(text, IndicScript::MeeteiMayek, &opts)
        }
        _ => {
            limits.validate_input_len(text)?;
            indic_normalize_view(text, IndicScript::Devanagari, &opts)
        }
    };
    let s = view.as_str();
    if s.bytes().all(|b| b.is_ascii()) {
        Ok(s.to_ascii_lowercase())
    } else {
        Ok(String::from(s))
    }
}

fn insert_stem_record(
    map: &mut BTreeMap<Box<str>, Vec<UserStemRecord>>,
    key: String,
    record: UserStemRecord,
) {
    let list = map.entry(key.into_boxed_str()).or_default();
    if !list.contains(&record) {
        list.push(record);
    }
}

fn parse_upos_tag(raw: &str) -> Option<Pos> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "NOUN" => Some(Pos::Noun),
        "PROPN" => Some(Pos::Propn),
        "VERB" => Some(Pos::Verb),
        "AUX" => Some(Pos::Aux),
        "ADJ" => Some(Pos::Adj),
        "ADV" => Some(Pos::Adv),
        "PRON" => Some(Pos::Pron),
        "NUM" => Some(Pos::Num),
        "ADP" => Some(Pos::Adp),
        "DET" => Some(Pos::Det),
        "CCONJ" => Some(Pos::Cconj),
        "SCONJ" => Some(Pos::Sconj),
        "PART" => Some(Pos::Part),
        "INTJ" => Some(Pos::Intj),
        _ => None,
    }
}

fn parse_low_resource_stem_line(line: &str) -> Option<(&str, UserStemRecord)> {
    let parts: Vec<&str> = line.split('\t').collect();
    match parts.as_slice() {
        [raw_stem] => {
            let stem = raw_stem.trim();
            if stem.is_empty() || stem.chars().any(char::is_whitespace) {
                return None;
            }
            Some((
                stem,
                UserStemRecord {
                    lemma: Box::from(stem),
                    declared_upos: None,
                },
            ))
        }
        [raw_stem, raw_lemma] => {
            let stem = raw_stem.trim();
            let lemma = raw_lemma.trim();
            if stem.is_empty()
                || lemma.is_empty()
                || stem.chars().any(char::is_whitespace)
                || lemma.chars().any(char::is_whitespace)
            {
                return None;
            }
            Some((
                stem,
                UserStemRecord {
                    lemma: Box::from(lemma),
                    declared_upos: None,
                },
            ))
        }
        [raw_stem, raw_lemma, raw_upos] => {
            let stem = raw_stem.trim();
            let lemma = raw_lemma.trim();
            if stem.is_empty()
                || lemma.is_empty()
                || stem.chars().any(char::is_whitespace)
                || lemma.chars().any(char::is_whitespace)
            {
                return None;
            }
            let upos = parse_upos_tag(raw_upos)?;
            Some((
                stem,
                UserStemRecord {
                    lemma: Box::from(lemma),
                    declared_upos: Some(upos),
                },
            ))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn family_mapping_covers_all_eight_languages_and_four_three_letter_aliases() {
        for (code, expected_canon, expected_fam) in [
            ("sd", "sd", IndicMorphFamily::IndoAryan),
            ("snd", "sd", IndicMorphFamily::IndoAryan),
            ("ks", "ks", IndicMorphFamily::IndoAryan),
            ("kas", "ks", IndicMorphFamily::IndoAryan),
            ("gom", "gom", IndicMorphFamily::IndoAryan),
            ("kok", "gom", IndicMorphFamily::IndoAryan),
            ("mai", "mai", IndicMorphFamily::IndoAryan),
            ("doi", "doi", IndicMorphFamily::IndoAryan),
            ("dgo", "doi", IndicMorphFamily::IndoAryan),
            ("mni", "mni", IndicMorphFamily::TibetoBurman),
            ("brx", "brx", IndicMorphFamily::TibetoBurman),
            ("sat", "sat", IndicMorphFamily::Munda),
        ] {
            assert_eq!(
                IndicMorphFamily::canonical_lang_code(code),
                Some(expected_canon)
            );
            assert_eq!(IndicMorphFamily::from_lang_code(code), Some(expected_fam));
        }
        assert_eq!(IndicMorphFamily::from_lang_code("hi"), None);
        assert_eq!(IndicMorphFamily::from_lang_code("en"), None);
    }

    #[test]
    fn three_families_peel_suffixes_only_when_stem_is_verified_and_leave_oov_untruncated() {
        // 1. Indo-Aryan (Konkani / Maithili / Sindhi RTL)
        let gom_an = IndicLowResourceMorphAnalyzer::with_options(
            IndicLowResourceMorphOptions::for_lang("kok").with_extra_stems(["घर\tघर\tNOUN", "लोक"]),
        )
        .unwrap();
        assert_eq!(gom_an.lang_code(), "gom");
        assert_eq!(gom_an.family(), IndicMorphFamily::IndoAryan);
        let c_loc = gom_an.analyze_token("घरांत", None, None).unwrap();
        assert_eq!(&*c_loc[0].lemma, "घर");
        assert_eq!(c_loc[0].upos, Some(Pos::Noun));
        assert_eq!(c_loc[0].feats.get("Case").map(AsRef::as_ref), Some("Loc"));

        let c_erg = gom_an.analyze_token("लोकांनी", None, None).unwrap();
        assert_eq!(&*c_erg[0].lemma, "लोक");
        assert_eq!(
            c_erg[0].feats.get("Number").map(AsRef::as_ref),
            Some("Plur")
        );

        // Unregistered OOV word with identical suffix "-ांत" is never blindly truncated.
        assert!(
            gom_an
                .analyze_token("शारांत", None, None)
                .unwrap()
                .is_empty()
        );

        let sd_an = IndicLowResourceMorphAnalyzer::with_options(
            IndicLowResourceMorphOptions::for_lang("snd").with_extra_stems(["ڪتاب\tڪتاب\tNOUN"]),
        )
        .unwrap();
        let sd_obl = sd_an.analyze_token("كِتابن", None, Some("۾")).unwrap();
        assert_eq!(&*sd_obl[0].lemma, "ڪتاب");
        assert_eq!(
            sd_obl[0].feats.get("Number").map(AsRef::as_ref),
            Some("Plur")
        );

        // 2. Tibeto-Burman (Bodo Devanagari & Manipuri Meetei Mayek + Bengali-Assamese)
        let brx_an = IndicLowResourceMorphAnalyzer::with_options(
            IndicLowResourceMorphOptions::for_lang("brx").with_extra_stems([
                "मानसि\tमानसि\tNOUN",
                "न'\tन'\tNOUN",
                "थां\tथां\tVERB",
            ]),
        )
        .unwrap();
        assert_eq!(brx_an.family(), IndicMorphFamily::TibetoBurman);
        let brx_acc = brx_an.analyze_token("मानसिफोरखौ", None, None).unwrap();
        assert_eq!(&*brx_acc[0].lemma, "मानसि");
        assert_eq!(brx_acc[0].feats.get("Case").map(AsRef::as_ref), Some("Acc"));
        assert_eq!(
            brx_acc[0].feats.get("Number").map(AsRef::as_ref),
            Some("Plur")
        );
        let brx_glottal = brx_an.analyze_token("न'आव", None, None).unwrap();
        assert_eq!(&*brx_glottal[0].lemma, "न'");
        assert_eq!(
            brx_glottal[0].feats.get("Case").map(AsRef::as_ref),
            Some("Loc")
        );
        let brx_verb = brx_an.analyze_token("थांदों", None, None).unwrap();
        assert_eq!(&*brx_verb[0].lemma, "थां");
        assert_eq!(brx_verb[0].upos, Some(Pos::Verb));

        let mni_an = IndicLowResourceMorphAnalyzer::with_options(
            IndicLowResourceMorphOptions::for_lang("mni").with_extra_stems([
                "ꯃꯤ\tꯃꯤ\tNOUN",
                "ꯂꯥꯏꯔꯤꯛ\tꯂꯥꯏꯔꯤꯛ\tNOUN",
                "ইম্ফাল\tইম্ফাল\tPROPN",
            ]),
        )
        .unwrap();
        let mni_mm = mni_an.analyze_token("ꯃꯤꯁꯤꯡꯒꯤ", None, None).unwrap();
        assert_eq!(&*mni_mm[0].lemma, "ꯃꯤ");
        assert_eq!(mni_mm[0].feats.get("Case").map(AsRef::as_ref), Some("Gen"));
        assert_eq!(
            mni_mm[0].feats.get("Number").map(AsRef::as_ref),
            Some("Plur")
        );
        let mni_beng = mni_an.analyze_token("ইম্ফালদা", None, None).unwrap();
        assert_eq!(&*mni_beng[0].lemma, "ইম্ফাল");
        assert_eq!(mni_beng[0].upos, Some(Pos::Propn));
        assert_eq!(
            mni_beng[0].feats.get("Case").map(AsRef::as_ref),
            Some("Loc")
        );

        // 3. Munda (Santali Ol Chiki dual -ᱠᱤᱱ, plural -ᱠᱚ, case -ᱨᱮ/-ᱛᱮ/-ᱠᱷᱚᱱ/-ᱨᱮᱱ)
        let sat_an = IndicLowResourceMorphAnalyzer::with_options(
            IndicLowResourceMorphOptions::for_lang("sat").with_extra_stems([
                "ᱚᱲᱟᱜ\tᱚᱲᱟᱜ\tNOUN",
                "ᱦᱚᱲ\tᱦᱚᱲ\tNOUN",
                "ᱚᱞ\tᱚᱞ\tVERB",
            ]),
        )
        .unwrap();
        assert_eq!(sat_an.family(), IndicMorphFamily::Munda);
        let sat_dual = sat_an.analyze_token("ᱦᱚᱲᱠᱤᱱᱨᱮᱱ", None, None).unwrap();
        assert_eq!(&*sat_dual[0].lemma, "ᱦᱚᱲ");
        assert_eq!(
            sat_dual[0].feats.get("Number").map(AsRef::as_ref),
            Some("Dual")
        );
        assert_eq!(
            sat_dual[0].feats.get("Case").map(AsRef::as_ref),
            Some("Gen")
        );
        let sat_abl = sat_an.analyze_token("ᱚᱲᱟᱜᱠᱷᱚᱱ", None, None).unwrap();
        assert_eq!(&*sat_abl[0].lemma, "ᱚᱲᱟᱜ");
        assert_eq!(sat_abl[0].feats.get("Case").map(AsRef::as_ref), Some("Abl"));
        let sat_verb = sat_an.analyze_token("ᱚᱞᱠᱮᱫᱼᱟ", None, None).unwrap();
        assert_eq!(&*sat_verb[0].lemma, "ᱚᱞ");
        assert_eq!(sat_verb[0].upos, Some(Pos::Verb));
    }

    #[test]
    fn external_tsv_lexicon_and_error_contracts_enforce_bounded_limits() {
        // Family mismatch and unsupported language return SpacyError::Config.
        assert!(matches!(
            IndicLowResourceMorphAnalyzer::with_options(IndicLowResourceMorphOptions::new()),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            IndicLowResourceMorphAnalyzer::with_options(IndicLowResourceMorphOptions::for_lang(
                "hi"
            )),
            Err(SpacyError::Config(_))
        ));
        assert!(matches!(
            IndicLowResourceMorphAnalyzer::with_options(
                IndicLowResourceMorphOptions::for_lang("sat")
                    .with_family(IndicMorphFamily::IndoAryan)
            ),
            Err(SpacyError::Config(_))
        ));

        // Malformed TSV line returns SpacyError::InvalidInput.
        assert!(matches!(
            IndicLowResourceMorphAnalyzer::with_options(
                IndicLowResourceMorphOptions::for_lang("mai")
                    .with_extra_stems(["गाम\tगाम\tUNKNOWN_POS"])
            ),
            Err(SpacyError::InvalidInput(_))
        ));

        // External file loading via BoundedResourceLoader + entry/byte cap checks.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = std::env::temp_dir().join(format!(
            "morpheme_seg_lr_indic_{}_{}.tsv",
            std::process::id(),
            stamp
        ));
        fs::write(&tmp_path, "# Maithili stems\nगाम\tगाम\tNOUN\nलोक\n").unwrap();

        let ext = IndicLowResourceMorphAnalyzer::with_options(
            IndicLowResourceMorphOptions::for_lang("mai").with_user_stem_lexicon_path(&tmp_path),
        )
        .unwrap();
        assert_eq!(ext.stem_count(), 2);
        let cands = ext.analyze_token("गाममे", None, None).unwrap();
        assert_eq!(&*cands[0].lemma, "गाम");
        assert_eq!(cands[0].feats.get("Case").map(AsRef::as_ref), Some("Loc"));

        assert!(matches!(
            IndicLowResourceMorphAnalyzer::with_options(
                IndicLowResourceMorphOptions::for_lang("mai")
                    .with_user_stem_lexicon_path(&tmp_path)
                    .with_limits(SegmenterLimits::new().with_max_lexicon_entries(1))
            ),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            IndicLowResourceMorphAnalyzer::with_options(
                IndicLowResourceMorphOptions::for_lang("mai")
                    .with_user_stem_lexicon_path(&tmp_path)
                    .with_limits(SegmenterLimits::new().with_max_resource_bytes(8))
            ),
            Err(SpacyError::InvalidInput(_))
        ));

        let _ = fs::remove_file(&tmp_path);
        assert!(matches!(
            IndicLowResourceMorphAnalyzer::with_options(
                IndicLowResourceMorphOptions::for_lang("mai")
                    .with_user_stem_lexicon_path(&tmp_path)
            ),
            Err(SpacyError::Io(_))
        ));
    }
}
