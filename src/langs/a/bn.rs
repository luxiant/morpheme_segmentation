//! Bengali (`bn`) Archetype A rule-pack language specification and non-destructive
//! abugida normalization utilities.
//!
//! [`bn_language_spec`] maintains 100% baseline tokenization parity with `spacy.lang.bn.Bengali`
//! (danda `।`, double danda `॥`, Bengali digits `০`–`৯`, `-এ` locative/genitive hyphen infix,
//! honorific and unit abbreviations, and stop words). [`bn_normalize_view`] and
//! [`bn_normalize_view_with_options`] implement piecewise monotonic [`NormalizedView`]
//! normalization informed by Indic NLP Library (`BengaliNormalizer`) without Moses punctuation
//! space expansion, preserving `Doc::text() == input` under reverse byte projection.

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;
use spacy_language::defaults::char_classes::{
    alpha, alpha_lower, concat_quotes, hyphens, list_ellipses, list_icons, list_punct, list_quotes,
    units,
};

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::limits::SegmenterLimits;
use crate::norm::{EditSegment, NormalizedView};

// DD:F-3 — Project Bengali nukta, two-part vowel, virama, visarga, and zero-width edits back to lossless original spans.
// DD:DQ-20 — Compile offline-extracted Bengali (bn) rules as deterministic static Rust tables.
// DD:DQ-23 — Assemble Bengali LanguageDefaults and LanguageSpec via RulePackSpec::into_defaults.
// DD:DQ-29 — Maintain 100% spaCy Bengali baseline parity and provide Indic NLP-aligned bn_normalize_view without Moses space expansion.

const BN_CURRENCY: &str = r"\$¢£€¥฿৳";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new(
        "কি.মি",
        &[StaticExceptionToken::with_norm("কি.মি", "কিলোমিটার")],
    ),
    StaticExceptionRule::new(
        "কি.মি.",
        &[StaticExceptionToken::with_norm("কি.মি.", "কিলোমিটার")],
    ),
    StaticExceptionRule::new("ড.", &[StaticExceptionToken::with_norm("ড.", "ডক্টর")]),
    StaticExceptionRule::new("ডঃ", &[StaticExceptionToken::with_norm("ডঃ", "ডক্টর")]),
    StaticExceptionRule::new("ডা.", &[StaticExceptionToken::with_norm("ডা.", "ডাক্তার")]),
    StaticExceptionRule::new("ডাঃ", &[StaticExceptionToken::with_norm("ডাঃ", "ডাক্তার")]),
    StaticExceptionRule::new(
        "মি.লি.",
        &[StaticExceptionToken::with_norm("মি.লি.", "মিলিলিটার")],
    ),
    StaticExceptionRule::new("মো.", &[StaticExceptionToken::with_norm("মো.", "মোহাম্মদ")]),
    StaticExceptionRule::new("মোঃ", &[StaticExceptionToken::with_norm("মোঃ", "মোহাম্মদ")]),
    StaticExceptionRule::new("সে.", &[StaticExceptionToken::with_norm("সে.", "সেলসিয়াস")]),
    StaticExceptionRule::new(
        "সে.মি",
        &[StaticExceptionToken::with_norm("সে.মি", "সেন্টিমিটার")],
    ),
    StaticExceptionRule::new(
        "সে.মি.",
        &[StaticExceptionToken::with_norm("সে.মি.", "সেন্টিমিটার")],
    ),
];

/// Bengali stop-word table.
const STOP_WORDS: &[&str] = &[
    "অতএব",
    "অথচ",
    "অথবা",
    "অনুযায়ী",
    "অনুযায়ী",
    "অনেক",
    "অনেকে",
    "অনেকেই",
    "অন্তত",
    "অন্য",
    "অবধি",
    "অবশ্য",
    "অর্থাৎ",
    "অর্ধভাগে",
    "আগামী",
    "আগে",
    "আগেই",
    "আছে",
    "আজ",
    "আদ্যভাগে",
    "আপনার",
    "আপনি",
    "আবার",
    "আমরা",
    "আমাকে",
    "আমাদের",
    "আমার",
    "আমি",
    "আর",
    "আরও",
    "ইত্যাদি",
    "ইহা",
    "উচিত",
    "উত্তর",
    "উনি",
    "উপর",
    "উপরে",
    "এ",
    "এঁদের",
    "এঁরা",
    "এই",
    "এক",
    "একই",
    "একজন",
    "একটা",
    "একটি",
    "একবার",
    "একে",
    "এখন",
    "এখনও",
    "এখানে",
    "এখানেই",
    "এটা",
    "এটাই",
    "এটি",
    "এত",
    "এতটাই",
    "এতে",
    "এদের",
    "এবং",
    "এবার",
    "এমন",
    "এমনকি",
    "এমনি",
    "এর",
    "এরা",
    "এলো",
    "এস",
    "এসে",
    "এসো",
    "ঐ",
    "ও",
    "ওঁদের",
    "ওঁর",
    "ওঁরা",
    "ওই",
    "ওকে",
    "ওখানে",
    "ওদের",
    "ওর",
    "ওরা",
    "কখনও",
    "কত",
    "কথা",
    "কবে",
    "কয়েক",
    "কয়েকটি",
    "করছে",
    "করছেন",
    "করতে",
    "করবে",
    "করবেন",
    "করলে",
    "করলেন",
    "করা",
    "করাই",
    "করায়",
    "করার",
    "করায়",
    "করি",
    "করিতে",
    "করিয়া",
    "করিয়ে",
    "করিয়া",
    "করিয়ে",
    "করে",
    "করেই",
    "করেছিলেন",
    "করেছে",
    "করেছেন",
    "করেন",
    "কাউকে",
    "কাছ",
    "কাছে",
    "কাজ",
    "কাজে",
    "কারও",
    "কারণ",
    "কি",
    "কিংবা",
    "কিছু",
    "কিছুই",
    "কিন্তু",
    "কী",
    "কে",
    "কেউ",
    "কেউই",
    "কেন",
    "কেমনে",
    "কোটি",
    "কোন",
    "কোনও",
    "কোনো",
    "ক্ষেত্রে",
    "কয়েক",
    "কয়েকটি",
    "খুব",
    "গিয়ে",
    "গিয়েছে",
    "গিয়ে",
    "গিয়েছে",
    "গুলি",
    "গেছে",
    "গেল",
    "গেলে",
    "গোটা",
    "চলে",
    "চান",
    "চায়",
    "চার",
    "চালু",
    "চায়",
    "চেয়ে",
    "চেষ্টা",
    "চেয়ে",
    "ছাড়া",
    "ছাড়াও",
    "ছাড়া",
    "ছাড়াও",
    "ছিল",
    "ছিলেন",
    "জন",
    "জনকে",
    "জনের",
    "জন্য",
    "জন্যে",
    "জানতে",
    "জানা",
    "জানানো",
    "জানায়",
    "জানায়",
    "জানিয়ে",
    "জানিয়েছে",
    "জানিয়েছে",
    "জাানিয়ে",
    "টি",
    "ঠিক",
    "তখন",
    "তত",
    "তথা",
    "তবু",
    "তবে",
    "তা",
    "তাঁকে",
    "তাঁদের",
    "তাঁর",
    "তাঁরা",
    "তাঁহারা",
    "তাই",
    "তাও",
    "তাকে",
    "তাতে",
    "তাদের",
    "তার",
    "তারই",
    "তারপর",
    "তারা",
    "তাহলে",
    "তাহা",
    "তাহাতে",
    "তাহার",
    "তিনই",
    "তিনি",
    "তিনিও",
    "তুই",
    "তুমি",
    "তুলে",
    "তেমন",
    "তো",
    "তোদের",
    "তোমাদের",
    "তোমার",
    "তোর",
    "তোরা",
    "থাকবে",
    "থাকবেন",
    "থাকা",
    "থাকায়",
    "থাকায়",
    "থাকে",
    "থাকেন",
    "থেকে",
    "থেকেই",
    "থেকেও",
    "দিকে",
    "দিতে",
    "দিন",
    "দিয়ে",
    "দিয়েছে",
    "দিয়েছেন",
    "দিলেন",
    "দিয়ে",
    "দিয়েছে",
    "দিয়েছেন",
    "দু",
    "দুই",
    "দুটি",
    "দুটো",
    "দেওয়া",
    "দেওয়ার",
    "দেওয়া",
    "দেওয়ার",
    "দেখতে",
    "দেখা",
    "দেখে",
    "দেন",
    "দেয়",
    "দেশের",
    "দেয়",
    "দ্বারা",
    "ধরা",
    "ধরে",
    "নতুন",
    "নয়",
    "না",
    "নাই",
    "নাকি",
    "নাগাদ",
    "নানা",
    "নিজে",
    "নিজেই",
    "নিজেদের",
    "নিজের",
    "নিতে",
    "নিয়ে",
    "নিয়ে",
    "নেই",
    "নেওয়ার",
    "নেওয়া",
    "নয়",
    "পক্ষে",
    "পর",
    "পরে",
    "পরেই",
    "পরেও",
    "পর্যন্ত",
    "পাঁচ",
    "পাওয়া",
    "পাওয়া",
    "পারি",
    "পারে",
    "পারেন",
    "পেয়ে",
    "পেয়ে",
    "প্রতি",
    "প্রথম",
    "প্রভৃতি",
    "প্রাথমিক",
    "প্রায়",
    "প্রায়",
    "ফলে",
    "ফিরে",
    "ফের",
    "বক্তব্য",
    "বছর",
    "বদলে",
    "বন",
    "বরং",
    "বলতে",
    "বলল",
    "বললেন",
    "বলা",
    "বলে",
    "বলেছেন",
    "বলেন",
    "বসে",
    "বহু",
    "বা",
    "বাদে",
    "বার",
    "বিনা",
    "বিভিন্ন",
    "বিশেষ",
    "বিষয়টি",
    "বেশ",
    "বেশি",
    "ব্যবহার",
    "ব্যাপারে",
    "ভাবে",
    "ভাবেই",
    "মত",
    "মতো",
    "মতোই",
    "মধ্যভাগে",
    "মধ্যে",
    "মধ্যেই",
    "মধ্যেও",
    "মনে",
    "মাত্র",
    "মাধ্যমে",
    "মানুষ",
    "মানুষের",
    "মোট",
    "মোটেই",
    "মোদের",
    "মোর",
    "যখন",
    "যত",
    "যতটা",
    "যথেষ্ট",
    "যদি",
    "যদিও",
    "যা",
    "যাঁর",
    "যাঁরা",
    "যাওয়া",
    "যাওয়ার",
    "যাকে",
    "যাচ্ছে",
    "যাতে",
    "যাদের",
    "যান",
    "যাবে",
    "যায়",
    "যার",
    "যারা",
    "যায়",
    "যিনি",
    "যে",
    "যেখানে",
    "যেতে",
    "যেন",
    "যেমন",
    "রকম",
    "রয়েছে",
    "রাখা",
    "রেখে",
    "রয়েছে",
    "লক্ষ",
    "শুধু",
    "শুরু",
    "সঙ্গে",
    "সঙ্গেও",
    "সব",
    "সবার",
    "সমস্ত",
    "সম্প্রতি",
    "সময়",
    "সহ",
    "সহিত",
    "সাথে",
    "সাধারণ",
    "সামনে",
    "সুতরাং",
    "সে",
    "সেই",
    "সেখান",
    "সেখানে",
    "সেটা",
    "সেটাই",
    "সেটাও",
    "সেটি",
    "স্পষ্ট",
    "স্বয়ং",
    "হইতে",
    "হইবে",
    "হইয়া",
    "হইয়া",
    "হওয়া",
    "হওয়ায়",
    "হওয়ার",
    "হওয়া",
    "হওয়ার",
    "হওয়ায়",
    "হচ্ছে",
    "হত",
    "হতে",
    "হতেই",
    "হন",
    "হবে",
    "হবেন",
    "হয়",
    "হয়তো",
    "হয়নি",
    "হয়ে",
    "হয়েই",
    "হয়েছিল",
    "হয়েছে",
    "হল",
    "হলে",
    "হলেই",
    "হলেও",
    "হলো",
    "হাজার",
    "হিসাবে",
    "হিসেবে",
    "হৈতে",
    "হৈলে",
    "হোক",
    "হয়",
    "হয়তো",
    "হয়নি",
    "হয়ে",
    "হয়েই",
    "হয়েছিল",
    "হয়েছে",
    "হয়েছেন",
];

fn bn_list_punct() -> Vec<String> {
    let mut out = list_punct();
    out.push(String::from("।"));
    out.push(String::from("॥"));
    out
}

fn bn_prefixes() -> Vec<String> {
    let mut out = vec![String::from(r"\+")];
    out.extend(bn_list_punct());
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_icons());
    out
}

fn bn_suffixes() -> Vec<String> {
    let al = alpha_lower();
    let q = concat_quotes();
    let u = units();

    let mut out = bn_list_punct();
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_icons());
    out.extend([
        String::from(r"(?<=[0-9])\+"),
        String::from(r"(?<=°[FfCcKk])\."),
        format!(r"(?<=[0-9])(?:[{BN_CURRENCY}])"),
        format!(r"(?<=[0-9])(?:{u})"),
        format!(r"(?<=[{al}%²\-\+{q}(?:{BN_CURRENCY})])\."),
    ]);
    out
}

fn bn_infixes() -> Vec<String> {
    let a = alpha();
    let h = hyphens();

    let mut out = Vec::new();
    out.extend(list_ellipses());
    out.extend(list_icons());
    out.extend([
        String::from(r"(?<=[0-9০-৯])[+\-\*^=](?=[0-9০-৯-])"),
        format!(r"(?<=[{a}]),(?=[{a}])"),
        format!(r"(?<=[{a}])({h})(?=[এ])"),
        format!(r"(?<=[{a}])(?:{h})(?=[{a}])"),
        format!(r"(?<=[{a}])[:<>=/](?=[{a}])"),
    ]);
    out
}

/// Builds the declarative [`RulePackSpec`] for Bengali (`bn`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("bn");
    spec.prefixes = bn_prefixes();
    spec.suffixes = bn_suffixes();
    spec.infixes = bn_infixes();
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = STOP_WORDS;
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Bengali (`bn`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn bn_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`bn_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    bn_language_spec()
}

/// Options controlling [`bn_normalize_view_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BengaliNormalizeOptions {
    /// When `true`, strips Bengali nukta (`\u{09BC}` `়`) after decomposing precomposed
    /// nukta consonants (`ড়`, `ঢ়`, `য়`).
    pub remove_nuktas: bool,
}

impl BengaliNormalizeOptions {
    /// Creates default [`BengaliNormalizeOptions`] (`remove_nuktas == false`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            remove_nuktas: false,
        }
    }

    /// Configures whether nukta marks (`\u{09BC}`) are stripped after decomposition.
    #[must_use]
    pub const fn with_remove_nuktas(mut self, remove_nuktas: bool) -> Self {
        self.remove_nuktas = remove_nuktas;
        self
    }
}

const fn is_bengali_block(ch: char) -> bool {
    matches!(ch, '\u{0980}'..='\u{09FF}')
}

const fn is_zero_width_or_control_delete(ch: char) -> bool {
    matches!(
        ch,
        '\u{FEFF}' | '\u{FFFE}' | '\u{2060}' | '\u{00AD}' | '\u{200C}' | '\u{200D}'
    )
}

fn needs_bn_normalization(text: &str, opts: &BengaliNormalizeOptions) -> bool {
    let mut prev_bengali = false;
    let mut prev_e_kar = false;
    for ch in text.chars() {
        if prev_e_kar && matches!(ch, '\u{09BE}' | '\u{09D7}') {
            return true;
        }
        if prev_bengali && ch == ':' {
            return true;
        }
        if is_zero_width_or_control_delete(ch)
            || matches!(
                ch,
                '\u{200B}'
                    | '\u{00A0}'
                    | '\u{09DC}'
                    | '\u{09DD}'
                    | '\u{09DF}'
                    | '\u{09E4}'
                    | '\u{09E5}'
                    | '|'
                    | '\u{09F7}'
            )
            || (opts.remove_nuktas && ch == '\u{09BC}')
        {
            return true;
        }
        prev_e_kar = ch == '\u{09C7}';
        prev_bengali = is_bengali_block(ch);
    }
    false
}

/// Builds a piecewise monotonic [`NormalizedView`] over Bengali `text` using default
/// [`BengaliNormalizeOptions`] (`remove_nuktas == false`).
///
/// Normalizes zero-width/control characters, non-breaking/zero-width spaces, precomposed
/// nukta consonants (`ড়`/`ঢ়`/`য়`), two-part dependent vowel signs (`ো`/`ৌ`), poorna
/// virama substitutes (`।`/`॥`), and Bengali-adjacent visarga colons (`ঃ`) without
/// injecting spaces inside single punctuation code points.
///
/// # Errors
///
/// Returns [`spacy_infra::error::SpacyError::InvalidInput`] if `text` exceeds
/// `limits.max_input_bytes`.
pub fn bn_normalize_view<'a>(
    text: &'a str,
    limits: &SegmenterLimits,
) -> Result<NormalizedView<'a>> {
    bn_normalize_view_with_options(text, &BengaliNormalizeOptions::default(), limits)
}

/// Builds a piecewise monotonic [`NormalizedView`] over Bengali `text` with explicit
/// [`BengaliNormalizeOptions`].
///
/// # Errors
///
/// Returns [`spacy_infra::error::SpacyError::InvalidInput`] if `text` exceeds
/// `limits.max_input_bytes`.
pub fn bn_normalize_view_with_options<'a>(
    text: &'a str,
    opts: &BengaliNormalizeOptions,
    limits: &SegmenterLimits,
) -> Result<NormalizedView<'a>> {
    limits.validate_input_len(text)?;
    if !needs_bn_normalization(text, opts) {
        return Ok(NormalizedView::identity(text));
    }

    let mut norm = String::with_capacity(text.len());
    let mut edits = Vec::new();
    let mut iter = text.char_indices().peekable();
    let mut prev_emitted_bengali = false;

    while let Some((orig_start, ch)) = iter.next() {
        let mut orig_end = orig_start + ch.len_utf8();
        let norm_start = norm.len();

        // Canonicalize two-part dependent vowels: ে + া -> ো, ে + ৗ -> ৌ.
        if ch == '\u{09C7}'
            && let Some(&(_, next_ch)) = iter.peek()
            && matches!(next_ch, '\u{09BE}' | '\u{09D7}')
        {
            let (_, consumed) = iter.next().unwrap_or((orig_end, next_ch));
            orig_end += consumed.len_utf8();
            let composed = if consumed == '\u{09BE}' {
                '\u{09CB}'
            } else {
                '\u{09CC}'
            };
            norm.push(composed);
            edits.push(EditSegment::new(
                orig_start..orig_end,
                norm_start..norm.len(),
            ));
            prev_emitted_bengali = true;
            continue;
        }

        if is_zero_width_or_control_delete(ch) || (opts.remove_nuktas && ch == '\u{09BC}') {
            edits.push(EditSegment::new(
                orig_start..orig_end,
                norm_start..norm_start,
            ));
            continue;
        }

        if matches!(ch, '\u{200B}' | '\u{00A0}') {
            norm.push(' ');
            edits.push(EditSegment::new(
                orig_start..orig_end,
                norm_start..norm.len(),
            ));
            prev_emitted_bengali = false;
            continue;
        }

        if let Some(base_consonant) = match ch {
            '\u{09DC}' => Some('\u{09A1}'),
            '\u{09DD}' => Some('\u{09A2}'),
            '\u{09DF}' => Some('\u{09AF}'),
            _ => None,
        } {
            norm.push(base_consonant);
            if !opts.remove_nuktas {
                norm.push('\u{09BC}');
            }
            edits.push(EditSegment::new(
                orig_start..orig_end,
                norm_start..norm.len(),
            ));
            prev_emitted_bengali = true;
            continue;
        }

        if matches!(ch, '\u{09E4}' | '|' | '\u{09F7}') {
            norm.push('\u{0964}');
            edits.push(EditSegment::new(
                orig_start..orig_end,
                norm_start..norm.len(),
            ));
            prev_emitted_bengali = false;
            continue;
        }

        if ch == '\u{09E5}' {
            norm.push('\u{0965}');
            edits.push(EditSegment::new(
                orig_start..orig_end,
                norm_start..norm.len(),
            ));
            prev_emitted_bengali = false;
            continue;
        }

        if ch == ':' && prev_emitted_bengali {
            norm.push('\u{0983}');
            edits.push(EditSegment::new(
                orig_start..orig_end,
                norm_start..norm.len(),
            ));
            prev_emitted_bengali = true;
            continue;
        }

        norm.push(ch);
        edits.push(EditSegment::new(
            orig_start..orig_end,
            norm_start..norm.len(),
        ));
        prev_emitted_bengali = is_bengali_block(ch);
    }

    NormalizedView::from_edits(text, norm, edits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::build_lossless_doc;
    use crate::span::RawMorphemeSpan;
    use spacy_core::vocab::Vocab;

    #[test]
    fn bengali_baseline_rule_pack_splits_danda_hyphen_locatives_and_abbreviations() {
        let spec = bn_language_spec().unwrap();
        let defaults = spec.defaults();
        assert_eq!(defaults.prefixes.len(), 74);
        assert_eq!(defaults.suffixes.len(), 78);
        assert_eq!(defaults.infixes.len(), 8);
        assert_eq!(defaults.tokenizer_exceptions.len(), 188);
        assert_eq!(defaults.stop_words.len(), 437);

        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();
        let text = "ডঃ খালেদ বললেন ঢাকায় ৩৫ ডিগ্রি সে.। কাঁঠাল-এর ৩*৩=৬?";
        let doc = tok.tokenize(text).unwrap();
        assert_eq!(doc.text(), text);
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ডঃ",
                "খালেদ",
                "বললেন",
                "ঢাকায়",
                "৩৫",
                "ডিগ্রি",
                "সে.",
                "।",
                "কাঁঠাল",
                "-",
                "এর",
                "৩",
                "*",
                "৩",
                "=",
                "৬",
                "?"
            ]
        );
        assert_eq!(doc.get(0).unwrap().norm_().unwrap().as_ref(), "ডক্টর");
        assert_eq!(doc.get(6).unwrap().norm_().unwrap().as_ref(), "সেলসিয়াস");
    }

    #[test]
    fn bn_normalize_view_canonicalizes_nukta_two_part_vowels_virama_and_preserves_original_text() {
        let limits = SegmenterLimits::default();

        // Fast path when unmodified (including em-dash '—', which must not expand to " - ").
        let fast = bn_normalize_view("বাংলা — গান", &limits).unwrap();
        assert!(!fast.is_modified());

        // Precomposed ড় (\u09DC) + ZWNJ (\u200C) + য় (\u09DF) + two-part কো/কৌ + visarga colon (ড:) + pipe virama (|).
        let raw = "ড়\u{200C}য় ক\u{09C7}\u{09BE}ক\u{09C7}\u{09D7} ড: গান|";
        let view = bn_normalize_view(raw, &limits).unwrap();
        assert!(view.is_modified());
        assert_eq!(view.as_str(), "ড\u{09BC}য\u{09BC} কোকৌ ডঃ গান।");

        let mut spans = Vec::new();
        let norm_str = view.as_str();
        let mut start: Option<usize> = None;
        for (idx, ch) in norm_str.char_indices() {
            if ch.is_whitespace() {
                if let Some(s) = start.take() {
                    spans.push(RawMorphemeSpan::new(
                        view.project_to_original(s..idx).unwrap(),
                        "BN",
                    ));
                }
            } else if start.is_none() {
                start = Some(idx);
            }
        }
        if let Some(s) = start {
            spans.push(RawMorphemeSpan::new(
                view.project_to_original(s..norm_str.len()).unwrap(),
                "BN",
            ));
        }
        let doc = build_lossless_doc(Arc::new(Vocab::new()), raw, &spans).unwrap();
        assert_eq!(doc.text(), raw);

        // Optional remove_nuktas strips \u09BC completely while maintaining valid reverse projection.
        let stripped = bn_normalize_view_with_options(
            "ড়ঢ়য়",
            &BengaliNormalizeOptions::new().with_remove_nuktas(true),
            &limits,
        )
        .unwrap();
        assert_eq!(stripped.as_str(), "ডঢয");
        assert_eq!(
            stripped.project_to_original(0.."ড".len()).unwrap(),
            0.."ড়".len()
        );
    }
}
