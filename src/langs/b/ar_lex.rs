//! Arabic (`ar`) monotonic character tables, protected abbreviations, `STOP_WORDS`, and `like_num`.

use crate::engines::affix_fst::{MorphemeRole, StaticExceptionPiece, StaticWordException};

// DD:DQ-58 — Bind spaCy v3.8.21 MIT Arabic STOP_WORDS (381), presentation-normalized like_num, and 16 safe abbreviations.

/// Arabic Tashkeel, Quranic annotation marks, and general Tatweel (`U+0640`) deleted in Stage 1.
pub(crate) const AR_CHAR_DELETIONS: &[char] = &[
    '\u{0610}', '\u{0611}', '\u{0612}', '\u{0613}', '\u{0614}', '\u{0615}', '\u{0616}', '\u{0617}',
    '\u{0618}', '\u{0619}', '\u{061A}', '\u{0640}', '\u{064B}', '\u{064C}', '\u{064D}', '\u{064E}',
    '\u{064F}', '\u{0650}', '\u{0651}', '\u{0652}', '\u{0653}', '\u{0654}', '\u{0655}', '\u{0656}',
    '\u{0657}', '\u{0658}', '\u{0659}', '\u{065A}', '\u{065B}', '\u{065C}', '\u{065D}', '\u{065E}',
    '\u{065F}', '\u{0670}', '\u{06D6}', '\u{06D7}', '\u{06D8}', '\u{06D9}', '\u{06DA}', '\u{06DB}',
    '\u{06DC}', '\u{06DD}', '\u{06DE}', '\u{06DF}', '\u{06E0}', '\u{06E1}', '\u{06E2}', '\u{06E3}',
    '\u{06E4}', '\u{06E5}', '\u{06E6}', '\u{06E7}', '\u{06E8}', '\u{06E9}', '\u{06EA}', '\u{06EB}',
    '\u{06EC}', '\u{06ED}',
];

/// Alef Wasla (`U+0671`) and Arabic Presentation Forms-B (`U+FE80..U+FEFC`) replacements.
pub(crate) const AR_CHAR_REPLACEMENTS: &[(char, &str)] = &[
    ('\u{0671}', "ا"),
    ('\u{FE80}', "ء"),
    ('\u{FE81}', "آ"),
    ('\u{FE82}', "آ"),
    ('\u{FE83}', "أ"),
    ('\u{FE84}', "أ"),
    ('\u{FE85}', "ؤ"),
    ('\u{FE86}', "ؤ"),
    ('\u{FE87}', "إ"),
    ('\u{FE88}', "إ"),
    ('\u{FE89}', "ئ"),
    ('\u{FE8A}', "ئ"),
    ('\u{FE8B}', "ئ"),
    ('\u{FE8C}', "ئ"),
    ('\u{FE8D}', "ا"),
    ('\u{FE8E}', "ا"),
    ('\u{FE8F}', "ب"),
    ('\u{FE90}', "ب"),
    ('\u{FE91}', "ب"),
    ('\u{FE92}', "ب"),
    ('\u{FE93}', "ة"),
    ('\u{FE94}', "ة"),
    ('\u{FE95}', "ت"),
    ('\u{FE96}', "ت"),
    ('\u{FE97}', "ت"),
    ('\u{FE98}', "ت"),
    ('\u{FE99}', "ث"),
    ('\u{FE9A}', "ث"),
    ('\u{FE9B}', "ث"),
    ('\u{FE9C}', "ث"),
    ('\u{FE9D}', "ج"),
    ('\u{FE9E}', "ج"),
    ('\u{FE9F}', "ج"),
    ('\u{FEA0}', "ج"),
    ('\u{FEA1}', "ح"),
    ('\u{FEA2}', "ح"),
    ('\u{FEA3}', "ح"),
    ('\u{FEA4}', "ح"),
    ('\u{FEA5}', "خ"),
    ('\u{FEA6}', "خ"),
    ('\u{FEA7}', "خ"),
    ('\u{FEA8}', "خ"),
    ('\u{FEA9}', "د"),
    ('\u{FEAA}', "د"),
    ('\u{FEAB}', "ذ"),
    ('\u{FEAC}', "ذ"),
    ('\u{FEAD}', "ر"),
    ('\u{FEAE}', "ر"),
    ('\u{FEAF}', "ز"),
    ('\u{FEB0}', "ز"),
    ('\u{FEB1}', "س"),
    ('\u{FEB2}', "س"),
    ('\u{FEB3}', "س"),
    ('\u{FEB4}', "س"),
    ('\u{FEB5}', "ش"),
    ('\u{FEB6}', "ش"),
    ('\u{FEB7}', "ش"),
    ('\u{FEB8}', "ش"),
    ('\u{FEB9}', "ص"),
    ('\u{FEBA}', "ص"),
    ('\u{FEBB}', "ص"),
    ('\u{FEBC}', "ص"),
    ('\u{FEBD}', "ض"),
    ('\u{FEBE}', "ض"),
    ('\u{FEBF}', "ض"),
    ('\u{FEC0}', "ض"),
    ('\u{FEC1}', "ط"),
    ('\u{FEC2}', "ط"),
    ('\u{FEC3}', "ط"),
    ('\u{FEC4}', "ط"),
    ('\u{FEC5}', "ظ"),
    ('\u{FEC6}', "ظ"),
    ('\u{FEC7}', "ظ"),
    ('\u{FEC8}', "ظ"),
    ('\u{FEC9}', "ع"),
    ('\u{FECA}', "ع"),
    ('\u{FECB}', "ع"),
    ('\u{FECC}', "ع"),
    ('\u{FECD}', "غ"),
    ('\u{FECE}', "غ"),
    ('\u{FECF}', "غ"),
    ('\u{FED0}', "غ"),
    ('\u{FED1}', "ف"),
    ('\u{FED2}', "ف"),
    ('\u{FED3}', "ف"),
    ('\u{FED4}', "ف"),
    ('\u{FED5}', "ق"),
    ('\u{FED6}', "ق"),
    ('\u{FED7}', "ق"),
    ('\u{FED8}', "ق"),
    ('\u{FED9}', "ك"),
    ('\u{FEDA}', "ك"),
    ('\u{FEDB}', "ك"),
    ('\u{FEDC}', "ك"),
    ('\u{FEDD}', "ل"),
    ('\u{FEDE}', "ل"),
    ('\u{FEDF}', "ل"),
    ('\u{FEE0}', "ل"),
    ('\u{FEE1}', "م"),
    ('\u{FEE2}', "م"),
    ('\u{FEE3}', "م"),
    ('\u{FEE4}', "م"),
    ('\u{FEE5}', "ن"),
    ('\u{FEE6}', "ن"),
    ('\u{FEE7}', "ن"),
    ('\u{FEE8}', "ن"),
    ('\u{FEE9}', "ه"),
    ('\u{FEEA}', "ه"),
    ('\u{FEEB}', "ه"),
    ('\u{FEEC}', "ه"),
    ('\u{FEED}', "و"),
    ('\u{FEEE}', "و"),
    ('\u{FEEF}', "ى"),
    ('\u{FEF0}', "ى"),
    ('\u{FEF1}', "ي"),
    ('\u{FEF2}', "ي"),
    ('\u{FEF3}', "ي"),
    ('\u{FEF4}', "ي"),
    ('\u{FEF5}', "لآ"),
    ('\u{FEF6}', "لآ"),
    ('\u{FEF7}', "لأ"),
    ('\u{FEF8}', "لأ"),
    ('\u{FEF9}', "لإ"),
    ('\u{FEFA}', "لإ"),
    ('\u{FEFB}', "لا"),
    ('\u{FEFC}', "لا"),
];

/// Five Tatweel-bearing abbreviations protected from Stage 1 general Tatweel stripping.
pub(crate) const AR_TATWEEL_PROTECTED_ABBRS: &[&str] = &["الشـ", "الظـ", "أيضـ", ".هـ", "اهـ"];

const AR_EXC_PIECE_0: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ق.م", MorphemeRole::Stem)
        .with_norm("قبل الميلاد")
        .with_lemma("ق.م")];
const AR_EXC_PIECE_1: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(".م", MorphemeRole::Stem)
        .with_norm("ميلادي")
        .with_lemma(".م")];
const AR_EXC_PIECE_2: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(".هـ", MorphemeRole::Stem)
        .with_norm("هجري")
        .with_lemma(".هـ")];
const AR_EXC_PIECE_3: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(".ت", MorphemeRole::Stem)
        .with_norm("توفي")
        .with_lemma(".ت")];
const AR_EXC_PIECE_4: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("صلعم", MorphemeRole::Stem)
        .with_norm("صلى الله عليه وسلم")
        .with_lemma("صلعم")];
const AR_EXC_PIECE_5: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("الشـ", MorphemeRole::Stem)
        .with_norm("الشارح")
        .with_lemma("الشـ")];
const AR_EXC_PIECE_6: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("الظـ", MorphemeRole::Stem)
        .with_norm("الظاهر")
        .with_lemma("الظـ")];
const AR_EXC_PIECE_7: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("أيضـ", MorphemeRole::Stem)
        .with_norm("أيضًا")
        .with_lemma("أيضـ")];
const AR_EXC_PIECE_8: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("إلخ", MorphemeRole::Stem)
        .with_norm("إلى آخره")
        .with_lemma("إلخ")];
const AR_EXC_PIECE_9: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("اهـ", MorphemeRole::Stem)
        .with_norm("انتهى")
        .with_lemma("اهـ")];
const AR_EXC_PIECE_10: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("د.", MorphemeRole::Stem)
        .with_norm("دكتور")
        .with_lemma("د.")];
const AR_EXC_PIECE_11: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("أ.د", MorphemeRole::Stem)
        .with_norm("أستاذ دكتور")
        .with_lemma("أ.د")];
const AR_EXC_PIECE_12: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("أ.", MorphemeRole::Stem)
        .with_norm("أستاذ")
        .with_lemma("أ.")];
const AR_EXC_PIECE_13: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ب.", MorphemeRole::Stem)
        .with_norm("بروفيسور")
        .with_lemma("ب.")];
const AR_EXC_PIECE_14: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ت.", MorphemeRole::Stem)
        .with_norm("تلفون")
        .with_lemma("ت.")];
const AR_EXC_PIECE_15: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ص.ب", MorphemeRole::Stem)
        .with_norm("صندوق بريد")
        .with_lemma("ص.ب")];

/// Sixteen safe `spaCy` v3.8.21 Arabic abbreviations (excluding spaced and Hadith pronoun homographs).
pub(crate) const AR_EXCEPTIONS: &[StaticWordException] = &[
    StaticWordException::unit("ق.م", AR_EXC_PIECE_0, false, "AR_ABBR"),
    StaticWordException::unit(".م", AR_EXC_PIECE_1, false, "AR_ABBR"),
    StaticWordException::unit(".هـ", AR_EXC_PIECE_2, false, "AR_ABBR"),
    StaticWordException::unit(".ت", AR_EXC_PIECE_3, false, "AR_ABBR"),
    StaticWordException::unit("صلعم", AR_EXC_PIECE_4, false, "AR_ABBR"),
    StaticWordException::unit("الشـ", AR_EXC_PIECE_5, false, "AR_ABBR"),
    StaticWordException::unit("الظـ", AR_EXC_PIECE_6, false, "AR_ABBR"),
    StaticWordException::unit("أيضـ", AR_EXC_PIECE_7, false, "AR_ABBR"),
    StaticWordException::unit("إلخ", AR_EXC_PIECE_8, false, "AR_ABBR"),
    StaticWordException::unit("اهـ", AR_EXC_PIECE_9, false, "AR_ABBR"),
    StaticWordException::unit("د.", AR_EXC_PIECE_10, false, "AR_ABBR"),
    StaticWordException::unit("أ.د", AR_EXC_PIECE_11, false, "AR_ABBR"),
    StaticWordException::unit("أ.", AR_EXC_PIECE_12, false, "AR_ABBR"),
    StaticWordException::unit("ب.", AR_EXC_PIECE_13, false, "AR_ABBR"),
    StaticWordException::unit("ت.", AR_EXC_PIECE_14, false, "AR_ABBR"),
    StaticWordException::unit("ص.ب", AR_EXC_PIECE_15, false, "AR_ABBR"),
];

/// Sorted `spaCy` v3.8.21 Arabic (`ar`) stop-word inventory (`381` unique entries).
pub const AR_STOP_WORDS: &[&str] = &[
    "آل",
    "آه",
    "آها",
    "آي",
    "أبو",
    "أثناء",
    "أحد",
    "أصبح",
    "أضحى",
    "أف",
    "أقل",
    "أكثر",
    "ألا",
    "أم",
    "أما",
    "أمام",
    "أمسى",
    "أن",
    "أنا",
    "أنت",
    "أنتم",
    "أنتما",
    "أنتن",
    "أنه",
    "أنى",
    "أو",
    "أولئك",
    "أولاء",
    "أوه",
    "أي",
    "أين",
    "أينما",
    "أيها",
    "إذ",
    "إذا",
    "إذما",
    "إذن",
    "إلا",
    "إلى",
    "إلي",
    "إليك",
    "إليكم",
    "إليكما",
    "إليكن",
    "إما",
    "إن",
    "إنا",
    "إنما",
    "إنه",
    "إي",
    "إيه",
    "ابن",
    "اذا",
    "اصبح",
    "اضحى",
    "الا",
    "التي",
    "الحالي",
    "الذى",
    "الذي",
    "الذين",
    "اللائي",
    "اللاتي",
    "اللتان",
    "اللتي",
    "اللتيا",
    "اللتين",
    "اللذان",
    "اللذين",
    "اللواتي",
    "الى",
    "الي",
    "اليه",
    "اليها",
    "اليوم",
    "اما",
    "امسى",
    "ان",
    "انه",
    "انهم",
    "او",
    "اول",
    "اي",
    "ايضا",
    "بإن",
    "بات",
    "باللتي",
    "بتلك",
    "بحيث",
    "بخ",
    "بد",
    "بدلا",
    "بذلك",
    "بس",
    "بعد",
    "بعض",
    "بك",
    "بكم",
    "بكما",
    "بكن",
    "بل",
    "بلا",
    "بلى",
    "بما",
    "بماذا",
    "بمن",
    "بنا",
    "به",
    "بها",
    "بهذا",
    "بهذه",
    "بهم",
    "بهما",
    "بهن",
    "بي",
    "بيد",
    "بين",
    "بينما",
    "بيننا",
    "بينهم",
    "بينهن",
    "تحت",
    "تكون",
    "تلك",
    "تلكم",
    "تلكما",
    "ته",
    "تي",
    "تين",
    "تينك",
    "ثم",
    "ثمة",
    "جدا",
    "حاشا",
    "حبذا",
    "حتى",
    "حول",
    "حيث",
    "حيثما",
    "حين",
    "خلا",
    "دون",
    "ذا",
    "ذات",
    "ذاك",
    "ذان",
    "ذانك",
    "ذلك",
    "ذلكم",
    "ذلكما",
    "ذلكن",
    "ذه",
    "ذو",
    "ذوا",
    "ذواتا",
    "ذواتي",
    "ذي",
    "ذين",
    "ذينك",
    "ريث",
    "ستكون",
    "سوف",
    "سوى",
    "شتان",
    "صار",
    "ضد",
    "ضمن",
    "ظل",
    "عدا",
    "عسى",
    "عل",
    "على",
    "علي",
    "عليك",
    "عليه",
    "عليها",
    "عما",
    "عن",
    "عند",
    "عنه",
    "عنها",
    "غير",
    "فإذا",
    "فإن",
    "فاللتي",
    "فانه",
    "فقد",
    "فقط",
    "فكان",
    "فلا",
    "فمن",
    "فهو",
    "في",
    "فيم",
    "فيما",
    "فيه",
    "فيها",
    "فيهم",
    "قال",
    "قالت",
    "قبل",
    "قد",
    "كأن",
    "كأنما",
    "كأي",
    "كأين",
    "كان",
    "كانت",
    "كذا",
    "كذلك",
    "كل",
    "كلا",
    "كلاهما",
    "كلتا",
    "كلما",
    "كليكما",
    "كليهما",
    "كم",
    "كما",
    "كي",
    "كيت",
    "كيف",
    "كيفما",
    "لأن",
    "لئن",
    "لا",
    "لازال",
    "لاسيما",
    "لايزال",
    "لدى",
    "لدي",
    "لذا",
    "لذلك",
    "لست",
    "لستم",
    "لستما",
    "لستن",
    "لسن",
    "لسنا",
    "لسوف",
    "لعل",
    "لقد",
    "لك",
    "لكم",
    "لكما",
    "لكن",
    "لكنما",
    "لكنه",
    "لكي",
    "لكيلا",
    "لم",
    "لما",
    "لماذا",
    "لن",
    "لنا",
    "له",
    "لها",
    "لهذا",
    "لهم",
    "لهما",
    "لهن",
    "لو",
    "لولا",
    "لوما",
    "لي",
    "ليت",
    "ليس",
    "ليسا",
    "ليست",
    "ليستا",
    "ليسوا",
    "ما",
    "ماانفك",
    "مابرح",
    "ماذا",
    "مازال",
    "مافتئ",
    "مايزال",
    "متى",
    "مثل",
    "مثلا",
    "مذ",
    "مساء",
    "مع",
    "معه",
    "مما",
    "ممن",
    "من",
    "منذ",
    "منه",
    "منها",
    "مه",
    "مهما",
    "نحن",
    "نحو",
    "نعم",
    "هؤلاء",
    "ها",
    "هاتان",
    "هاته",
    "هاتي",
    "هاتين",
    "هاك",
    "هاهنا",
    "هذا",
    "هذان",
    "هذه",
    "هذي",
    "هذين",
    "هكذا",
    "هل",
    "هلا",
    "هم",
    "هما",
    "هن",
    "هنا",
    "هناك",
    "هنالك",
    "هو",
    "هي",
    "هيا",
    "هيت",
    "هيهات",
    "و",
    "وأبو",
    "وأثناء",
    "وأن",
    "وإذ",
    "وإذا",
    "وإن",
    "واذا",
    "والتي",
    "والذي",
    "والذين",
    "واللتي",
    "والى",
    "وان",
    "وايضا",
    "وبما",
    "وبين",
    "وبينما",
    "وبينهم",
    "وثي",
    "وسوف",
    "وعلى",
    "وفي",
    "وقبل",
    "وقد",
    "وكان",
    "وكانت",
    "وكذلك",
    "وكل",
    "ولا",
    "ولايزال",
    "ولذا",
    "ولسوف",
    "ولعل",
    "ولقد",
    "ولكن",
    "ولم",
    "ولما",
    "ولماذا",
    "وله",
    "ولهذا",
    "ولو",
    "وليس",
    "وليست",
    "وما",
    "وماذا",
    "ومع",
    "ومن",
    "ومنها",
    "وهذا",
    "وهل",
    "وهو",
    "وهي",
    "يا",
    "يكون",
    "يلي",
    "يمكن",
    "يوم",
];

const AR_NUM_AND_ORDINAL_WORDS: &[&str] = &[
    "آلاف",
    "أربعة",
    "أربعه",
    "أربعون",
    "أربعين",
    "أول",
    "إثنان",
    "اثنان",
    "اربعون",
    "اربعين",
    "الف",
    "اول",
    "تاسع",
    "تسعة",
    "تسعه",
    "تسعون",
    "تسعين",
    "ثالث",
    "ثامن",
    "ثان",
    "ثاني",
    "ثلاثة",
    "ثلاثمائة",
    "ثلاثه",
    "ثلاثون",
    "ثلاثين",
    "ثمانون",
    "ثمانية",
    "ثمانين",
    "ثمانيه",
    "حاد",
    "خامس",
    "خمسة",
    "خمسمائة",
    "خمسه",
    "خمسون",
    "خمسين",
    "رابع",
    "سابع",
    "سادس",
    "سبعة",
    "سبعمائة",
    "سبعه",
    "سبعون",
    "سبعين",
    "ستة",
    "سته",
    "ستون",
    "ستين",
    "صفر",
    "عاشر",
    "عشرة",
    "عشره",
    "عشرون",
    "عشرين",
    "مائتان",
    "مائتين",
    "ملايين",
    "مليار",
    "مليارات",
    "مليون",
    "واحد",
];

/// Canonicalizes Arabic Presentation Forms-B and strips Tashkeel/Tatweel for lexical comparisons.
pub(crate) fn canonicalize_ar_num_token(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if AR_CHAR_DELETIONS.binary_search(&ch).is_ok() {
            continue;
        }
        if let Ok(idx) = AR_CHAR_REPLACEMENTS.binary_search_by_key(&ch, |&(src, _)| src) {
            out.push_str(AR_CHAR_REPLACEMENTS[idx].1);
        } else {
            out.push(ch);
        }
    }
    out
}

/// Evaluates `LIKE_NUM` for Arabic (`ar`) tokens across ASCII, Arabic-Indic (`٠`–`٩`),
/// Extended Arabic-Indic (`۰`–`۹`) digits, fractions, and presentation-normalized number words.
#[must_use]
pub fn ar_like_num(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let unsigned = trimmed
        .strip_prefix(['+', '-', '\u{00B1}', '~'])
        .unwrap_or(trimmed);
    if unsigned.is_empty() {
        return false;
    }

    if let Some((num, denom)) = unsigned.split_once('/')
        && !denom.contains('/')
        && is_arabic_or_ascii_digits(num)
        && is_arabic_or_ascii_digits(denom)
    {
        return true;
    }

    let compact: String = unsigned
        .chars()
        .filter(|&c| !matches!(c, ',' | '.' | '\u{066B}' | '\u{066C}'))
        .collect();
    if is_arabic_or_ascii_digits(&compact) {
        return true;
    }

    let canon = canonicalize_ar_num_token(trimmed);
    AR_NUM_AND_ORDINAL_WORDS
        .binary_search(&canon.as_str())
        .is_ok()
}

fn is_arabic_or_ascii_digits(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            c.is_ascii_digit() || matches!(c, '\u{0660}'..='\u{0669}' | '\u{06F0}'..='\u{06F9}')
        })
}
