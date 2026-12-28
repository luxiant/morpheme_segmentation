//! Hungarian (`hu`) lexical tables: `STOP_WORDS`, clean-room `hu_like_num`, and 632 `spaCy`
//! v3.8.21 (`MIT`) abbreviation and temperature exceptions.

use crate::engines::affix_fst::{MorphemeRole, StaticExceptionPiece, StaticWordException};

// DD:DQ-65 — Bind spaCy Hungarian STOP_WORDS (219), 632 abbreviation/temperature exceptions, and clean-room hu_like_num.

/// Canonical `spaCy` v3.8.21 (`MIT`) Hungarian stop-word list (`219` unique entries).
pub const HU_STOP_WORDS: &[&str] = &[
    "a",
    "abban",
    "ahhoz",
    "ahogy",
    "ahol",
    "aki",
    "akik",
    "akkor",
    "akár",
    "alatt",
    "amely",
    "amelyek",
    "amelyekben",
    "amelyeket",
    "amelyet",
    "amelynek",
    "ami",
    "amikor",
    "amit",
    "amolyan",
    "amíg",
    "annak",
    "arra",
    "arról",
    "az",
    "azok",
    "azon",
    "azonban",
    "azt",
    "aztán",
    "azután",
    "azzal",
    "azért",
    "be",
    "belül",
    "benne",
    "bár",
    "cikk",
    "cikkek",
    "cikkeket",
    "csak",
    "de",
    "e",
    "ebben",
    "eddig",
    "egy",
    "egyes",
    "egyetlen",
    "egyik",
    "egyre",
    "egyéb",
    "egész",
    "ehhez",
    "ekkor",
    "el",
    "ellen",
    "elo",
    "eloször",
    "elott",
    "elso",
    "elég",
    "előtt",
    "emilyen",
    "ennek",
    "erre",
    "ez",
    "ezek",
    "ezen",
    "ezt",
    "ezzel",
    "ezért",
    "fel",
    "felé",
    "ha",
    "hanem",
    "hiszen",
    "hogy",
    "hogyan",
    "hát",
    "ide",
    "igen",
    "ill",
    "ill.",
    "illetve",
    "ilyen",
    "ilyenkor",
    "inkább",
    "is",
    "ismét",
    "ison",
    "itt",
    "jobban",
    "jó",
    "jól",
    "kell",
    "kellett",
    "keressünk",
    "keresztül",
    "ki",
    "kívül",
    "között",
    "közül",
    "le",
    "legalább",
    "legyen",
    "lehet",
    "lehetett",
    "lenne",
    "lenni",
    "lesz",
    "lett",
    "ma",
    "maga",
    "magát",
    "majd",
    "meg",
    "mellett",
    "mely",
    "melyek",
    "mert",
    "mi",
    "miatt",
    "mikor",
    "milyen",
    "minden",
    "mindenki",
    "mindent",
    "mindig",
    "mint",
    "mintha",
    "mit",
    "mivel",
    "miért",
    "mondta",
    "most",
    "már",
    "más",
    "másik",
    "még",
    "míg",
    "nagy",
    "nagyobb",
    "nagyon",
    "ne",
    "nekem",
    "neki",
    "nem",
    "nincs",
    "néha",
    "néhány",
    "nélkül",
    "o",
    "oda",
    "ok",
    "oket",
    "olyan",
    "ott",
    "pedig",
    "persze",
    "például",
    "rá",
    "s",
    "saját",
    "sem",
    "semmi",
    "sok",
    "sokat",
    "sokkal",
    "stb.",
    "szemben",
    "szerint",
    "szinte",
    "számára",
    "szét",
    "talán",
    "te",
    "tehát",
    "teljes",
    "ti",
    "tovább",
    "továbbá",
    "több",
    "túl",
    "ugyanis",
    "utolsó",
    "után",
    "utána",
    "vagy",
    "vagyis",
    "vagyok",
    "valaki",
    "valami",
    "valamint",
    "való",
    "van",
    "vannak",
    "vele",
    "vissza",
    "viszont",
    "volna",
    "volt",
    "voltak",
    "voltam",
    "voltunk",
    "által",
    "általában",
    "át",
    "én",
    "éppen",
    "és",
    "így",
    "ön",
    "össze",
    "úgy",
    "új",
    "újabb",
    "újra",
    "ő",
    "őket",
];

const HU_CARDINAL_STEMS: &[&str] = &[
    "nulla",
    "zéró",
    "egy",
    "kettő",
    "két",
    "három",
    "négy",
    "öt",
    "hat",
    "hét",
    "nyolc",
    "kilenc",
    "tíz",
    "tizenegy",
    "tizenkettő",
    "tizenkét",
    "tizenhárom",
    "tizennégy",
    "tizenöt",
    "tizenhat",
    "tizenhét",
    "tizennyolc",
    "tizenkilenc",
    "húsz",
    "huszonegy",
    "huszonkettő",
    "huszonkét",
    "huszonhárom",
    "huszonnégy",
    "huszonöt",
    "huszonhat",
    "huszonhét",
    "huszonnyolc",
    "huszonkilenc",
    "harminc",
    "negyven",
    "ötven",
    "hatvan",
    "hetven",
    "nyolcvan",
    "kilencven",
    "száz",
    "ezer",
    "millió",
    "milliárd",
    "billió",
    "trillió",
];

const HU_ORDINAL_WORDS: &[&str] = &[
    "első",
    "második",
    "harmadik",
    "negyedik",
    "ötödik",
    "hatodik",
    "hetedik",
    "nyolcadik",
    "kilencedik",
    "tizedik",
    "tizenegyedik",
    "tizenkettedik",
    "tizenharmadik",
    "tizennegyedik",
    "tizenötödik",
    "tizenhatodik",
    "tizenhetedik",
    "tizennyolcadik",
    "tizenkilencedik",
    "huszadik",
    "harmincadik",
    "negyvenedik",
    "ötvenedik",
    "hatvanadik",
    "hetvenedik",
    "nyolcvanadik",
    "kilencvenedik",
    "századik",
    "ezredik",
    "milliomodik",
    "milliárdodik",
];

fn is_compound_hu_numeral(mut rest: &str) -> bool {
    let mut parts = 0usize;
    while !rest.is_empty() {
        let mut best_len = 0usize;
        for &piece in HU_CARDINAL_STEMS.iter().chain(HU_ORDINAL_WORDS.iter()) {
            if piece != "nulla"
                && piece != "zéró"
                && rest.starts_with(piece)
                && piece.len() > best_len
            {
                best_len = piece.len();
            }
        }
        if best_len == 0 {
            return false;
        }
        rest = &rest[best_len..];
        parts += 1;
    }
    parts >= 2
}

/// Clean-room Hungarian `LIKE_NUM` evaluator supporting integers, decimals, ordinal dots (`15.`),
/// fractions, hyphenated numeric ordinals (`5-dik`, `15.-ik`), and standard Hungarian numerals.
#[must_use]
pub fn hu_like_num(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let mut s = text;
    for prefix in ["+", "-", "±", "~"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    let low_raw = s.to_lowercase();
    for ord_suf in ["-dik", "-adik", "-edik", "-ödik", "-ik"] {
        if let Some(head) = low_raw.strip_suffix(ord_suf) {
            let digits: String = head.chars().filter(|&c| c != '.' && c != ',').collect();
            if !digits.is_empty() && digits.chars().all(char::is_numeric) {
                return true;
            }
        }
    }
    let cleaned: String = s.chars().filter(|&c| c != '.' && c != ',').collect();
    if cleaned.is_empty() {
        return false;
    }
    if cleaned.chars().all(char::is_numeric) {
        return true;
    }
    if let Some((num, denom)) = cleaned.split_once('/')
        && !num.is_empty()
        && !denom.is_empty()
        && !denom.contains('/')
        && num.chars().all(char::is_numeric)
        && denom.chars().all(char::is_numeric)
    {
        return true;
    }
    let low = cleaned.to_lowercase();
    HU_CARDINAL_STEMS.contains(&low.as_str())
        || HU_ORDINAL_WORDS.contains(&low.as_str())
        || is_compound_hu_numeral(&low)
}

const HU_EXC_PIECES_0: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(*_*)", MorphemeRole::Stem).with_lemma("(*_*)")];
const HU_EXC_PIECES_1: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(-8", MorphemeRole::Stem).with_lemma("(-8")];
const HU_EXC_PIECES_2: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(-:", MorphemeRole::Stem).with_lemma("(-:")];
const HU_EXC_PIECES_3: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(-;", MorphemeRole::Stem).with_lemma("(-;")];
const HU_EXC_PIECES_4: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(-_-)", MorphemeRole::Stem).with_lemma("(-_-)")];
const HU_EXC_PIECES_5: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(._.)", MorphemeRole::Stem).with_lemma("(._.)")];
const HU_EXC_PIECES_6: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(:", MorphemeRole::Stem).with_lemma("(:")];
const HU_EXC_PIECES_7: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(;", MorphemeRole::Stem).with_lemma("(;")];
const HU_EXC_PIECES_8: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(=", MorphemeRole::Stem).with_lemma("(=")];
const HU_EXC_PIECES_9: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(>_<)", MorphemeRole::Stem).with_lemma("(>_<)")];
const HU_EXC_PIECES_10: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(^_^)", MorphemeRole::Stem).with_lemma("(^_^)")];
const HU_EXC_PIECES_11: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(o:", MorphemeRole::Stem).with_lemma("(o:")];
const HU_EXC_PIECES_12: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(¬_¬)", MorphemeRole::Stem).with_lemma("(¬_¬)")];
const HU_EXC_PIECES_13: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(ಠ_ಠ)", MorphemeRole::Stem).with_lemma("(ಠ_ಠ)")];
const HU_EXC_PIECES_14: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(╯°□°）╯︵┻━┻", MorphemeRole::Stem).with_lemma("(╯°□°）╯︵┻━┻")];
const HU_EXC_PIECES_15: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(")-:", MorphemeRole::Stem).with_lemma(")-:")];
const HU_EXC_PIECES_16: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("):", MorphemeRole::Stem).with_lemma("):")];
const HU_EXC_PIECES_17: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("-_-", MorphemeRole::Stem).with_lemma("-_-")];
const HU_EXC_PIECES_18: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("-__-", MorphemeRole::Stem).with_lemma("-__-")];
const HU_EXC_PIECES_19: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("-e", MorphemeRole::Enclitic).with_lemma("-e")];
const HU_EXC_PIECES_20: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("._.", MorphemeRole::Stem).with_lemma("._.")];
const HU_EXC_PIECES_21: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("0.0", MorphemeRole::Stem).with_lemma("0.0")];
const HU_EXC_PIECES_22: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("0.o", MorphemeRole::Stem).with_lemma("0.o")];
const HU_EXC_PIECES_23: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("0_0", MorphemeRole::Stem).with_lemma("0_0")];
const HU_EXC_PIECES_24: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("0_o", MorphemeRole::Stem).with_lemma("0_o")];
const HU_EXC_PIECES_25: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("8)", MorphemeRole::Stem).with_lemma("8)")];
const HU_EXC_PIECES_26: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("8-)", MorphemeRole::Stem).with_lemma("8-)")];
const HU_EXC_PIECES_27: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("8-D", MorphemeRole::Stem).with_lemma("8-D")];
const HU_EXC_PIECES_28: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("8D", MorphemeRole::Stem).with_lemma("8D")];
const HU_EXC_PIECES_29: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":'(", MorphemeRole::Stem).with_lemma(":'(")];
const HU_EXC_PIECES_30: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":')", MorphemeRole::Stem).with_lemma(":')")];
const HU_EXC_PIECES_31: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":'-(", MorphemeRole::Stem).with_lemma(":'-(")];
const HU_EXC_PIECES_32: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":'-)", MorphemeRole::Stem).with_lemma(":'-)")];
const HU_EXC_PIECES_33: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":(", MorphemeRole::Stem).with_lemma(":(")];
const HU_EXC_PIECES_34: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":((", MorphemeRole::Stem).with_lemma(":((")];
const HU_EXC_PIECES_35: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":(((", MorphemeRole::Stem).with_lemma(":(((")];
const HU_EXC_PIECES_36: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":()", MorphemeRole::Stem).with_lemma(":()")];
const HU_EXC_PIECES_37: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":)", MorphemeRole::Stem).with_lemma(":)")];
const HU_EXC_PIECES_38: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":))", MorphemeRole::Stem).with_lemma(":))")];
const HU_EXC_PIECES_39: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":)))", MorphemeRole::Stem).with_lemma(":)))")];
const HU_EXC_PIECES_40: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":*", MorphemeRole::Stem).with_lemma(":*")];
const HU_EXC_PIECES_41: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-(", MorphemeRole::Stem).with_lemma(":-(")];
const HU_EXC_PIECES_42: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-((", MorphemeRole::Stem).with_lemma(":-((")];
const HU_EXC_PIECES_43: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-(((", MorphemeRole::Stem).with_lemma(":-(((")];
const HU_EXC_PIECES_44: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-)", MorphemeRole::Stem).with_lemma(":-)")];
const HU_EXC_PIECES_45: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-))", MorphemeRole::Stem).with_lemma(":-))")];
const HU_EXC_PIECES_46: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-)))", MorphemeRole::Stem).with_lemma(":-)))")];
const HU_EXC_PIECES_47: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-*", MorphemeRole::Stem).with_lemma(":-*")];
const HU_EXC_PIECES_48: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-/", MorphemeRole::Stem).with_lemma(":-/")];
const HU_EXC_PIECES_49: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-0", MorphemeRole::Stem).with_lemma(":-0")];
const HU_EXC_PIECES_50: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-3", MorphemeRole::Stem).with_lemma(":-3")];
const HU_EXC_PIECES_51: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":->", MorphemeRole::Stem).with_lemma(":->")];
const HU_EXC_PIECES_52: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-D", MorphemeRole::Stem).with_lemma(":-D")];
const HU_EXC_PIECES_53: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-O", MorphemeRole::Stem).with_lemma(":-O")];
const HU_EXC_PIECES_54: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-P", MorphemeRole::Stem).with_lemma(":-P")];
const HU_EXC_PIECES_55: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-X", MorphemeRole::Stem).with_lemma(":-X")];
const HU_EXC_PIECES_56: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-]", MorphemeRole::Stem).with_lemma(":-]")];
const HU_EXC_PIECES_57: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-o", MorphemeRole::Stem).with_lemma(":-o")];
const HU_EXC_PIECES_58: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-p", MorphemeRole::Stem).with_lemma(":-p")];
const HU_EXC_PIECES_59: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-x", MorphemeRole::Stem).with_lemma(":-x")];
const HU_EXC_PIECES_60: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-|", MorphemeRole::Stem).with_lemma(":-|")];
const HU_EXC_PIECES_61: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-}", MorphemeRole::Stem).with_lemma(":-}")];
const HU_EXC_PIECES_62: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":/", MorphemeRole::Stem).with_lemma(":/")];
const HU_EXC_PIECES_63: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":0", MorphemeRole::Stem).with_lemma(":0")];
const HU_EXC_PIECES_64: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":1", MorphemeRole::Stem).with_lemma(":1")];
const HU_EXC_PIECES_65: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":3", MorphemeRole::Stem).with_lemma(":3")];
const HU_EXC_PIECES_66: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":>", MorphemeRole::Stem).with_lemma(":>")];
const HU_EXC_PIECES_67: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":D", MorphemeRole::Stem).with_lemma(":D")];
const HU_EXC_PIECES_68: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":O", MorphemeRole::Stem).with_lemma(":O")];
const HU_EXC_PIECES_69: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":P", MorphemeRole::Stem).with_lemma(":P")];
const HU_EXC_PIECES_70: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":X", MorphemeRole::Stem).with_lemma(":X")];
const HU_EXC_PIECES_71: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":]", MorphemeRole::Stem).with_lemma(":]")];
const HU_EXC_PIECES_72: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":o", MorphemeRole::Stem).with_lemma(":o")];
const HU_EXC_PIECES_73: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":o)", MorphemeRole::Stem).with_lemma(":o)")];
const HU_EXC_PIECES_74: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":p", MorphemeRole::Stem).with_lemma(":p")];
const HU_EXC_PIECES_75: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":x", MorphemeRole::Stem).with_lemma(":x")];
const HU_EXC_PIECES_76: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":|", MorphemeRole::Stem).with_lemma(":|")];
const HU_EXC_PIECES_77: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":}", MorphemeRole::Stem).with_lemma(":}")];
const HU_EXC_PIECES_78: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";)", MorphemeRole::Stem).with_lemma(";)")];
const HU_EXC_PIECES_79: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";-)", MorphemeRole::Stem).with_lemma(";-)")];
const HU_EXC_PIECES_80: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";-D", MorphemeRole::Stem).with_lemma(";-D")];
const HU_EXC_PIECES_81: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";D", MorphemeRole::Stem).with_lemma(";D")];
const HU_EXC_PIECES_82: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";_;", MorphemeRole::Stem).with_lemma(";_;")];
const HU_EXC_PIECES_83: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<.<", MorphemeRole::Stem).with_lemma("<.<")];
const HU_EXC_PIECES_84: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("</3", MorphemeRole::Stem).with_lemma("</3")];
const HU_EXC_PIECES_85: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<3", MorphemeRole::Stem).with_lemma("<3")];
const HU_EXC_PIECES_86: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<33", MorphemeRole::Stem).with_lemma("<33")];
const HU_EXC_PIECES_87: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<333", MorphemeRole::Stem).with_lemma("<333")];
const HU_EXC_PIECES_88: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<space>", MorphemeRole::Stem).with_lemma("<space>")];
const HU_EXC_PIECES_89: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=(", MorphemeRole::Stem).with_lemma("=(")];
const HU_EXC_PIECES_90: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=)", MorphemeRole::Stem).with_lemma("=)")];
const HU_EXC_PIECES_91: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=/", MorphemeRole::Stem).with_lemma("=/")];
const HU_EXC_PIECES_92: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=3", MorphemeRole::Stem).with_lemma("=3")];
const HU_EXC_PIECES_93: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=D", MorphemeRole::Stem).with_lemma("=D")];
const HU_EXC_PIECES_94: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=[", MorphemeRole::Stem).with_lemma("=[")];
const HU_EXC_PIECES_95: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=]", MorphemeRole::Stem).with_lemma("=]")];
const HU_EXC_PIECES_96: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=|", MorphemeRole::Stem).with_lemma("=|")];
const HU_EXC_PIECES_97: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(">.<", MorphemeRole::Stem).with_lemma(">.<")];
const HU_EXC_PIECES_98: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(">.>", MorphemeRole::Stem).with_lemma(">.>")];
const HU_EXC_PIECES_99: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(">:(", MorphemeRole::Stem).with_lemma(">:(")];
const HU_EXC_PIECES_100: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(">:o", MorphemeRole::Stem).with_lemma(">:o")];
const HU_EXC_PIECES_101: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("><(((*>", MorphemeRole::Stem).with_lemma("><(((*>")];
const HU_EXC_PIECES_102: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("@_@", MorphemeRole::Stem).with_lemma("@_@")];
const HU_EXC_PIECES_103: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("A.", MorphemeRole::Stem).with_lemma("A.")];
const HU_EXC_PIECES_104: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("AG.", MorphemeRole::Stem).with_lemma("AG.")];
const HU_EXC_PIECES_105: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("AkH.", MorphemeRole::Stem).with_lemma("AkH.")];
const HU_EXC_PIECES_106: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Aö.", MorphemeRole::Stem).with_lemma("Aö.")];
const HU_EXC_PIECES_107: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("B.", MorphemeRole::Stem).with_lemma("B.")];
const HU_EXC_PIECES_108: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("B.CS.", MorphemeRole::Stem).with_lemma("B.CS.")];
const HU_EXC_PIECES_109: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("B.S.", MorphemeRole::Stem).with_lemma("B.S.")];
const HU_EXC_PIECES_110: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("B.Sc.", MorphemeRole::Stem).with_lemma("B.Sc.")];
const HU_EXC_PIECES_111: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("B.ú.é.k.", MorphemeRole::Stem).with_lemma("B.ú.é.k.")];
const HU_EXC_PIECES_112: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("BE.", MorphemeRole::Stem).with_lemma("BE.")];
const HU_EXC_PIECES_113: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("BEK.", MorphemeRole::Stem).with_lemma("BEK.")];
const HU_EXC_PIECES_114: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("BSC.", MorphemeRole::Stem).with_lemma("BSC.")];
const HU_EXC_PIECES_115: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("BSc.", MorphemeRole::Stem).with_lemma("BSc.")];
const HU_EXC_PIECES_116: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("BTK.", MorphemeRole::Stem).with_lemma("BTK.")];
const HU_EXC_PIECES_117: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bat.", MorphemeRole::Stem).with_lemma("Bat.")];
const HU_EXC_PIECES_118: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Be.", MorphemeRole::Stem).with_lemma("Be.")];
const HU_EXC_PIECES_119: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bek.", MorphemeRole::Stem).with_lemma("Bek.")];
const HU_EXC_PIECES_120: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bfok.", MorphemeRole::Stem).with_lemma("Bfok.")];
const HU_EXC_PIECES_121: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bk.", MorphemeRole::Stem).with_lemma("Bk.")];
const HU_EXC_PIECES_122: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bp.", MorphemeRole::Stem).with_lemma("Bp.")];
const HU_EXC_PIECES_123: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bros.", MorphemeRole::Stem).with_lemma("Bros.")];
const HU_EXC_PIECES_124: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bt.", MorphemeRole::Stem).with_lemma("Bt.")];
const HU_EXC_PIECES_125: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Btk.", MorphemeRole::Stem).with_lemma("Btk.")];
const HU_EXC_PIECES_126: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Btke.", MorphemeRole::Stem).with_lemma("Btke.")];
const HU_EXC_PIECES_127: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Btét.", MorphemeRole::Stem).with_lemma("Btét.")];
const HU_EXC_PIECES_128: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("C++", MorphemeRole::Stem).with_lemma("C++")];
const HU_EXC_PIECES_129: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("C.", MorphemeRole::Stem).with_lemma("C.")];
const HU_EXC_PIECES_130: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("CSC.", MorphemeRole::Stem).with_lemma("CSC.")];
const HU_EXC_PIECES_131: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Cal.", MorphemeRole::Stem).with_lemma("Cal.")];
const HU_EXC_PIECES_132: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Cg.", MorphemeRole::Stem).with_lemma("Cg.")];
const HU_EXC_PIECES_133: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Cgf.", MorphemeRole::Stem).with_lemma("Cgf.")];
const HU_EXC_PIECES_134: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Cgt.", MorphemeRole::Stem).with_lemma("Cgt.")];
const HU_EXC_PIECES_135: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Cia.", MorphemeRole::Stem).with_lemma("Cia.")];
const HU_EXC_PIECES_136: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Co.", MorphemeRole::Stem).with_lemma("Co.")];
const HU_EXC_PIECES_137: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Colo.", MorphemeRole::Stem).with_lemma("Colo.")];
const HU_EXC_PIECES_138: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Comp.", MorphemeRole::Stem).with_lemma("Comp.")];
const HU_EXC_PIECES_139: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Copr.", MorphemeRole::Stem).with_lemma("Copr.")];
const HU_EXC_PIECES_140: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Corp.", MorphemeRole::Stem).with_lemma("Corp.")];
const HU_EXC_PIECES_141: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Cos.", MorphemeRole::Stem).with_lemma("Cos.")];
const HU_EXC_PIECES_142: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Cs.", MorphemeRole::Stem).with_lemma("Cs.")];
const HU_EXC_PIECES_143: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Csc.", MorphemeRole::Stem).with_lemma("Csc.")];
const HU_EXC_PIECES_144: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Csop.", MorphemeRole::Stem).with_lemma("Csop.")];
const HU_EXC_PIECES_145: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Cstv.", MorphemeRole::Stem).with_lemma("Cstv.")];
const HU_EXC_PIECES_146: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ctv.", MorphemeRole::Stem).with_lemma("Ctv.")];
const HU_EXC_PIECES_147: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ctvr.", MorphemeRole::Stem).with_lemma("Ctvr.")];
const HU_EXC_PIECES_148: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("D.", MorphemeRole::Stem).with_lemma("D.")];
const HU_EXC_PIECES_149: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("DR.", MorphemeRole::Stem).with_lemma("DR.")];
const HU_EXC_PIECES_150: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Dipl.", MorphemeRole::Stem).with_lemma("Dipl.")];
const HU_EXC_PIECES_151: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Dr.", MorphemeRole::Stem).with_lemma("Dr.")];
const HU_EXC_PIECES_152: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Dsz.", MorphemeRole::Stem).with_lemma("Dsz.")];
const HU_EXC_PIECES_153: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Dzs.", MorphemeRole::Stem).with_lemma("Dzs.")];
const HU_EXC_PIECES_154: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("E.", MorphemeRole::Stem).with_lemma("E.")];
const HU_EXC_PIECES_155: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("EK.", MorphemeRole::Stem).with_lemma("EK.")];
const HU_EXC_PIECES_156: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("EU.", MorphemeRole::Stem).with_lemma("EU.")];
const HU_EXC_PIECES_157: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("F.", MorphemeRole::Stem).with_lemma("F.")];
const HU_EXC_PIECES_158: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Fla.", MorphemeRole::Stem).with_lemma("Fla.")];
const HU_EXC_PIECES_159: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Folyt.", MorphemeRole::Stem).with_lemma("Folyt.")];
const HU_EXC_PIECES_160: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Fpk.", MorphemeRole::Stem).with_lemma("Fpk.")];
const HU_EXC_PIECES_161: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Főszerk.", MorphemeRole::Stem).with_lemma("Főszerk.")];
const HU_EXC_PIECES_162: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("G.", MorphemeRole::Stem).with_lemma("G.")];
const HU_EXC_PIECES_163: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("GK.", MorphemeRole::Stem).with_lemma("GK.")];
const HU_EXC_PIECES_164: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("GM.", MorphemeRole::Stem).with_lemma("GM.")];
const HU_EXC_PIECES_165: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Gfv.", MorphemeRole::Stem).with_lemma("Gfv.")];
const HU_EXC_PIECES_166: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Gmk.", MorphemeRole::Stem).with_lemma("Gmk.")];
const HU_EXC_PIECES_167: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Gr.", MorphemeRole::Stem).with_lemma("Gr.")];
const HU_EXC_PIECES_168: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Group.", MorphemeRole::Stem).with_lemma("Group.")];
const HU_EXC_PIECES_169: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Gt.", MorphemeRole::Stem).with_lemma("Gt.")];
const HU_EXC_PIECES_170: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Gy.", MorphemeRole::Stem).with_lemma("Gy.")];
const HU_EXC_PIECES_171: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("H.", MorphemeRole::Stem).with_lemma("H.")];
const HU_EXC_PIECES_172: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("HKsz.", MorphemeRole::Stem).with_lemma("HKsz.")];
const HU_EXC_PIECES_173: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Hmvh.", MorphemeRole::Stem).with_lemma("Hmvh.")];
const HU_EXC_PIECES_174: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("I.", MorphemeRole::Stem).with_lemma("I.")];
const HU_EXC_PIECES_175: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ifj.", MorphemeRole::Stem).with_lemma("Ifj.")];
const HU_EXC_PIECES_176: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Inc.", MorphemeRole::Stem).with_lemma("Inc.")];
const HU_EXC_PIECES_177: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Inform.", MorphemeRole::Stem).with_lemma("Inform.")];
const HU_EXC_PIECES_178: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Int.", MorphemeRole::Stem).with_lemma("Int.")];
const HU_EXC_PIECES_179: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("J.", MorphemeRole::Stem).with_lemma("J.")];
const HU_EXC_PIECES_180: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Jr.", MorphemeRole::Stem).with_lemma("Jr.")];
const HU_EXC_PIECES_181: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Jv.", MorphemeRole::Stem).with_lemma("Jv.")];
const HU_EXC_PIECES_182: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("K.", MorphemeRole::Stem).with_lemma("K.")];
const HU_EXC_PIECES_183: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("K.m.f.", MorphemeRole::Stem).with_lemma("K.m.f.")];
const HU_EXC_PIECES_184: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("KB.", MorphemeRole::Stem).with_lemma("KB.")];
const HU_EXC_PIECES_185: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("KER.", MorphemeRole::Stem).with_lemma("KER.")];
const HU_EXC_PIECES_186: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("KFT.", MorphemeRole::Stem).with_lemma("KFT.")];
const HU_EXC_PIECES_187: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("KRT.", MorphemeRole::Stem).with_lemma("KRT.")];
const HU_EXC_PIECES_188: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kb.", MorphemeRole::Stem).with_lemma("Kb.")];
const HU_EXC_PIECES_189: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ker.", MorphemeRole::Stem).with_lemma("Ker.")];
const HU_EXC_PIECES_190: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kft.", MorphemeRole::Stem).with_lemma("Kft.")];
const HU_EXC_PIECES_191: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kg.", MorphemeRole::Stem).with_lemma("Kg.")];
const HU_EXC_PIECES_192: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kht.", MorphemeRole::Stem).with_lemma("Kht.")];
const HU_EXC_PIECES_193: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kkt.", MorphemeRole::Stem).with_lemma("Kkt.")];
const HU_EXC_PIECES_194: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kong.", MorphemeRole::Stem).with_lemma("Kong.")];
const HU_EXC_PIECES_195: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Korm.", MorphemeRole::Stem).with_lemma("Korm.")];
const HU_EXC_PIECES_196: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kr.", MorphemeRole::Stem).with_lemma("Kr.")];
const HU_EXC_PIECES_197: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kr.e.", MorphemeRole::Stem).with_lemma("Kr.e.")];
const HU_EXC_PIECES_198: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kr.u.", MorphemeRole::Stem).with_lemma("Kr.u.")];
const HU_EXC_PIECES_199: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Krt.", MorphemeRole::Stem).with_lemma("Krt.")];
const HU_EXC_PIECES_200: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("L.", MorphemeRole::Stem).with_lemma("L.")];
const HU_EXC_PIECES_201: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("LB.", MorphemeRole::Stem).with_lemma("LB.")];
const HU_EXC_PIECES_202: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Llc.", MorphemeRole::Stem).with_lemma("Llc.")];
const HU_EXC_PIECES_203: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ltd.", MorphemeRole::Stem).with_lemma("Ltd.")];
const HU_EXC_PIECES_204: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("M.", MorphemeRole::Stem).with_lemma("M.")];
const HU_EXC_PIECES_205: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("M.A.", MorphemeRole::Stem).with_lemma("M.A.")];
const HU_EXC_PIECES_206: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("M.S.", MorphemeRole::Stem).with_lemma("M.S.")];
const HU_EXC_PIECES_207: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("M.SC.", MorphemeRole::Stem).with_lemma("M.SC.")];
const HU_EXC_PIECES_208: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("M.Sc.", MorphemeRole::Stem).with_lemma("M.Sc.")];
const HU_EXC_PIECES_209: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("MA.", MorphemeRole::Stem).with_lemma("MA.")];
const HU_EXC_PIECES_210: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("MH.", MorphemeRole::Stem).with_lemma("MH.")];
const HU_EXC_PIECES_211: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("MSC.", MorphemeRole::Stem).with_lemma("MSC.")];
const HU_EXC_PIECES_212: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("MSc.", MorphemeRole::Stem).with_lemma("MSc.")];
const HU_EXC_PIECES_213: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Mass.", MorphemeRole::Stem).with_lemma("Mass.")];
const HU_EXC_PIECES_214: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Max.", MorphemeRole::Stem).with_lemma("Max.")];
const HU_EXC_PIECES_215: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Mlle.", MorphemeRole::Stem).with_lemma("Mlle.")];
const HU_EXC_PIECES_216: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Mme.", MorphemeRole::Stem).with_lemma("Mme.")];
const HU_EXC_PIECES_217: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Mo.", MorphemeRole::Stem).with_lemma("Mo.")];
const HU_EXC_PIECES_218: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Mr.", MorphemeRole::Stem).with_lemma("Mr.")];
const HU_EXC_PIECES_219: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Mrs.", MorphemeRole::Stem).with_lemma("Mrs.")];
const HU_EXC_PIECES_220: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ms.", MorphemeRole::Stem).with_lemma("Ms.")];
const HU_EXC_PIECES_221: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Mt.", MorphemeRole::Stem).with_lemma("Mt.")];
const HU_EXC_PIECES_222: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("N.", MorphemeRole::Stem).with_lemma("N.")];
const HU_EXC_PIECES_223: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("N.N.", MorphemeRole::Stem).with_lemma("N.N.")];
const HU_EXC_PIECES_224: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("NB.", MorphemeRole::Stem).with_lemma("NB.")];
const HU_EXC_PIECES_225: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("NBr.", MorphemeRole::Stem).with_lemma("NBr.")];
const HU_EXC_PIECES_226: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Nat.", MorphemeRole::Stem).with_lemma("Nat.")];
const HU_EXC_PIECES_227: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("No.", MorphemeRole::Stem).with_lemma("No.")];
const HU_EXC_PIECES_228: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Nr.", MorphemeRole::Stem).with_lemma("Nr.")];
const HU_EXC_PIECES_229: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ny.", MorphemeRole::Stem).with_lemma("Ny.")];
const HU_EXC_PIECES_230: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Nyh.", MorphemeRole::Stem).with_lemma("Nyh.")];
const HU_EXC_PIECES_231: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Nyr.", MorphemeRole::Stem).with_lemma("Nyr.")];
const HU_EXC_PIECES_232: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Nyrt.", MorphemeRole::Stem).with_lemma("Nyrt.")];
const HU_EXC_PIECES_233: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("O.", MorphemeRole::Stem).with_lemma("O.")];
const HU_EXC_PIECES_234: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("O.O", MorphemeRole::Stem).with_lemma("O.O")];
const HU_EXC_PIECES_235: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("O.o", MorphemeRole::Stem).with_lemma("O.o")];
const HU_EXC_PIECES_236: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("OJ.", MorphemeRole::Stem).with_lemma("OJ.")];
const HU_EXC_PIECES_237: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("O_O", MorphemeRole::Stem).with_lemma("O_O")];
const HU_EXC_PIECES_238: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("O_o", MorphemeRole::Stem).with_lemma("O_o")];
const HU_EXC_PIECES_239: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Op.", MorphemeRole::Stem).with_lemma("Op.")];
const HU_EXC_PIECES_240: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("P.", MorphemeRole::Stem).with_lemma("P.")];
const HU_EXC_PIECES_241: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("P.H.", MorphemeRole::Stem).with_lemma("P.H.")];
const HU_EXC_PIECES_242: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("P.S.", MorphemeRole::Stem).with_lemma("P.S.")];
const HU_EXC_PIECES_243: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("PH.D.", MorphemeRole::Stem).with_lemma("PH.D.")];
const HU_EXC_PIECES_244: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("PHD.", MorphemeRole::Stem).with_lemma("PHD.")];
const HU_EXC_PIECES_245: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("PROF.", MorphemeRole::Stem).with_lemma("PROF.")];
const HU_EXC_PIECES_246: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Pf.", MorphemeRole::Stem).with_lemma("Pf.")];
const HU_EXC_PIECES_247: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ph.D", MorphemeRole::Stem).with_lemma("Ph.D")];
const HU_EXC_PIECES_248: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("PhD.", MorphemeRole::Stem).with_lemma("PhD.")];
const HU_EXC_PIECES_249: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Pk.", MorphemeRole::Stem).with_lemma("Pk.")];
const HU_EXC_PIECES_250: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Pl.", MorphemeRole::Stem).with_lemma("Pl.")];
const HU_EXC_PIECES_251: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Plc.", MorphemeRole::Stem).with_lemma("Plc.")];
const HU_EXC_PIECES_252: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Pp.", MorphemeRole::Stem).with_lemma("Pp.")];
const HU_EXC_PIECES_253: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Proc.", MorphemeRole::Stem).with_lemma("Proc.")];
const HU_EXC_PIECES_254: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Prof.", MorphemeRole::Stem).with_lemma("Prof.")];
const HU_EXC_PIECES_255: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ptk.", MorphemeRole::Stem).with_lemma("Ptk.")];
const HU_EXC_PIECES_256: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("R.", MorphemeRole::Stem).with_lemma("R.")];
const HU_EXC_PIECES_257: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("RT.", MorphemeRole::Stem).with_lemma("RT.")];
const HU_EXC_PIECES_258: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Rer.", MorphemeRole::Stem).with_lemma("Rer.")];
const HU_EXC_PIECES_259: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Rt.", MorphemeRole::Stem).with_lemma("Rt.")];
const HU_EXC_PIECES_260: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("S.", MorphemeRole::Stem).with_lemma("S.")];
const HU_EXC_PIECES_261: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("S.B.", MorphemeRole::Stem).with_lemma("S.B.")];
const HU_EXC_PIECES_262: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("SZOLG.", MorphemeRole::Stem).with_lemma("SZOLG.")];
const HU_EXC_PIECES_263: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Salg.", MorphemeRole::Stem).with_lemma("Salg.")];
const HU_EXC_PIECES_264: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Sch.", MorphemeRole::Stem).with_lemma("Sch.")];
const HU_EXC_PIECES_265: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Spa.", MorphemeRole::Stem).with_lemma("Spa.")];
const HU_EXC_PIECES_266: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("St.", MorphemeRole::Stem).with_lemma("St.")];
const HU_EXC_PIECES_267: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Sz.", MorphemeRole::Stem).with_lemma("Sz.")];
const HU_EXC_PIECES_268: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("SzRt.", MorphemeRole::Stem).with_lemma("SzRt.")];
const HU_EXC_PIECES_269: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Szerk.", MorphemeRole::Stem).with_lemma("Szerk.")];
const HU_EXC_PIECES_270: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Szfv.", MorphemeRole::Stem).with_lemma("Szfv.")];
const HU_EXC_PIECES_271: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Szjt.", MorphemeRole::Stem).with_lemma("Szjt.")];
const HU_EXC_PIECES_272: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Szolg.", MorphemeRole::Stem).with_lemma("Szolg.")];
const HU_EXC_PIECES_273: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Szt.", MorphemeRole::Stem).with_lemma("Szt.")];
const HU_EXC_PIECES_274: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Sztv.", MorphemeRole::Stem).with_lemma("Sztv.")];
const HU_EXC_PIECES_275: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Szvt.", MorphemeRole::Stem).with_lemma("Szvt.")];
const HU_EXC_PIECES_276: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Számv.", MorphemeRole::Stem).with_lemma("Számv.")];
const HU_EXC_PIECES_277: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("T.", MorphemeRole::Stem).with_lemma("T.")];
const HU_EXC_PIECES_278: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("TEL.", MorphemeRole::Stem).with_lemma("TEL.")];
const HU_EXC_PIECES_279: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Tel.", MorphemeRole::Stem).with_lemma("Tel.")];
const HU_EXC_PIECES_280: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ty.", MorphemeRole::Stem).with_lemma("Ty.")];
const HU_EXC_PIECES_281: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Tyr.", MorphemeRole::Stem).with_lemma("Tyr.")];
const HU_EXC_PIECES_282: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("U.", MorphemeRole::Stem).with_lemma("U.")];
const HU_EXC_PIECES_283: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ui.", MorphemeRole::Stem).with_lemma("Ui.")];
const HU_EXC_PIECES_284: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ut.", MorphemeRole::Stem).with_lemma("Ut.")];
const HU_EXC_PIECES_285: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("V.", MorphemeRole::Stem).with_lemma("V.")];
const HU_EXC_PIECES_286: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("V.V", MorphemeRole::Stem).with_lemma("V.V")];
const HU_EXC_PIECES_287: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("VB.", MorphemeRole::Stem).with_lemma("VB.")];
const HU_EXC_PIECES_288: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("V_V", MorphemeRole::Stem).with_lemma("V_V")];
const HU_EXC_PIECES_289: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Vcs.", MorphemeRole::Stem).with_lemma("Vcs.")];
const HU_EXC_PIECES_290: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Vhr.", MorphemeRole::Stem).with_lemma("Vhr.")];
const HU_EXC_PIECES_291: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Vht.", MorphemeRole::Stem).with_lemma("Vht.")];
const HU_EXC_PIECES_292: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Várm.", MorphemeRole::Stem).with_lemma("Várm.")];
const HU_EXC_PIECES_293: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("W.", MorphemeRole::Stem).with_lemma("W.")];
const HU_EXC_PIECES_294: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("X.", MorphemeRole::Stem).with_lemma("X.")];
const HU_EXC_PIECES_295: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("X.Y.", MorphemeRole::Stem).with_lemma("X.Y.")];
const HU_EXC_PIECES_296: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("XD", MorphemeRole::Stem).with_lemma("XD")];
const HU_EXC_PIECES_297: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("XDD", MorphemeRole::Stem).with_lemma("XDD")];
const HU_EXC_PIECES_298: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Y.", MorphemeRole::Stem).with_lemma("Y.")];
const HU_EXC_PIECES_299: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Z.", MorphemeRole::Stem).with_lemma("Z.")];
const HU_EXC_PIECES_300: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Zrt.", MorphemeRole::Stem).with_lemma("Zrt.")];
const HU_EXC_PIECES_301: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Zs.", MorphemeRole::Stem).with_lemma("Zs.")];
const HU_EXC_PIECES_302: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("[-:", MorphemeRole::Stem).with_lemma("[-:")];
const HU_EXC_PIECES_303: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("[:", MorphemeRole::Stem).with_lemma("[:")];
const HU_EXC_PIECES_304: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("[=", MorphemeRole::Stem).with_lemma("[=")];
const HU_EXC_PIECES_305: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("\\\")", MorphemeRole::Stem).with_lemma("\\\")")];
const HU_EXC_PIECES_306: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("\\n", MorphemeRole::Stem).with_lemma("\\n")];
const HU_EXC_PIECES_307: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("\\t", MorphemeRole::Stem).with_lemma("\\t")];
const HU_EXC_PIECES_308: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("]=", MorphemeRole::Stem).with_lemma("]=")];
const HU_EXC_PIECES_309: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("^_^", MorphemeRole::Stem).with_lemma("^_^")];
const HU_EXC_PIECES_310: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("^__^", MorphemeRole::Stem).with_lemma("^__^")];
const HU_EXC_PIECES_311: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("^___^", MorphemeRole::Stem).with_lemma("^___^")];
const HU_EXC_PIECES_312: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("a.", MorphemeRole::Stem).with_lemma("a.")];
const HU_EXC_PIECES_313: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("a.C.", MorphemeRole::Stem).with_lemma("a.C.")];
const HU_EXC_PIECES_314: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ac.", MorphemeRole::Stem).with_lemma("ac.")];
const HU_EXC_PIECES_315: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("adj.", MorphemeRole::Stem).with_lemma("adj.")];
const HU_EXC_PIECES_316: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("adm.", MorphemeRole::Stem).with_lemma("adm.")];
const HU_EXC_PIECES_317: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ag.", MorphemeRole::Stem).with_lemma("ag.")];
const HU_EXC_PIECES_318: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("agit.", MorphemeRole::Stem).with_lemma("agit.")];
const HU_EXC_PIECES_319: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("alez.", MorphemeRole::Stem).with_lemma("alez.")];
const HU_EXC_PIECES_320: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("alk.", MorphemeRole::Stem).with_lemma("alk.")];
const HU_EXC_PIECES_321: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("all.", MorphemeRole::Stem).with_lemma("all.")];
const HU_EXC_PIECES_322: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("altbgy.", MorphemeRole::Stem).with_lemma("altbgy.")];
const HU_EXC_PIECES_323: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("an.", MorphemeRole::Stem).with_lemma("an.")];
const HU_EXC_PIECES_324: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ang.", MorphemeRole::Stem).with_lemma("ang.")];
const HU_EXC_PIECES_325: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("arch.", MorphemeRole::Stem).with_lemma("arch.")];
const HU_EXC_PIECES_326: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("at.", MorphemeRole::Stem).with_lemma("at.")];
const HU_EXC_PIECES_327: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("atc.", MorphemeRole::Stem).with_lemma("atc.")];
const HU_EXC_PIECES_328: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("aug.", MorphemeRole::Stem).with_lemma("aug.")];
const HU_EXC_PIECES_329: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("b.", MorphemeRole::Stem).with_lemma("b.")];
const HU_EXC_PIECES_330: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("b.a.", MorphemeRole::Stem).with_lemma("b.a.")];
const HU_EXC_PIECES_331: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("b.s.", MorphemeRole::Stem).with_lemma("b.s.")];
const HU_EXC_PIECES_332: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("b.sc.", MorphemeRole::Stem).with_lemma("b.sc.")];
const HU_EXC_PIECES_333: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bek.", MorphemeRole::Stem).with_lemma("bek.")];
const HU_EXC_PIECES_334: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("belker.", MorphemeRole::Stem).with_lemma("belker.")];
const HU_EXC_PIECES_335: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("berend.", MorphemeRole::Stem).with_lemma("berend.")];
const HU_EXC_PIECES_336: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("biz.", MorphemeRole::Stem).with_lemma("biz.")];
const HU_EXC_PIECES_337: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bizt.", MorphemeRole::Stem).with_lemma("bizt.")];
const HU_EXC_PIECES_338: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bo.", MorphemeRole::Stem).with_lemma("bo.")];
const HU_EXC_PIECES_339: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bp.", MorphemeRole::Stem).with_lemma("bp.")];
const HU_EXC_PIECES_340: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("br.", MorphemeRole::Stem).with_lemma("br.")];
const HU_EXC_PIECES_341: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bsc.", MorphemeRole::Stem).with_lemma("bsc.")];
const HU_EXC_PIECES_342: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bt.", MorphemeRole::Stem).with_lemma("bt.")];
const HU_EXC_PIECES_343: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("btk.", MorphemeRole::Stem).with_lemma("btk.")];
const HU_EXC_PIECES_344: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("c.", MorphemeRole::Stem).with_lemma("c.")];
const HU_EXC_PIECES_345: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ca.", MorphemeRole::Stem).with_lemma("ca.")];
const HU_EXC_PIECES_346: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("cc.", MorphemeRole::Stem).with_lemma("cc.")];
const HU_EXC_PIECES_347: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("cca.", MorphemeRole::Stem).with_lemma("cca.")];
const HU_EXC_PIECES_348: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("cf.", MorphemeRole::Stem).with_lemma("cf.")];
const HU_EXC_PIECES_349: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("cif.", MorphemeRole::Stem).with_lemma("cif.")];
const HU_EXC_PIECES_350: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("co.", MorphemeRole::Stem).with_lemma("co.")];
const HU_EXC_PIECES_351: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("corp.", MorphemeRole::Stem).with_lemma("corp.")];
const HU_EXC_PIECES_352: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("cos.", MorphemeRole::Stem).with_lemma("cos.")];
const HU_EXC_PIECES_353: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("cs.", MorphemeRole::Stem).with_lemma("cs.")];
const HU_EXC_PIECES_354: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("csc.", MorphemeRole::Stem).with_lemma("csc.")];
const HU_EXC_PIECES_355: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("csüt.", MorphemeRole::Stem).with_lemma("csüt.")];
const HU_EXC_PIECES_356: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("cső.", MorphemeRole::Stem).with_lemma("cső.")];
const HU_EXC_PIECES_357: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ctv.", MorphemeRole::Stem).with_lemma("ctv.")];
const HU_EXC_PIECES_358: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("d.", MorphemeRole::Stem).with_lemma("d.")];
const HU_EXC_PIECES_359: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dbj.", MorphemeRole::Stem).with_lemma("dbj.")];
const HU_EXC_PIECES_360: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dd.", MorphemeRole::Stem).with_lemma("dd.")];
const HU_EXC_PIECES_361: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ddr.", MorphemeRole::Stem).with_lemma("ddr.")];
const HU_EXC_PIECES_362: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("de.", MorphemeRole::Stem).with_lemma("de.")];
const HU_EXC_PIECES_363: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dec.", MorphemeRole::Stem).with_lemma("dec.")];
const HU_EXC_PIECES_364: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dikt.", MorphemeRole::Stem).with_lemma("dikt.")];
const HU_EXC_PIECES_365: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dipl.", MorphemeRole::Stem).with_lemma("dipl.")];
const HU_EXC_PIECES_366: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dj.", MorphemeRole::Stem).with_lemma("dj.")];
const HU_EXC_PIECES_367: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dk.", MorphemeRole::Stem).with_lemma("dk.")];
const HU_EXC_PIECES_368: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dl.", MorphemeRole::Stem).with_lemma("dl.")];
const HU_EXC_PIECES_369: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dny.", MorphemeRole::Stem).with_lemma("dny.")];
const HU_EXC_PIECES_370: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dolg.", MorphemeRole::Stem).with_lemma("dolg.")];
const HU_EXC_PIECES_371: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dr.", MorphemeRole::Stem).with_lemma("dr.")];
const HU_EXC_PIECES_372: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("du.", MorphemeRole::Stem).with_lemma("du.")];
const HU_EXC_PIECES_373: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dzs.", MorphemeRole::Stem).with_lemma("dzs.")];
const HU_EXC_PIECES_374: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("e.", MorphemeRole::Stem).with_lemma("e.")];
const HU_EXC_PIECES_375: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ea.", MorphemeRole::Stem).with_lemma("ea.")];
const HU_EXC_PIECES_376: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ed.", MorphemeRole::Stem).with_lemma("ed.")];
const HU_EXC_PIECES_377: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("eff.", MorphemeRole::Stem).with_lemma("eff.")];
const HU_EXC_PIECES_378: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("egyh.", MorphemeRole::Stem).with_lemma("egyh.")];
const HU_EXC_PIECES_379: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ell.", MorphemeRole::Stem).with_lemma("ell.")];
const HU_EXC_PIECES_380: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("elv.", MorphemeRole::Stem).with_lemma("elv.")];
const HU_EXC_PIECES_381: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("elvt.", MorphemeRole::Stem).with_lemma("elvt.")];
const HU_EXC_PIECES_382: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("em.", MorphemeRole::Stem).with_lemma("em.")];
const HU_EXC_PIECES_383: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("eng.", MorphemeRole::Stem).with_lemma("eng.")];
const HU_EXC_PIECES_384: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("eny.", MorphemeRole::Stem).with_lemma("eny.")];
const HU_EXC_PIECES_385: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("et.", MorphemeRole::Stem).with_lemma("et.")];
const HU_EXC_PIECES_386: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("etc.", MorphemeRole::Stem).with_lemma("etc.")];
const HU_EXC_PIECES_387: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ev.", MorphemeRole::Stem).with_lemma("ev.")];
const HU_EXC_PIECES_388: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ezr.", MorphemeRole::Stem).with_lemma("ezr.")];
const HU_EXC_PIECES_389: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("eü.", MorphemeRole::Stem).with_lemma("eü.")];
const HU_EXC_PIECES_390: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("f.", MorphemeRole::Stem).with_lemma("f.")];
const HU_EXC_PIECES_391: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("f.h.", MorphemeRole::Stem).with_lemma("f.h.")];
const HU_EXC_PIECES_392: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("f.é.", MorphemeRole::Stem).with_lemma("f.é.")];
const HU_EXC_PIECES_393: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fam.", MorphemeRole::Stem).with_lemma("fam.")];
const HU_EXC_PIECES_394: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fb.", MorphemeRole::Stem).with_lemma("fb.")];
const HU_EXC_PIECES_395: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("febr.", MorphemeRole::Stem).with_lemma("febr.")];
const HU_EXC_PIECES_396: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fej.", MorphemeRole::Stem).with_lemma("fej.")];
const HU_EXC_PIECES_397: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("felv.", MorphemeRole::Stem).with_lemma("felv.")];
const HU_EXC_PIECES_398: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("felügy.", MorphemeRole::Stem).with_lemma("felügy.")];
const HU_EXC_PIECES_399: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ff.", MorphemeRole::Stem).with_lemma("ff.")];
const HU_EXC_PIECES_400: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ffi.", MorphemeRole::Stem).with_lemma("ffi.")];
const HU_EXC_PIECES_401: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fhdgy.", MorphemeRole::Stem).with_lemma("fhdgy.")];
const HU_EXC_PIECES_402: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fil.", MorphemeRole::Stem).with_lemma("fil.")];
const HU_EXC_PIECES_403: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fiz.", MorphemeRole::Stem).with_lemma("fiz.")];
const HU_EXC_PIECES_404: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fm.", MorphemeRole::Stem).with_lemma("fm.")];
const HU_EXC_PIECES_405: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("foglalk.", MorphemeRole::Stem).with_lemma("foglalk.")];
const HU_EXC_PIECES_406: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ford.", MorphemeRole::Stem).with_lemma("ford.")];
const HU_EXC_PIECES_407: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fp.", MorphemeRole::Stem).with_lemma("fp.")];
const HU_EXC_PIECES_408: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fr.", MorphemeRole::Stem).with_lemma("fr.")];
const HU_EXC_PIECES_409: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("frsz.", MorphemeRole::Stem).with_lemma("frsz.")];
const HU_EXC_PIECES_410: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fszla.", MorphemeRole::Stem).with_lemma("fszla.")];
const HU_EXC_PIECES_411: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fszt.", MorphemeRole::Stem).with_lemma("fszt.")];
const HU_EXC_PIECES_412: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ft.", MorphemeRole::Stem).with_lemma("ft.")];
const HU_EXC_PIECES_413: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("fuv.", MorphemeRole::Stem).with_lemma("fuv.")];
const HU_EXC_PIECES_414: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("főig.", MorphemeRole::Stem).with_lemma("főig.")];
const HU_EXC_PIECES_415: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("főisk.", MorphemeRole::Stem).with_lemma("főisk.")];
const HU_EXC_PIECES_416: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("főtörm.", MorphemeRole::Stem).with_lemma("főtörm.")];
const HU_EXC_PIECES_417: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("főv.", MorphemeRole::Stem).with_lemma("főv.")];
const HU_EXC_PIECES_418: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("g.", MorphemeRole::Stem).with_lemma("g.")];
const HU_EXC_PIECES_419: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gazd.", MorphemeRole::Stem).with_lemma("gazd.")];
const HU_EXC_PIECES_420: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gimn.", MorphemeRole::Stem).with_lemma("gimn.")];
const HU_EXC_PIECES_421: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gk.", MorphemeRole::Stem).with_lemma("gk.")];
const HU_EXC_PIECES_422: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gkv.", MorphemeRole::Stem).with_lemma("gkv.")];
const HU_EXC_PIECES_423: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gmk.", MorphemeRole::Stem).with_lemma("gmk.")];
const HU_EXC_PIECES_424: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gondn.", MorphemeRole::Stem).with_lemma("gondn.")];
const HU_EXC_PIECES_425: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gr.", MorphemeRole::Stem).with_lemma("gr.")];
const HU_EXC_PIECES_426: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("grav.", MorphemeRole::Stem).with_lemma("grav.")];
const HU_EXC_PIECES_427: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gy.", MorphemeRole::Stem).with_lemma("gy.")];
const HU_EXC_PIECES_428: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gyak.", MorphemeRole::Stem).with_lemma("gyak.")];
const HU_EXC_PIECES_429: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gyártm.", MorphemeRole::Stem).with_lemma("gyártm.")];
const HU_EXC_PIECES_430: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gör.", MorphemeRole::Stem).with_lemma("gör.")];
const HU_EXC_PIECES_431: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("h.", MorphemeRole::Stem).with_lemma("h.")];
const HU_EXC_PIECES_432: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hads.", MorphemeRole::Stem).with_lemma("hads.")];
const HU_EXC_PIECES_433: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hallg.", MorphemeRole::Stem).with_lemma("hallg.")];
const HU_EXC_PIECES_434: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hdm.", MorphemeRole::Stem).with_lemma("hdm.")];
const HU_EXC_PIECES_435: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hdp.", MorphemeRole::Stem).with_lemma("hdp.")];
const HU_EXC_PIECES_436: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hds.", MorphemeRole::Stem).with_lemma("hds.")];
const HU_EXC_PIECES_437: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hg.", MorphemeRole::Stem).with_lemma("hg.")];
const HU_EXC_PIECES_438: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hiv.", MorphemeRole::Stem).with_lemma("hiv.")];
const HU_EXC_PIECES_439: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hk.", MorphemeRole::Stem).with_lemma("hk.")];
const HU_EXC_PIECES_440: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hm.", MorphemeRole::Stem).with_lemma("hm.")];
const HU_EXC_PIECES_441: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ho.", MorphemeRole::Stem).with_lemma("ho.")];
const HU_EXC_PIECES_442: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("honv.", MorphemeRole::Stem).with_lemma("honv.")];
const HU_EXC_PIECES_443: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hp.", MorphemeRole::Stem).with_lemma("hp.")];
const HU_EXC_PIECES_444: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hr.", MorphemeRole::Stem).with_lemma("hr.")];
const HU_EXC_PIECES_445: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hrsz.", MorphemeRole::Stem).with_lemma("hrsz.")];
const HU_EXC_PIECES_446: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hsz.", MorphemeRole::Stem).with_lemma("hsz.")];
const HU_EXC_PIECES_447: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ht.", MorphemeRole::Stem).with_lemma("ht.")];
const HU_EXC_PIECES_448: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("htb.", MorphemeRole::Stem).with_lemma("htb.")];
const HU_EXC_PIECES_449: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hv.", MorphemeRole::Stem).with_lemma("hv.")];
const HU_EXC_PIECES_450: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hőm.", MorphemeRole::Stem).with_lemma("hőm.")];
const HU_EXC_PIECES_451: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("i.", MorphemeRole::Stem).with_lemma("i.")];
const HU_EXC_PIECES_452: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("i.e.", MorphemeRole::Stem).with_lemma("i.e.")];
const HU_EXC_PIECES_453: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("i.sz.", MorphemeRole::Stem).with_lemma("i.sz.")];
const HU_EXC_PIECES_454: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("id.", MorphemeRole::Stem).with_lemma("id.")];
const HU_EXC_PIECES_455: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ie.", MorphemeRole::Stem).with_lemma("ie.")];
const HU_EXC_PIECES_456: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ifj.", MorphemeRole::Stem).with_lemma("ifj.")];
const HU_EXC_PIECES_457: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ig.", MorphemeRole::Stem).with_lemma("ig.")];
const HU_EXC_PIECES_458: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("igh.", MorphemeRole::Stem).with_lemma("igh.")];
const HU_EXC_PIECES_459: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ill.", MorphemeRole::Stem).with_lemma("ill.")];
const HU_EXC_PIECES_460: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("imp.", MorphemeRole::Stem).with_lemma("imp.")];
const HU_EXC_PIECES_461: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("inc.", MorphemeRole::Stem).with_lemma("inc.")];
const HU_EXC_PIECES_462: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ind.", MorphemeRole::Stem).with_lemma("ind.")];
const HU_EXC_PIECES_463: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("inform.", MorphemeRole::Stem).with_lemma("inform.")];
const HU_EXC_PIECES_464: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("inic.", MorphemeRole::Stem).with_lemma("inic.")];
const HU_EXC_PIECES_465: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("int.", MorphemeRole::Stem).with_lemma("int.")];
const HU_EXC_PIECES_466: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("io.", MorphemeRole::Stem).with_lemma("io.")];
const HU_EXC_PIECES_467: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ip.", MorphemeRole::Stem).with_lemma("ip.")];
const HU_EXC_PIECES_468: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ir.", MorphemeRole::Stem).with_lemma("ir.")];
const HU_EXC_PIECES_469: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("irod.", MorphemeRole::Stem).with_lemma("irod.")];
const HU_EXC_PIECES_470: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("isk.", MorphemeRole::Stem).with_lemma("isk.")];
const HU_EXC_PIECES_471: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ism.", MorphemeRole::Stem).with_lemma("ism.")];
const HU_EXC_PIECES_472: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("izr.", MorphemeRole::Stem).with_lemma("izr.")];
const HU_EXC_PIECES_473: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("iá.", MorphemeRole::Stem).with_lemma("iá.")];
const HU_EXC_PIECES_474: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("j.", MorphemeRole::Stem).with_lemma("j.")];
const HU_EXC_PIECES_475: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jan.", MorphemeRole::Stem).with_lemma("jan.")];
const HU_EXC_PIECES_476: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jav.", MorphemeRole::Stem).with_lemma("jav.")];
const HU_EXC_PIECES_477: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jegyz.", MorphemeRole::Stem).with_lemma("jegyz.")];
const HU_EXC_PIECES_478: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jgmk.", MorphemeRole::Stem).with_lemma("jgmk.")];
const HU_EXC_PIECES_479: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jjv.", MorphemeRole::Stem).with_lemma("jjv.")];
const HU_EXC_PIECES_480: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jkv.", MorphemeRole::Stem).with_lemma("jkv.")];
const HU_EXC_PIECES_481: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jogh.", MorphemeRole::Stem).with_lemma("jogh.")];
const HU_EXC_PIECES_482: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jogt.", MorphemeRole::Stem).with_lemma("jogt.")];
const HU_EXC_PIECES_483: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jr.", MorphemeRole::Stem).with_lemma("jr.")];
const HU_EXC_PIECES_484: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jvb.", MorphemeRole::Stem).with_lemma("jvb.")];
const HU_EXC_PIECES_485: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("júl.", MorphemeRole::Stem).with_lemma("júl.")];
const HU_EXC_PIECES_486: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jún.", MorphemeRole::Stem).with_lemma("jún.")];
const HU_EXC_PIECES_487: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("k.", MorphemeRole::Stem).with_lemma("k.")];
const HU_EXC_PIECES_488: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("karb.", MorphemeRole::Stem).with_lemma("karb.")];
const HU_EXC_PIECES_489: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kat.", MorphemeRole::Stem).with_lemma("kat.")];
const HU_EXC_PIECES_490: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kath.", MorphemeRole::Stem).with_lemma("kath.")];
const HU_EXC_PIECES_491: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kb.", MorphemeRole::Stem).with_lemma("kb.")];
const HU_EXC_PIECES_492: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kcs.", MorphemeRole::Stem).with_lemma("kcs.")];
const HU_EXC_PIECES_493: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kd.", MorphemeRole::Stem).with_lemma("kd.")];
const HU_EXC_PIECES_494: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ker.", MorphemeRole::Stem).with_lemma("ker.")];
const HU_EXC_PIECES_495: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kf.", MorphemeRole::Stem).with_lemma("kf.")];
const HU_EXC_PIECES_496: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kft.", MorphemeRole::Stem).with_lemma("kft.")];
const HU_EXC_PIECES_497: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kht.", MorphemeRole::Stem).with_lemma("kht.")];
const HU_EXC_PIECES_498: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kir.", MorphemeRole::Stem).with_lemma("kir.")];
const HU_EXC_PIECES_499: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kirend.", MorphemeRole::Stem).with_lemma("kirend.")];
const HU_EXC_PIECES_500: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kisip.", MorphemeRole::Stem).with_lemma("kisip.")];
const HU_EXC_PIECES_501: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kiv.", MorphemeRole::Stem).with_lemma("kiv.")];
const HU_EXC_PIECES_502: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kk.", MorphemeRole::Stem).with_lemma("kk.")];
const HU_EXC_PIECES_503: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kkt.", MorphemeRole::Stem).with_lemma("kkt.")];
const HU_EXC_PIECES_504: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("klin.", MorphemeRole::Stem).with_lemma("klin.")];
const HU_EXC_PIECES_505: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("km.", MorphemeRole::Stem).with_lemma("km.")];
const HU_EXC_PIECES_506: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("korm.", MorphemeRole::Stem).with_lemma("korm.")];
const HU_EXC_PIECES_507: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kp.", MorphemeRole::Stem).with_lemma("kp.")];
const HU_EXC_PIECES_508: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("krt.", MorphemeRole::Stem).with_lemma("krt.")];
const HU_EXC_PIECES_509: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kt.", MorphemeRole::Stem).with_lemma("kt.")];
const HU_EXC_PIECES_510: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ktsg.", MorphemeRole::Stem).with_lemma("ktsg.")];
const HU_EXC_PIECES_511: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kult.", MorphemeRole::Stem).with_lemma("kult.")];
const HU_EXC_PIECES_512: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kv.", MorphemeRole::Stem).with_lemma("kv.")];
const HU_EXC_PIECES_513: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kve.", MorphemeRole::Stem).with_lemma("kve.")];
const HU_EXC_PIECES_514: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("képv.", MorphemeRole::Stem).with_lemma("képv.")];
const HU_EXC_PIECES_515: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kísérl.", MorphemeRole::Stem).with_lemma("kísérl.")];
const HU_EXC_PIECES_516: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kóth.", MorphemeRole::Stem).with_lemma("kóth.")];
const HU_EXC_PIECES_517: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("könyvt.", MorphemeRole::Stem).with_lemma("könyvt.")];
const HU_EXC_PIECES_518: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("körz.", MorphemeRole::Stem).with_lemma("körz.")];
const HU_EXC_PIECES_519: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("köv.", MorphemeRole::Stem).with_lemma("köv.")];
const HU_EXC_PIECES_520: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("közj.", MorphemeRole::Stem).with_lemma("közj.")];
const HU_EXC_PIECES_521: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("közl.", MorphemeRole::Stem).with_lemma("közl.")];
const HU_EXC_PIECES_522: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("közp.", MorphemeRole::Stem).with_lemma("közp.")];
const HU_EXC_PIECES_523: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("közt.", MorphemeRole::Stem).with_lemma("közt.")];
const HU_EXC_PIECES_524: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("kü.", MorphemeRole::Stem).with_lemma("kü.")];
const HU_EXC_PIECES_525: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("l.", MorphemeRole::Stem).with_lemma("l.")];
const HU_EXC_PIECES_526: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("lat.", MorphemeRole::Stem).with_lemma("lat.")];
const HU_EXC_PIECES_527: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ld.", MorphemeRole::Stem).with_lemma("ld.")];
const HU_EXC_PIECES_528: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("legs.", MorphemeRole::Stem).with_lemma("legs.")];
const HU_EXC_PIECES_529: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("lg.", MorphemeRole::Stem).with_lemma("lg.")];
const HU_EXC_PIECES_530: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("lgv.", MorphemeRole::Stem).with_lemma("lgv.")];
const HU_EXC_PIECES_531: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("loc.", MorphemeRole::Stem).with_lemma("loc.")];
const HU_EXC_PIECES_532: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("lt.", MorphemeRole::Stem).with_lemma("lt.")];
const HU_EXC_PIECES_533: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ltd.", MorphemeRole::Stem).with_lemma("ltd.")];
const HU_EXC_PIECES_534: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ltp.", MorphemeRole::Stem).with_lemma("ltp.")];
const HU_EXC_PIECES_535: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("luth.", MorphemeRole::Stem).with_lemma("luth.")];
const HU_EXC_PIECES_536: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("m.", MorphemeRole::Stem).with_lemma("m.")];
const HU_EXC_PIECES_537: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("m.a.", MorphemeRole::Stem).with_lemma("m.a.")];
const HU_EXC_PIECES_538: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("m.s.", MorphemeRole::Stem).with_lemma("m.s.")];
const HU_EXC_PIECES_539: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("m.sc.", MorphemeRole::Stem).with_lemma("m.sc.")];
const HU_EXC_PIECES_540: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ma.", MorphemeRole::Stem).with_lemma("ma.")];
const HU_EXC_PIECES_541: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mat.", MorphemeRole::Stem).with_lemma("mat.")];
const HU_EXC_PIECES_542: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("max.", MorphemeRole::Stem).with_lemma("max.")];
const HU_EXC_PIECES_543: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mb.", MorphemeRole::Stem).with_lemma("mb.")];
const HU_EXC_PIECES_544: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("med.", MorphemeRole::Stem).with_lemma("med.")];
const HU_EXC_PIECES_545: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("megh.", MorphemeRole::Stem).with_lemma("megh.")];
const HU_EXC_PIECES_546: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("met.", MorphemeRole::Stem).with_lemma("met.")];
const HU_EXC_PIECES_547: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mf.", MorphemeRole::Stem).with_lemma("mf.")];
const HU_EXC_PIECES_548: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mfszt.", MorphemeRole::Stem).with_lemma("mfszt.")];
const HU_EXC_PIECES_549: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("min.", MorphemeRole::Stem).with_lemma("min.")];
const HU_EXC_PIECES_550: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("miss.", MorphemeRole::Stem).with_lemma("miss.")];
const HU_EXC_PIECES_551: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mjr.", MorphemeRole::Stem).with_lemma("mjr.")];
const HU_EXC_PIECES_552: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mjv.", MorphemeRole::Stem).with_lemma("mjv.")];
const HU_EXC_PIECES_553: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mk.", MorphemeRole::Stem).with_lemma("mk.")];
const HU_EXC_PIECES_554: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mlle.", MorphemeRole::Stem).with_lemma("mlle.")];
const HU_EXC_PIECES_555: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mme.", MorphemeRole::Stem).with_lemma("mme.")];
const HU_EXC_PIECES_556: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mn.", MorphemeRole::Stem).with_lemma("mn.")];
const HU_EXC_PIECES_557: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mozg.", MorphemeRole::Stem).with_lemma("mozg.")];
const HU_EXC_PIECES_558: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mr.", MorphemeRole::Stem).with_lemma("mr.")];
const HU_EXC_PIECES_559: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mrs.", MorphemeRole::Stem).with_lemma("mrs.")];
const HU_EXC_PIECES_560: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ms.", MorphemeRole::Stem).with_lemma("ms.")];
const HU_EXC_PIECES_561: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("msc.", MorphemeRole::Stem).with_lemma("msc.")];
const HU_EXC_PIECES_562: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("má.", MorphemeRole::Stem).with_lemma("má.")];
const HU_EXC_PIECES_563: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("máj.", MorphemeRole::Stem).with_lemma("máj.")];
const HU_EXC_PIECES_564: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("márc.", MorphemeRole::Stem).with_lemma("márc.")];
const HU_EXC_PIECES_565: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mé.", MorphemeRole::Stem).with_lemma("mé.")];
const HU_EXC_PIECES_566: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mélt.", MorphemeRole::Stem).with_lemma("mélt.")];
const HU_EXC_PIECES_567: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mü.", MorphemeRole::Stem).with_lemma("mü.")];
const HU_EXC_PIECES_568: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("műh.", MorphemeRole::Stem).with_lemma("műh.")];
const HU_EXC_PIECES_569: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("műsz.", MorphemeRole::Stem).with_lemma("műsz.")];
const HU_EXC_PIECES_570: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("műv.", MorphemeRole::Stem).with_lemma("műv.")];
const HU_EXC_PIECES_571: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("művez.", MorphemeRole::Stem).with_lemma("művez.")];
const HU_EXC_PIECES_572: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("n.", MorphemeRole::Stem).with_lemma("n.")];
const HU_EXC_PIECES_573: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nagyker.", MorphemeRole::Stem).with_lemma("nagyker.")];
const HU_EXC_PIECES_574: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nagys.", MorphemeRole::Stem).with_lemma("nagys.")];
const HU_EXC_PIECES_575: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nat.", MorphemeRole::Stem).with_lemma("nat.")];
const HU_EXC_PIECES_576: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nb.", MorphemeRole::Stem).with_lemma("nb.")];
const HU_EXC_PIECES_577: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("neg.", MorphemeRole::Stem).with_lemma("neg.")];
const HU_EXC_PIECES_578: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nk.", MorphemeRole::Stem).with_lemma("nk.")];
const HU_EXC_PIECES_579: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("no.", MorphemeRole::Stem).with_lemma("no.")];
const HU_EXC_PIECES_580: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nov.", MorphemeRole::Stem).with_lemma("nov.")];
const HU_EXC_PIECES_581: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nu.", MorphemeRole::Stem).with_lemma("nu.")];
const HU_EXC_PIECES_582: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ny.", MorphemeRole::Stem).with_lemma("ny.")];
const HU_EXC_PIECES_583: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nyilv.", MorphemeRole::Stem).with_lemma("nyilv.")];
const HU_EXC_PIECES_584: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nyrt.", MorphemeRole::Stem).with_lemma("nyrt.")];
const HU_EXC_PIECES_585: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nyug.", MorphemeRole::Stem).with_lemma("nyug.")];
const HU_EXC_PIECES_586: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o.", MorphemeRole::Stem).with_lemma("o.")];
const HU_EXC_PIECES_587: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o.0", MorphemeRole::Stem).with_lemma("o.0")];
const HU_EXC_PIECES_588: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o.O", MorphemeRole::Stem).with_lemma("o.O")];
const HU_EXC_PIECES_589: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o.o", MorphemeRole::Stem).with_lemma("o.o")];
const HU_EXC_PIECES_590: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o_0", MorphemeRole::Stem).with_lemma("o_0")];
const HU_EXC_PIECES_591: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o_O", MorphemeRole::Stem).with_lemma("o_O")];
const HU_EXC_PIECES_592: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o_o", MorphemeRole::Stem).with_lemma("o_o")];
const HU_EXC_PIECES_593: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("obj.", MorphemeRole::Stem).with_lemma("obj.")];
const HU_EXC_PIECES_594: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("okl.", MorphemeRole::Stem).with_lemma("okl.")];
const HU_EXC_PIECES_595: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("okt.", MorphemeRole::Stem).with_lemma("okt.")];
const HU_EXC_PIECES_596: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("old.", MorphemeRole::Stem).with_lemma("old.")];
const HU_EXC_PIECES_597: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("olv.", MorphemeRole::Stem).with_lemma("olv.")];
const HU_EXC_PIECES_598: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("orsz.", MorphemeRole::Stem).with_lemma("orsz.")];
const HU_EXC_PIECES_599: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ort.", MorphemeRole::Stem).with_lemma("ort.")];
const HU_EXC_PIECES_600: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ov.", MorphemeRole::Stem).with_lemma("ov.")];
const HU_EXC_PIECES_601: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ovh.", MorphemeRole::Stem).with_lemma("ovh.")];
const HU_EXC_PIECES_602: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("p.", MorphemeRole::Stem).with_lemma("p.")];
const HU_EXC_PIECES_603: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pf.", MorphemeRole::Stem).with_lemma("pf.")];
const HU_EXC_PIECES_604: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pg.", MorphemeRole::Stem).with_lemma("pg.")];
const HU_EXC_PIECES_605: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ph.d", MorphemeRole::Stem).with_lemma("ph.d")];
const HU_EXC_PIECES_606: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ph.d.", MorphemeRole::Stem).with_lemma("ph.d.")];
const HU_EXC_PIECES_607: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("phd.", MorphemeRole::Stem).with_lemma("phd.")];
const HU_EXC_PIECES_608: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("phil.", MorphemeRole::Stem).with_lemma("phil.")];
const HU_EXC_PIECES_609: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pjt.", MorphemeRole::Stem).with_lemma("pjt.")];
const HU_EXC_PIECES_610: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pk.", MorphemeRole::Stem).with_lemma("pk.")];
const HU_EXC_PIECES_611: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pl.", MorphemeRole::Stem).with_lemma("pl.")];
const HU_EXC_PIECES_612: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("plb.", MorphemeRole::Stem).with_lemma("plb.")];
const HU_EXC_PIECES_613: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("plc.", MorphemeRole::Stem).with_lemma("plc.")];
const HU_EXC_PIECES_614: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pld.", MorphemeRole::Stem).with_lemma("pld.")];
const HU_EXC_PIECES_615: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("plur.", MorphemeRole::Stem).with_lemma("plur.")];
const HU_EXC_PIECES_616: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pol.", MorphemeRole::Stem).with_lemma("pol.")];
const HU_EXC_PIECES_617: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("polg.", MorphemeRole::Stem).with_lemma("polg.")];
const HU_EXC_PIECES_618: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("poz.", MorphemeRole::Stem).with_lemma("poz.")];
const HU_EXC_PIECES_619: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pp.", MorphemeRole::Stem).with_lemma("pp.")];
const HU_EXC_PIECES_620: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("proc.", MorphemeRole::Stem).with_lemma("proc.")];
const HU_EXC_PIECES_621: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("prof.", MorphemeRole::Stem).with_lemma("prof.")];
const HU_EXC_PIECES_622: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("prot.", MorphemeRole::Stem).with_lemma("prot.")];
const HU_EXC_PIECES_623: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pság.", MorphemeRole::Stem).with_lemma("pság.")];
const HU_EXC_PIECES_624: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ptk.", MorphemeRole::Stem).with_lemma("ptk.")];
const HU_EXC_PIECES_625: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pu.", MorphemeRole::Stem).with_lemma("pu.")];
const HU_EXC_PIECES_626: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pü.", MorphemeRole::Stem).with_lemma("pü.")];
const HU_EXC_PIECES_627: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("q.", MorphemeRole::Stem).with_lemma("q.")];
const HU_EXC_PIECES_628: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("r.", MorphemeRole::Stem).with_lemma("r.")];
const HU_EXC_PIECES_629: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("r.k.", MorphemeRole::Stem).with_lemma("r.k.")];
const HU_EXC_PIECES_630: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rac.", MorphemeRole::Stem).with_lemma("rac.")];
const HU_EXC_PIECES_631: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rad.", MorphemeRole::Stem).with_lemma("rad.")];
const HU_EXC_PIECES_632: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("red.", MorphemeRole::Stem).with_lemma("red.")];
const HU_EXC_PIECES_633: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ref.", MorphemeRole::Stem).with_lemma("ref.")];
const HU_EXC_PIECES_634: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("reg.", MorphemeRole::Stem).with_lemma("reg.")];
const HU_EXC_PIECES_635: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rer.", MorphemeRole::Stem).with_lemma("rer.")];
const HU_EXC_PIECES_636: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rev.", MorphemeRole::Stem).with_lemma("rev.")];
const HU_EXC_PIECES_637: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rf.", MorphemeRole::Stem).with_lemma("rf.")];
const HU_EXC_PIECES_638: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rkp.", MorphemeRole::Stem).with_lemma("rkp.")];
const HU_EXC_PIECES_639: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rkt.", MorphemeRole::Stem).with_lemma("rkt.")];
const HU_EXC_PIECES_640: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rt.", MorphemeRole::Stem).with_lemma("rt.")];
const HU_EXC_PIECES_641: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rtg.", MorphemeRole::Stem).with_lemma("rtg.")];
const HU_EXC_PIECES_642: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("röv.", MorphemeRole::Stem).with_lemma("röv.")];
const HU_EXC_PIECES_643: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("s.", MorphemeRole::Stem).with_lemma("s.")];
const HU_EXC_PIECES_644: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("s.b.", MorphemeRole::Stem).with_lemma("s.b.")];
const HU_EXC_PIECES_645: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("s.k.", MorphemeRole::Stem).with_lemma("s.k.")];
const HU_EXC_PIECES_646: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("sa.", MorphemeRole::Stem).with_lemma("sa.")];
const HU_EXC_PIECES_647: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("sb.", MorphemeRole::Stem).with_lemma("sb.")];
const HU_EXC_PIECES_648: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("sel.", MorphemeRole::Stem).with_lemma("sel.")];
const HU_EXC_PIECES_649: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("sgt.", MorphemeRole::Stem).with_lemma("sgt.")];
const HU_EXC_PIECES_650: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("sm.", MorphemeRole::Stem).with_lemma("sm.")];
const HU_EXC_PIECES_651: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("st.", MorphemeRole::Stem).with_lemma("st.")];
const HU_EXC_PIECES_652: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("stat.", MorphemeRole::Stem).with_lemma("stat.")];
const HU_EXC_PIECES_653: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("stb.", MorphemeRole::Stem).with_lemma("stb.")];
const HU_EXC_PIECES_654: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("strat.", MorphemeRole::Stem).with_lemma("strat.")];
const HU_EXC_PIECES_655: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("stud.", MorphemeRole::Stem).with_lemma("stud.")];
const HU_EXC_PIECES_656: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("sz.", MorphemeRole::Stem).with_lemma("sz.")];
const HU_EXC_PIECES_657: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szakm.", MorphemeRole::Stem).with_lemma("szakm.")];
const HU_EXC_PIECES_658: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szaksz.", MorphemeRole::Stem).with_lemma("szaksz.")];
const HU_EXC_PIECES_659: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szakszerv.", MorphemeRole::Stem).with_lemma("szakszerv.")];
const HU_EXC_PIECES_660: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szd.", MorphemeRole::Stem).with_lemma("szd.")];
const HU_EXC_PIECES_661: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szds.", MorphemeRole::Stem).with_lemma("szds.")];
const HU_EXC_PIECES_662: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szept.", MorphemeRole::Stem).with_lemma("szept.")];
const HU_EXC_PIECES_663: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szerk.", MorphemeRole::Stem).with_lemma("szerk.")];
const HU_EXC_PIECES_664: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szf.", MorphemeRole::Stem).with_lemma("szf.")];
const HU_EXC_PIECES_665: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szimf.", MorphemeRole::Stem).with_lemma("szimf.")];
const HU_EXC_PIECES_666: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szjt.", MorphemeRole::Stem).with_lemma("szjt.")];
const HU_EXC_PIECES_667: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szkv.", MorphemeRole::Stem).with_lemma("szkv.")];
const HU_EXC_PIECES_668: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szla.", MorphemeRole::Stem).with_lemma("szla.")];
const HU_EXC_PIECES_669: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szn.", MorphemeRole::Stem).with_lemma("szn.")];
const HU_EXC_PIECES_670: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szolg.", MorphemeRole::Stem).with_lemma("szolg.")];
const HU_EXC_PIECES_671: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szt.", MorphemeRole::Stem).with_lemma("szt.")];
const HU_EXC_PIECES_672: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szubj.", MorphemeRole::Stem).with_lemma("szubj.")];
const HU_EXC_PIECES_673: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szöv.", MorphemeRole::Stem).with_lemma("szöv.")];
const HU_EXC_PIECES_674: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("szül.", MorphemeRole::Stem).with_lemma("szül.")];
const HU_EXC_PIECES_675: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("t.", MorphemeRole::Stem).with_lemma("t.")];
const HU_EXC_PIECES_676: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tanm.", MorphemeRole::Stem).with_lemma("tanm.")];
const HU_EXC_PIECES_677: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tb.", MorphemeRole::Stem).with_lemma("tb.")];
const HU_EXC_PIECES_678: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tbk.", MorphemeRole::Stem).with_lemma("tbk.")];
const HU_EXC_PIECES_679: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tc.", MorphemeRole::Stem).with_lemma("tc.")];
const HU_EXC_PIECES_680: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("techn.", MorphemeRole::Stem).with_lemma("techn.")];
const HU_EXC_PIECES_681: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tek.", MorphemeRole::Stem).with_lemma("tek.")];
const HU_EXC_PIECES_682: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tel.", MorphemeRole::Stem).with_lemma("tel.")];
const HU_EXC_PIECES_683: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tf.", MorphemeRole::Stem).with_lemma("tf.")];
const HU_EXC_PIECES_684: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tgk.", MorphemeRole::Stem).with_lemma("tgk.")];
const HU_EXC_PIECES_685: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ti.", MorphemeRole::Stem).with_lemma("ti.")];
const HU_EXC_PIECES_686: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tip.", MorphemeRole::Stem).with_lemma("tip.")];
const HU_EXC_PIECES_687: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tisztv.", MorphemeRole::Stem).with_lemma("tisztv.")];
const HU_EXC_PIECES_688: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("titks.", MorphemeRole::Stem).with_lemma("titks.")];
const HU_EXC_PIECES_689: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tk.", MorphemeRole::Stem).with_lemma("tk.")];
const HU_EXC_PIECES_690: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tkp.", MorphemeRole::Stem).with_lemma("tkp.")];
const HU_EXC_PIECES_691: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tny.", MorphemeRole::Stem).with_lemma("tny.")];
const HU_EXC_PIECES_692: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tp.", MorphemeRole::Stem).with_lemma("tp.")];
const HU_EXC_PIECES_693: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tszf.", MorphemeRole::Stem).with_lemma("tszf.")];
const HU_EXC_PIECES_694: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tszk.", MorphemeRole::Stem).with_lemma("tszk.")];
const HU_EXC_PIECES_695: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tszkv.", MorphemeRole::Stem).with_lemma("tszkv.")];
const HU_EXC_PIECES_696: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tv.", MorphemeRole::Stem).with_lemma("tv.")];
const HU_EXC_PIECES_697: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tvr.", MorphemeRole::Stem).with_lemma("tvr.")];
const HU_EXC_PIECES_698: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ty.", MorphemeRole::Stem).with_lemma("ty.")];
const HU_EXC_PIECES_699: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("törv.", MorphemeRole::Stem).with_lemma("törv.")];
const HU_EXC_PIECES_700: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tü.", MorphemeRole::Stem).with_lemma("tü.")];
const HU_EXC_PIECES_701: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("u.", MorphemeRole::Stem).with_lemma("u.")];
const HU_EXC_PIECES_702: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ua.", MorphemeRole::Stem).with_lemma("ua.")];
const HU_EXC_PIECES_703: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ui.", MorphemeRole::Stem).with_lemma("ui.")];
const HU_EXC_PIECES_704: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("unit.", MorphemeRole::Stem).with_lemma("unit.")];
const HU_EXC_PIECES_705: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("uo.", MorphemeRole::Stem).with_lemma("uo.")];
const HU_EXC_PIECES_706: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("uv.", MorphemeRole::Stem).with_lemma("uv.")];
const HU_EXC_PIECES_707: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("v.", MorphemeRole::Stem).with_lemma("v.")];
const HU_EXC_PIECES_708: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("v.v", MorphemeRole::Stem).with_lemma("v.v")];
const HU_EXC_PIECES_709: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("v_v", MorphemeRole::Stem).with_lemma("v_v")];
const HU_EXC_PIECES_710: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vas.", MorphemeRole::Stem).with_lemma("vas.")];
const HU_EXC_PIECES_711: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vb.", MorphemeRole::Stem).with_lemma("vb.")];
const HU_EXC_PIECES_712: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vegy.", MorphemeRole::Stem).with_lemma("vegy.")];
const HU_EXC_PIECES_713: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vh.", MorphemeRole::Stem).with_lemma("vh.")];
const HU_EXC_PIECES_714: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vhol.", MorphemeRole::Stem).with_lemma("vhol.")];
const HU_EXC_PIECES_715: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vhr.", MorphemeRole::Stem).with_lemma("vhr.")];
const HU_EXC_PIECES_716: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vill.", MorphemeRole::Stem).with_lemma("vill.")];
const HU_EXC_PIECES_717: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vizsg.", MorphemeRole::Stem).with_lemma("vizsg.")];
const HU_EXC_PIECES_718: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vk.", MorphemeRole::Stem).with_lemma("vk.")];
const HU_EXC_PIECES_719: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vkf.", MorphemeRole::Stem).with_lemma("vkf.")];
const HU_EXC_PIECES_720: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vkny.", MorphemeRole::Stem).with_lemma("vkny.")];
const HU_EXC_PIECES_721: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vm.", MorphemeRole::Stem).with_lemma("vm.")];
const HU_EXC_PIECES_722: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vol.", MorphemeRole::Stem).with_lemma("vol.")];
const HU_EXC_PIECES_723: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vs.", MorphemeRole::Stem).with_lemma("vs.")];
const HU_EXC_PIECES_724: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vsz.", MorphemeRole::Stem).with_lemma("vsz.")];
const HU_EXC_PIECES_725: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vv.", MorphemeRole::Stem).with_lemma("vv.")];
const HU_EXC_PIECES_726: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vál.", MorphemeRole::Stem).with_lemma("vál.")];
const HU_EXC_PIECES_727: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("várm.", MorphemeRole::Stem).with_lemma("várm.")];
const HU_EXC_PIECES_728: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vízv.", MorphemeRole::Stem).with_lemma("vízv.")];
const HU_EXC_PIECES_729: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vö.", MorphemeRole::Stem).with_lemma("vö.")];
const HU_EXC_PIECES_730: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("w.", MorphemeRole::Stem).with_lemma("w.")];
const HU_EXC_PIECES_731: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("x.", MorphemeRole::Stem).with_lemma("x.")];
const HU_EXC_PIECES_732: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("xD", MorphemeRole::Stem).with_lemma("xD")];
const HU_EXC_PIECES_733: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("xDD", MorphemeRole::Stem).with_lemma("xDD")];
const HU_EXC_PIECES_734: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("y.", MorphemeRole::Stem).with_lemma("y.")];
const HU_EXC_PIECES_735: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("z.", MorphemeRole::Stem).with_lemma("z.")];
const HU_EXC_PIECES_736: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("zrt.", MorphemeRole::Stem).with_lemma("zrt.")];
const HU_EXC_PIECES_737: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("zs.", MorphemeRole::Stem).with_lemma("zs.")];
const HU_EXC_PIECES_738: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("¯\\(ツ)/¯", MorphemeRole::Stem).with_lemma("¯\\(ツ)/¯")];
const HU_EXC_PIECES_739: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("°C", MorphemeRole::Stem).with_lemma("°C")];
const HU_EXC_PIECES_740: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°C", MorphemeRole::Stem).with_lemma("°C"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const HU_EXC_PIECES_741: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("°F", MorphemeRole::Stem).with_lemma("°F")];
const HU_EXC_PIECES_742: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°F", MorphemeRole::Stem).with_lemma("°F"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const HU_EXC_PIECES_743: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("°K", MorphemeRole::Stem).with_lemma("°K")];
const HU_EXC_PIECES_744: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°K", MorphemeRole::Stem).with_lemma("°K"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const HU_EXC_PIECES_745: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("°c", MorphemeRole::Stem).with_lemma("°c")];
const HU_EXC_PIECES_746: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°c", MorphemeRole::Stem).with_lemma("°c"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const HU_EXC_PIECES_747: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("°f", MorphemeRole::Stem).with_lemma("°f")];
const HU_EXC_PIECES_748: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°f", MorphemeRole::Stem).with_lemma("°f"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const HU_EXC_PIECES_749: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("°k", MorphemeRole::Stem).with_lemma("°k")];
const HU_EXC_PIECES_750: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°k", MorphemeRole::Stem).with_lemma("°k"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const HU_EXC_PIECES_751: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Á.", MorphemeRole::Stem).with_lemma("Á.")];
const HU_EXC_PIECES_752: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Áe.", MorphemeRole::Stem).with_lemma("Áe.")];
const HU_EXC_PIECES_753: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Áht.", MorphemeRole::Stem).with_lemma("Áht.")];
const HU_EXC_PIECES_754: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("É.", MorphemeRole::Stem).with_lemma("É.")];
const HU_EXC_PIECES_755: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Épt.", MorphemeRole::Stem).with_lemma("Épt.")];
const HU_EXC_PIECES_756: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ész.", MorphemeRole::Stem).with_lemma("Ész.")];
const HU_EXC_PIECES_757: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Új-Z.", MorphemeRole::Stem).with_lemma("Új-Z.")];
const HU_EXC_PIECES_758: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ÚjZ.", MorphemeRole::Stem).with_lemma("ÚjZ.")];
const HU_EXC_PIECES_759: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ún.", MorphemeRole::Stem).with_lemma("Ún.")];
const HU_EXC_PIECES_760: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("á.", MorphemeRole::Stem).with_lemma("á.")];
const HU_EXC_PIECES_761: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ált.", MorphemeRole::Stem).with_lemma("ált.")];
const HU_EXC_PIECES_762: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ápr.", MorphemeRole::Stem).with_lemma("ápr.")];
const HU_EXC_PIECES_763: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ásv.", MorphemeRole::Stem).with_lemma("ásv.")];
const HU_EXC_PIECES_764: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ä.", MorphemeRole::Stem).with_lemma("ä.")];
const HU_EXC_PIECES_765: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("é.", MorphemeRole::Stem).with_lemma("é.")];
const HU_EXC_PIECES_766: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ék.", MorphemeRole::Stem).with_lemma("ék.")];
const HU_EXC_PIECES_767: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ény.", MorphemeRole::Stem).with_lemma("ény.")];
const HU_EXC_PIECES_768: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("érk.", MorphemeRole::Stem).with_lemma("érk.")];
const HU_EXC_PIECES_769: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("évf.", MorphemeRole::Stem).with_lemma("évf.")];
const HU_EXC_PIECES_770: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("í.", MorphemeRole::Stem).with_lemma("í.")];
const HU_EXC_PIECES_771: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ó.", MorphemeRole::Stem).with_lemma("ó.")];
const HU_EXC_PIECES_772: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ö.", MorphemeRole::Stem).with_lemma("ö.")];
const HU_EXC_PIECES_773: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("össz.", MorphemeRole::Stem).with_lemma("össz.")];
const HU_EXC_PIECES_774: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ötk.", MorphemeRole::Stem).with_lemma("ötk.")];
const HU_EXC_PIECES_775: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("özv.", MorphemeRole::Stem).with_lemma("özv.")];
const HU_EXC_PIECES_776: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ú.", MorphemeRole::Stem).with_lemma("ú.")];
const HU_EXC_PIECES_777: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ú.n.", MorphemeRole::Stem).with_lemma("ú.n.")];
const HU_EXC_PIECES_778: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("úm.", MorphemeRole::Stem).with_lemma("úm.")];
const HU_EXC_PIECES_779: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ún.", MorphemeRole::Stem).with_lemma("ún.")];
const HU_EXC_PIECES_780: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("út.", MorphemeRole::Stem).with_lemma("út.")];
const HU_EXC_PIECES_781: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ü.", MorphemeRole::Stem).with_lemma("ü.")];
const HU_EXC_PIECES_782: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("üag.", MorphemeRole::Stem).with_lemma("üag.")];
const HU_EXC_PIECES_783: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("üd.", MorphemeRole::Stem).with_lemma("üd.")];
const HU_EXC_PIECES_784: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("üdv.", MorphemeRole::Stem).with_lemma("üdv.")];
const HU_EXC_PIECES_785: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("üe.", MorphemeRole::Stem).with_lemma("üe.")];
const HU_EXC_PIECES_786: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ümk.", MorphemeRole::Stem).with_lemma("ümk.")];
const HU_EXC_PIECES_787: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ütk.", MorphemeRole::Stem).with_lemma("ütk.")];
const HU_EXC_PIECES_788: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("üv.", MorphemeRole::Stem).with_lemma("üv.")];
const HU_EXC_PIECES_789: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("őrgy.", MorphemeRole::Stem).with_lemma("őrgy.")];
const HU_EXC_PIECES_790: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("őrpk.", MorphemeRole::Stem).with_lemma("őrpk.")];
const HU_EXC_PIECES_791: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("őrv.", MorphemeRole::Stem).with_lemma("őrv.")];
const HU_EXC_PIECES_792: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ű.", MorphemeRole::Stem).with_lemma("ű.")];
const HU_EXC_PIECES_793: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ಠ_ಠ", MorphemeRole::Stem).with_lemma("ಠ_ಠ")];
const HU_EXC_PIECES_794: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ಠ︵ಠ", MorphemeRole::Stem).with_lemma("ಠ︵ಠ")];

pub(crate) fn build_hu_exceptions() -> Vec<StaticWordException> {
    vec![
        StaticWordException::unit("(*_*)", HU_EXC_PIECES_0, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(-8", HU_EXC_PIECES_1, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(-:", HU_EXC_PIECES_2, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(-;", HU_EXC_PIECES_3, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(-_-)", HU_EXC_PIECES_4, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(._.)", HU_EXC_PIECES_5, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(:", HU_EXC_PIECES_6, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(;", HU_EXC_PIECES_7, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(=", HU_EXC_PIECES_8, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(>_<)", HU_EXC_PIECES_9, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(^_^)", HU_EXC_PIECES_10, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(o:", HU_EXC_PIECES_11, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(¬_¬)", HU_EXC_PIECES_12, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(ಠ_ಠ)", HU_EXC_PIECES_13, false, "HU_ABBR_EXC"),
        StaticWordException::unit("(╯°□°）╯︵┻━┻", HU_EXC_PIECES_14, false, "HU_ABBR_EXC"),
        StaticWordException::unit(")-:", HU_EXC_PIECES_15, false, "HU_ABBR_EXC"),
        StaticWordException::unit("):", HU_EXC_PIECES_16, false, "HU_ABBR_EXC"),
        StaticWordException::unit("-_-", HU_EXC_PIECES_17, false, "HU_ABBR_EXC"),
        StaticWordException::unit("-__-", HU_EXC_PIECES_18, false, "HU_ABBR_EXC"),
        StaticWordException::unit("-e", HU_EXC_PIECES_19, false, "HU_ABBR_EXC"),
        StaticWordException::unit("._.", HU_EXC_PIECES_20, false, "HU_ABBR_EXC"),
        StaticWordException::unit("0.0", HU_EXC_PIECES_21, false, "HU_ABBR_EXC"),
        StaticWordException::unit("0.o", HU_EXC_PIECES_22, false, "HU_ABBR_EXC"),
        StaticWordException::unit("0_0", HU_EXC_PIECES_23, false, "HU_ABBR_EXC"),
        StaticWordException::unit("0_o", HU_EXC_PIECES_24, false, "HU_ABBR_EXC"),
        StaticWordException::unit("8)", HU_EXC_PIECES_25, false, "HU_ABBR_EXC"),
        StaticWordException::unit("8-)", HU_EXC_PIECES_26, false, "HU_ABBR_EXC"),
        StaticWordException::unit("8-D", HU_EXC_PIECES_27, false, "HU_ABBR_EXC"),
        StaticWordException::unit("8D", HU_EXC_PIECES_28, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":'(", HU_EXC_PIECES_29, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":')", HU_EXC_PIECES_30, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":'-(", HU_EXC_PIECES_31, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":'-)", HU_EXC_PIECES_32, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":(", HU_EXC_PIECES_33, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":((", HU_EXC_PIECES_34, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":(((", HU_EXC_PIECES_35, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":()", HU_EXC_PIECES_36, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":)", HU_EXC_PIECES_37, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":))", HU_EXC_PIECES_38, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":)))", HU_EXC_PIECES_39, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":*", HU_EXC_PIECES_40, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-(", HU_EXC_PIECES_41, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-((", HU_EXC_PIECES_42, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-(((", HU_EXC_PIECES_43, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-)", HU_EXC_PIECES_44, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-))", HU_EXC_PIECES_45, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-)))", HU_EXC_PIECES_46, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-*", HU_EXC_PIECES_47, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-/", HU_EXC_PIECES_48, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-0", HU_EXC_PIECES_49, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-3", HU_EXC_PIECES_50, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":->", HU_EXC_PIECES_51, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-D", HU_EXC_PIECES_52, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-O", HU_EXC_PIECES_53, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-P", HU_EXC_PIECES_54, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-X", HU_EXC_PIECES_55, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-]", HU_EXC_PIECES_56, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-o", HU_EXC_PIECES_57, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-p", HU_EXC_PIECES_58, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-x", HU_EXC_PIECES_59, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-|", HU_EXC_PIECES_60, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":-}", HU_EXC_PIECES_61, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":/", HU_EXC_PIECES_62, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":0", HU_EXC_PIECES_63, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":1", HU_EXC_PIECES_64, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":3", HU_EXC_PIECES_65, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":>", HU_EXC_PIECES_66, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":D", HU_EXC_PIECES_67, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":O", HU_EXC_PIECES_68, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":P", HU_EXC_PIECES_69, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":X", HU_EXC_PIECES_70, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":]", HU_EXC_PIECES_71, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":o", HU_EXC_PIECES_72, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":o)", HU_EXC_PIECES_73, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":p", HU_EXC_PIECES_74, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":x", HU_EXC_PIECES_75, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":|", HU_EXC_PIECES_76, false, "HU_ABBR_EXC"),
        StaticWordException::unit(":}", HU_EXC_PIECES_77, false, "HU_ABBR_EXC"),
        StaticWordException::unit(";)", HU_EXC_PIECES_78, false, "HU_ABBR_EXC"),
        StaticWordException::unit(";-)", HU_EXC_PIECES_79, false, "HU_ABBR_EXC"),
        StaticWordException::unit(";-D", HU_EXC_PIECES_80, false, "HU_ABBR_EXC"),
        StaticWordException::unit(";D", HU_EXC_PIECES_81, false, "HU_ABBR_EXC"),
        StaticWordException::unit(";_;", HU_EXC_PIECES_82, false, "HU_ABBR_EXC"),
        StaticWordException::unit("<.<", HU_EXC_PIECES_83, false, "HU_ABBR_EXC"),
        StaticWordException::unit("</3", HU_EXC_PIECES_84, false, "HU_ABBR_EXC"),
        StaticWordException::unit("<3", HU_EXC_PIECES_85, false, "HU_ABBR_EXC"),
        StaticWordException::unit("<33", HU_EXC_PIECES_86, false, "HU_ABBR_EXC"),
        StaticWordException::unit("<333", HU_EXC_PIECES_87, false, "HU_ABBR_EXC"),
        StaticWordException::unit("<space>", HU_EXC_PIECES_88, false, "HU_ABBR_EXC"),
        StaticWordException::unit("=(", HU_EXC_PIECES_89, false, "HU_ABBR_EXC"),
        StaticWordException::unit("=)", HU_EXC_PIECES_90, false, "HU_ABBR_EXC"),
        StaticWordException::unit("=/", HU_EXC_PIECES_91, false, "HU_ABBR_EXC"),
        StaticWordException::unit("=3", HU_EXC_PIECES_92, false, "HU_ABBR_EXC"),
        StaticWordException::unit("=D", HU_EXC_PIECES_93, false, "HU_ABBR_EXC"),
        StaticWordException::unit("=[", HU_EXC_PIECES_94, false, "HU_ABBR_EXC"),
        StaticWordException::unit("=]", HU_EXC_PIECES_95, false, "HU_ABBR_EXC"),
        StaticWordException::unit("=|", HU_EXC_PIECES_96, false, "HU_ABBR_EXC"),
        StaticWordException::unit(">.<", HU_EXC_PIECES_97, false, "HU_ABBR_EXC"),
        StaticWordException::unit(">.>", HU_EXC_PIECES_98, false, "HU_ABBR_EXC"),
        StaticWordException::unit(">:(", HU_EXC_PIECES_99, false, "HU_ABBR_EXC"),
        StaticWordException::unit(">:o", HU_EXC_PIECES_100, false, "HU_ABBR_EXC"),
        StaticWordException::unit("><(((*>", HU_EXC_PIECES_101, false, "HU_ABBR_EXC"),
        StaticWordException::unit("@_@", HU_EXC_PIECES_102, false, "HU_ABBR_EXC"),
        StaticWordException::unit("A.", HU_EXC_PIECES_103, false, "HU_ABBR_EXC"),
        StaticWordException::unit("AG.", HU_EXC_PIECES_104, false, "HU_ABBR_EXC"),
        StaticWordException::unit("AkH.", HU_EXC_PIECES_105, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Aö.", HU_EXC_PIECES_106, false, "HU_ABBR_EXC"),
        StaticWordException::unit("B.", HU_EXC_PIECES_107, false, "HU_ABBR_EXC"),
        StaticWordException::unit("B.CS.", HU_EXC_PIECES_108, false, "HU_ABBR_EXC"),
        StaticWordException::unit("B.S.", HU_EXC_PIECES_109, false, "HU_ABBR_EXC"),
        StaticWordException::unit("B.Sc.", HU_EXC_PIECES_110, false, "HU_ABBR_EXC"),
        StaticWordException::unit("B.ú.é.k.", HU_EXC_PIECES_111, false, "HU_ABBR_EXC"),
        StaticWordException::unit("BE.", HU_EXC_PIECES_112, false, "HU_ABBR_EXC"),
        StaticWordException::unit("BEK.", HU_EXC_PIECES_113, false, "HU_ABBR_EXC"),
        StaticWordException::unit("BSC.", HU_EXC_PIECES_114, false, "HU_ABBR_EXC"),
        StaticWordException::unit("BSc.", HU_EXC_PIECES_115, false, "HU_ABBR_EXC"),
        StaticWordException::unit("BTK.", HU_EXC_PIECES_116, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Bat.", HU_EXC_PIECES_117, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Be.", HU_EXC_PIECES_118, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Bek.", HU_EXC_PIECES_119, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Bfok.", HU_EXC_PIECES_120, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Bk.", HU_EXC_PIECES_121, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Bp.", HU_EXC_PIECES_122, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Bros.", HU_EXC_PIECES_123, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Bt.", HU_EXC_PIECES_124, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Btk.", HU_EXC_PIECES_125, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Btke.", HU_EXC_PIECES_126, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Btét.", HU_EXC_PIECES_127, false, "HU_ABBR_EXC"),
        StaticWordException::unit("C++", HU_EXC_PIECES_128, false, "HU_ABBR_EXC"),
        StaticWordException::unit("C.", HU_EXC_PIECES_129, false, "HU_ABBR_EXC"),
        StaticWordException::unit("CSC.", HU_EXC_PIECES_130, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Cal.", HU_EXC_PIECES_131, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Cg.", HU_EXC_PIECES_132, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Cgf.", HU_EXC_PIECES_133, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Cgt.", HU_EXC_PIECES_134, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Cia.", HU_EXC_PIECES_135, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Co.", HU_EXC_PIECES_136, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Colo.", HU_EXC_PIECES_137, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Comp.", HU_EXC_PIECES_138, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Copr.", HU_EXC_PIECES_139, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Corp.", HU_EXC_PIECES_140, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Cos.", HU_EXC_PIECES_141, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Cs.", HU_EXC_PIECES_142, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Csc.", HU_EXC_PIECES_143, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Csop.", HU_EXC_PIECES_144, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Cstv.", HU_EXC_PIECES_145, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ctv.", HU_EXC_PIECES_146, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ctvr.", HU_EXC_PIECES_147, false, "HU_ABBR_EXC"),
        StaticWordException::unit("D.", HU_EXC_PIECES_148, false, "HU_ABBR_EXC"),
        StaticWordException::unit("DR.", HU_EXC_PIECES_149, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Dipl.", HU_EXC_PIECES_150, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Dr.", HU_EXC_PIECES_151, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Dsz.", HU_EXC_PIECES_152, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Dzs.", HU_EXC_PIECES_153, false, "HU_ABBR_EXC"),
        StaticWordException::unit("E.", HU_EXC_PIECES_154, false, "HU_ABBR_EXC"),
        StaticWordException::unit("EK.", HU_EXC_PIECES_155, false, "HU_ABBR_EXC"),
        StaticWordException::unit("EU.", HU_EXC_PIECES_156, false, "HU_ABBR_EXC"),
        StaticWordException::unit("F.", HU_EXC_PIECES_157, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Fla.", HU_EXC_PIECES_158, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Folyt.", HU_EXC_PIECES_159, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Fpk.", HU_EXC_PIECES_160, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Főszerk.", HU_EXC_PIECES_161, false, "HU_ABBR_EXC"),
        StaticWordException::unit("G.", HU_EXC_PIECES_162, false, "HU_ABBR_EXC"),
        StaticWordException::unit("GK.", HU_EXC_PIECES_163, false, "HU_ABBR_EXC"),
        StaticWordException::unit("GM.", HU_EXC_PIECES_164, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Gfv.", HU_EXC_PIECES_165, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Gmk.", HU_EXC_PIECES_166, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Gr.", HU_EXC_PIECES_167, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Group.", HU_EXC_PIECES_168, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Gt.", HU_EXC_PIECES_169, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Gy.", HU_EXC_PIECES_170, false, "HU_ABBR_EXC"),
        StaticWordException::unit("H.", HU_EXC_PIECES_171, false, "HU_ABBR_EXC"),
        StaticWordException::unit("HKsz.", HU_EXC_PIECES_172, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Hmvh.", HU_EXC_PIECES_173, false, "HU_ABBR_EXC"),
        StaticWordException::unit("I.", HU_EXC_PIECES_174, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ifj.", HU_EXC_PIECES_175, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Inc.", HU_EXC_PIECES_176, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Inform.", HU_EXC_PIECES_177, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Int.", HU_EXC_PIECES_178, false, "HU_ABBR_EXC"),
        StaticWordException::unit("J.", HU_EXC_PIECES_179, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Jr.", HU_EXC_PIECES_180, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Jv.", HU_EXC_PIECES_181, false, "HU_ABBR_EXC"),
        StaticWordException::unit("K.", HU_EXC_PIECES_182, false, "HU_ABBR_EXC"),
        StaticWordException::unit("K.m.f.", HU_EXC_PIECES_183, false, "HU_ABBR_EXC"),
        StaticWordException::unit("KB.", HU_EXC_PIECES_184, false, "HU_ABBR_EXC"),
        StaticWordException::unit("KER.", HU_EXC_PIECES_185, false, "HU_ABBR_EXC"),
        StaticWordException::unit("KFT.", HU_EXC_PIECES_186, false, "HU_ABBR_EXC"),
        StaticWordException::unit("KRT.", HU_EXC_PIECES_187, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Kb.", HU_EXC_PIECES_188, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ker.", HU_EXC_PIECES_189, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Kft.", HU_EXC_PIECES_190, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Kg.", HU_EXC_PIECES_191, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Kht.", HU_EXC_PIECES_192, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Kkt.", HU_EXC_PIECES_193, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Kong.", HU_EXC_PIECES_194, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Korm.", HU_EXC_PIECES_195, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Kr.", HU_EXC_PIECES_196, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Kr.e.", HU_EXC_PIECES_197, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Kr.u.", HU_EXC_PIECES_198, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Krt.", HU_EXC_PIECES_199, false, "HU_ABBR_EXC"),
        StaticWordException::unit("L.", HU_EXC_PIECES_200, false, "HU_ABBR_EXC"),
        StaticWordException::unit("LB.", HU_EXC_PIECES_201, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Llc.", HU_EXC_PIECES_202, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ltd.", HU_EXC_PIECES_203, false, "HU_ABBR_EXC"),
        StaticWordException::unit("M.", HU_EXC_PIECES_204, false, "HU_ABBR_EXC"),
        StaticWordException::unit("M.A.", HU_EXC_PIECES_205, false, "HU_ABBR_EXC"),
        StaticWordException::unit("M.S.", HU_EXC_PIECES_206, false, "HU_ABBR_EXC"),
        StaticWordException::unit("M.SC.", HU_EXC_PIECES_207, false, "HU_ABBR_EXC"),
        StaticWordException::unit("M.Sc.", HU_EXC_PIECES_208, false, "HU_ABBR_EXC"),
        StaticWordException::unit("MA.", HU_EXC_PIECES_209, false, "HU_ABBR_EXC"),
        StaticWordException::unit("MH.", HU_EXC_PIECES_210, false, "HU_ABBR_EXC"),
        StaticWordException::unit("MSC.", HU_EXC_PIECES_211, false, "HU_ABBR_EXC"),
        StaticWordException::unit("MSc.", HU_EXC_PIECES_212, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Mass.", HU_EXC_PIECES_213, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Max.", HU_EXC_PIECES_214, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Mlle.", HU_EXC_PIECES_215, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Mme.", HU_EXC_PIECES_216, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Mo.", HU_EXC_PIECES_217, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Mr.", HU_EXC_PIECES_218, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Mrs.", HU_EXC_PIECES_219, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ms.", HU_EXC_PIECES_220, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Mt.", HU_EXC_PIECES_221, false, "HU_ABBR_EXC"),
        StaticWordException::unit("N.", HU_EXC_PIECES_222, false, "HU_ABBR_EXC"),
        StaticWordException::unit("N.N.", HU_EXC_PIECES_223, false, "HU_ABBR_EXC"),
        StaticWordException::unit("NB.", HU_EXC_PIECES_224, false, "HU_ABBR_EXC"),
        StaticWordException::unit("NBr.", HU_EXC_PIECES_225, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Nat.", HU_EXC_PIECES_226, false, "HU_ABBR_EXC"),
        StaticWordException::unit("No.", HU_EXC_PIECES_227, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Nr.", HU_EXC_PIECES_228, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ny.", HU_EXC_PIECES_229, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Nyh.", HU_EXC_PIECES_230, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Nyr.", HU_EXC_PIECES_231, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Nyrt.", HU_EXC_PIECES_232, false, "HU_ABBR_EXC"),
        StaticWordException::unit("O.", HU_EXC_PIECES_233, false, "HU_ABBR_EXC"),
        StaticWordException::unit("O.O", HU_EXC_PIECES_234, false, "HU_ABBR_EXC"),
        StaticWordException::unit("O.o", HU_EXC_PIECES_235, false, "HU_ABBR_EXC"),
        StaticWordException::unit("OJ.", HU_EXC_PIECES_236, false, "HU_ABBR_EXC"),
        StaticWordException::unit("O_O", HU_EXC_PIECES_237, false, "HU_ABBR_EXC"),
        StaticWordException::unit("O_o", HU_EXC_PIECES_238, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Op.", HU_EXC_PIECES_239, false, "HU_ABBR_EXC"),
        StaticWordException::unit("P.", HU_EXC_PIECES_240, false, "HU_ABBR_EXC"),
        StaticWordException::unit("P.H.", HU_EXC_PIECES_241, false, "HU_ABBR_EXC"),
        StaticWordException::unit("P.S.", HU_EXC_PIECES_242, false, "HU_ABBR_EXC"),
        StaticWordException::unit("PH.D.", HU_EXC_PIECES_243, false, "HU_ABBR_EXC"),
        StaticWordException::unit("PHD.", HU_EXC_PIECES_244, false, "HU_ABBR_EXC"),
        StaticWordException::unit("PROF.", HU_EXC_PIECES_245, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Pf.", HU_EXC_PIECES_246, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ph.D", HU_EXC_PIECES_247, false, "HU_ABBR_EXC"),
        StaticWordException::unit("PhD.", HU_EXC_PIECES_248, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Pk.", HU_EXC_PIECES_249, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Pl.", HU_EXC_PIECES_250, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Plc.", HU_EXC_PIECES_251, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Pp.", HU_EXC_PIECES_252, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Proc.", HU_EXC_PIECES_253, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Prof.", HU_EXC_PIECES_254, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ptk.", HU_EXC_PIECES_255, false, "HU_ABBR_EXC"),
        StaticWordException::unit("R.", HU_EXC_PIECES_256, false, "HU_ABBR_EXC"),
        StaticWordException::unit("RT.", HU_EXC_PIECES_257, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Rer.", HU_EXC_PIECES_258, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Rt.", HU_EXC_PIECES_259, false, "HU_ABBR_EXC"),
        StaticWordException::unit("S.", HU_EXC_PIECES_260, false, "HU_ABBR_EXC"),
        StaticWordException::unit("S.B.", HU_EXC_PIECES_261, false, "HU_ABBR_EXC"),
        StaticWordException::unit("SZOLG.", HU_EXC_PIECES_262, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Salg.", HU_EXC_PIECES_263, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Sch.", HU_EXC_PIECES_264, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Spa.", HU_EXC_PIECES_265, false, "HU_ABBR_EXC"),
        StaticWordException::unit("St.", HU_EXC_PIECES_266, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Sz.", HU_EXC_PIECES_267, false, "HU_ABBR_EXC"),
        StaticWordException::unit("SzRt.", HU_EXC_PIECES_268, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Szerk.", HU_EXC_PIECES_269, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Szfv.", HU_EXC_PIECES_270, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Szjt.", HU_EXC_PIECES_271, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Szolg.", HU_EXC_PIECES_272, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Szt.", HU_EXC_PIECES_273, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Sztv.", HU_EXC_PIECES_274, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Szvt.", HU_EXC_PIECES_275, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Számv.", HU_EXC_PIECES_276, false, "HU_ABBR_EXC"),
        StaticWordException::unit("T.", HU_EXC_PIECES_277, false, "HU_ABBR_EXC"),
        StaticWordException::unit("TEL.", HU_EXC_PIECES_278, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Tel.", HU_EXC_PIECES_279, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ty.", HU_EXC_PIECES_280, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Tyr.", HU_EXC_PIECES_281, false, "HU_ABBR_EXC"),
        StaticWordException::unit("U.", HU_EXC_PIECES_282, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ui.", HU_EXC_PIECES_283, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ut.", HU_EXC_PIECES_284, false, "HU_ABBR_EXC"),
        StaticWordException::unit("V.", HU_EXC_PIECES_285, false, "HU_ABBR_EXC"),
        StaticWordException::unit("V.V", HU_EXC_PIECES_286, false, "HU_ABBR_EXC"),
        StaticWordException::unit("VB.", HU_EXC_PIECES_287, false, "HU_ABBR_EXC"),
        StaticWordException::unit("V_V", HU_EXC_PIECES_288, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Vcs.", HU_EXC_PIECES_289, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Vhr.", HU_EXC_PIECES_290, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Vht.", HU_EXC_PIECES_291, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Várm.", HU_EXC_PIECES_292, false, "HU_ABBR_EXC"),
        StaticWordException::unit("W.", HU_EXC_PIECES_293, false, "HU_ABBR_EXC"),
        StaticWordException::unit("X.", HU_EXC_PIECES_294, false, "HU_ABBR_EXC"),
        StaticWordException::unit("X.Y.", HU_EXC_PIECES_295, false, "HU_ABBR_EXC"),
        StaticWordException::unit("XD", HU_EXC_PIECES_296, false, "HU_ABBR_EXC"),
        StaticWordException::unit("XDD", HU_EXC_PIECES_297, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Y.", HU_EXC_PIECES_298, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Z.", HU_EXC_PIECES_299, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Zrt.", HU_EXC_PIECES_300, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Zs.", HU_EXC_PIECES_301, false, "HU_ABBR_EXC"),
        StaticWordException::unit("[-:", HU_EXC_PIECES_302, false, "HU_ABBR_EXC"),
        StaticWordException::unit("[:", HU_EXC_PIECES_303, false, "HU_ABBR_EXC"),
        StaticWordException::unit("[=", HU_EXC_PIECES_304, false, "HU_ABBR_EXC"),
        StaticWordException::unit("\\\")", HU_EXC_PIECES_305, false, "HU_ABBR_EXC"),
        StaticWordException::unit("\\n", HU_EXC_PIECES_306, false, "HU_ABBR_EXC"),
        StaticWordException::unit("\\t", HU_EXC_PIECES_307, false, "HU_ABBR_EXC"),
        StaticWordException::unit("]=", HU_EXC_PIECES_308, false, "HU_ABBR_EXC"),
        StaticWordException::unit("^_^", HU_EXC_PIECES_309, false, "HU_ABBR_EXC"),
        StaticWordException::unit("^__^", HU_EXC_PIECES_310, false, "HU_ABBR_EXC"),
        StaticWordException::unit("^___^", HU_EXC_PIECES_311, false, "HU_ABBR_EXC"),
        StaticWordException::unit("a.", HU_EXC_PIECES_312, false, "HU_ABBR_EXC"),
        StaticWordException::unit("a.C.", HU_EXC_PIECES_313, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ac.", HU_EXC_PIECES_314, false, "HU_ABBR_EXC"),
        StaticWordException::unit("adj.", HU_EXC_PIECES_315, false, "HU_ABBR_EXC"),
        StaticWordException::unit("adm.", HU_EXC_PIECES_316, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ag.", HU_EXC_PIECES_317, false, "HU_ABBR_EXC"),
        StaticWordException::unit("agit.", HU_EXC_PIECES_318, false, "HU_ABBR_EXC"),
        StaticWordException::unit("alez.", HU_EXC_PIECES_319, false, "HU_ABBR_EXC"),
        StaticWordException::unit("alk.", HU_EXC_PIECES_320, false, "HU_ABBR_EXC"),
        StaticWordException::unit("all.", HU_EXC_PIECES_321, false, "HU_ABBR_EXC"),
        StaticWordException::unit("altbgy.", HU_EXC_PIECES_322, false, "HU_ABBR_EXC"),
        StaticWordException::unit("an.", HU_EXC_PIECES_323, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ang.", HU_EXC_PIECES_324, false, "HU_ABBR_EXC"),
        StaticWordException::unit("arch.", HU_EXC_PIECES_325, false, "HU_ABBR_EXC"),
        StaticWordException::unit("at.", HU_EXC_PIECES_326, false, "HU_ABBR_EXC"),
        StaticWordException::unit("atc.", HU_EXC_PIECES_327, false, "HU_ABBR_EXC"),
        StaticWordException::unit("aug.", HU_EXC_PIECES_328, false, "HU_ABBR_EXC"),
        StaticWordException::unit("b.", HU_EXC_PIECES_329, false, "HU_ABBR_EXC"),
        StaticWordException::unit("b.a.", HU_EXC_PIECES_330, false, "HU_ABBR_EXC"),
        StaticWordException::unit("b.s.", HU_EXC_PIECES_331, false, "HU_ABBR_EXC"),
        StaticWordException::unit("b.sc.", HU_EXC_PIECES_332, false, "HU_ABBR_EXC"),
        StaticWordException::unit("bek.", HU_EXC_PIECES_333, false, "HU_ABBR_EXC"),
        StaticWordException::unit("belker.", HU_EXC_PIECES_334, false, "HU_ABBR_EXC"),
        StaticWordException::unit("berend.", HU_EXC_PIECES_335, false, "HU_ABBR_EXC"),
        StaticWordException::unit("biz.", HU_EXC_PIECES_336, false, "HU_ABBR_EXC"),
        StaticWordException::unit("bizt.", HU_EXC_PIECES_337, false, "HU_ABBR_EXC"),
        StaticWordException::unit("bo.", HU_EXC_PIECES_338, false, "HU_ABBR_EXC"),
        StaticWordException::unit("bp.", HU_EXC_PIECES_339, false, "HU_ABBR_EXC"),
        StaticWordException::unit("br.", HU_EXC_PIECES_340, false, "HU_ABBR_EXC"),
        StaticWordException::unit("bsc.", HU_EXC_PIECES_341, false, "HU_ABBR_EXC"),
        StaticWordException::unit("bt.", HU_EXC_PIECES_342, false, "HU_ABBR_EXC"),
        StaticWordException::unit("btk.", HU_EXC_PIECES_343, false, "HU_ABBR_EXC"),
        StaticWordException::unit("c.", HU_EXC_PIECES_344, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ca.", HU_EXC_PIECES_345, false, "HU_ABBR_EXC"),
        StaticWordException::unit("cc.", HU_EXC_PIECES_346, false, "HU_ABBR_EXC"),
        StaticWordException::unit("cca.", HU_EXC_PIECES_347, false, "HU_ABBR_EXC"),
        StaticWordException::unit("cf.", HU_EXC_PIECES_348, false, "HU_ABBR_EXC"),
        StaticWordException::unit("cif.", HU_EXC_PIECES_349, false, "HU_ABBR_EXC"),
        StaticWordException::unit("co.", HU_EXC_PIECES_350, false, "HU_ABBR_EXC"),
        StaticWordException::unit("corp.", HU_EXC_PIECES_351, false, "HU_ABBR_EXC"),
        StaticWordException::unit("cos.", HU_EXC_PIECES_352, false, "HU_ABBR_EXC"),
        StaticWordException::unit("cs.", HU_EXC_PIECES_353, false, "HU_ABBR_EXC"),
        StaticWordException::unit("csc.", HU_EXC_PIECES_354, false, "HU_ABBR_EXC"),
        StaticWordException::unit("csüt.", HU_EXC_PIECES_355, false, "HU_ABBR_EXC"),
        StaticWordException::unit("cső.", HU_EXC_PIECES_356, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ctv.", HU_EXC_PIECES_357, false, "HU_ABBR_EXC"),
        StaticWordException::unit("d.", HU_EXC_PIECES_358, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dbj.", HU_EXC_PIECES_359, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dd.", HU_EXC_PIECES_360, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ddr.", HU_EXC_PIECES_361, false, "HU_ABBR_EXC"),
        StaticWordException::unit("de.", HU_EXC_PIECES_362, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dec.", HU_EXC_PIECES_363, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dikt.", HU_EXC_PIECES_364, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dipl.", HU_EXC_PIECES_365, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dj.", HU_EXC_PIECES_366, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dk.", HU_EXC_PIECES_367, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dl.", HU_EXC_PIECES_368, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dny.", HU_EXC_PIECES_369, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dolg.", HU_EXC_PIECES_370, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dr.", HU_EXC_PIECES_371, false, "HU_ABBR_EXC"),
        StaticWordException::unit("du.", HU_EXC_PIECES_372, false, "HU_ABBR_EXC"),
        StaticWordException::unit("dzs.", HU_EXC_PIECES_373, false, "HU_ABBR_EXC"),
        StaticWordException::unit("e.", HU_EXC_PIECES_374, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ea.", HU_EXC_PIECES_375, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ed.", HU_EXC_PIECES_376, false, "HU_ABBR_EXC"),
        StaticWordException::unit("eff.", HU_EXC_PIECES_377, false, "HU_ABBR_EXC"),
        StaticWordException::unit("egyh.", HU_EXC_PIECES_378, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ell.", HU_EXC_PIECES_379, false, "HU_ABBR_EXC"),
        StaticWordException::unit("elv.", HU_EXC_PIECES_380, false, "HU_ABBR_EXC"),
        StaticWordException::unit("elvt.", HU_EXC_PIECES_381, false, "HU_ABBR_EXC"),
        StaticWordException::unit("em.", HU_EXC_PIECES_382, false, "HU_ABBR_EXC"),
        StaticWordException::unit("eng.", HU_EXC_PIECES_383, false, "HU_ABBR_EXC"),
        StaticWordException::unit("eny.", HU_EXC_PIECES_384, false, "HU_ABBR_EXC"),
        StaticWordException::unit("et.", HU_EXC_PIECES_385, false, "HU_ABBR_EXC"),
        StaticWordException::unit("etc.", HU_EXC_PIECES_386, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ev.", HU_EXC_PIECES_387, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ezr.", HU_EXC_PIECES_388, false, "HU_ABBR_EXC"),
        StaticWordException::unit("eü.", HU_EXC_PIECES_389, false, "HU_ABBR_EXC"),
        StaticWordException::unit("f.", HU_EXC_PIECES_390, false, "HU_ABBR_EXC"),
        StaticWordException::unit("f.h.", HU_EXC_PIECES_391, false, "HU_ABBR_EXC"),
        StaticWordException::unit("f.é.", HU_EXC_PIECES_392, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fam.", HU_EXC_PIECES_393, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fb.", HU_EXC_PIECES_394, false, "HU_ABBR_EXC"),
        StaticWordException::unit("febr.", HU_EXC_PIECES_395, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fej.", HU_EXC_PIECES_396, false, "HU_ABBR_EXC"),
        StaticWordException::unit("felv.", HU_EXC_PIECES_397, false, "HU_ABBR_EXC"),
        StaticWordException::unit("felügy.", HU_EXC_PIECES_398, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ff.", HU_EXC_PIECES_399, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ffi.", HU_EXC_PIECES_400, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fhdgy.", HU_EXC_PIECES_401, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fil.", HU_EXC_PIECES_402, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fiz.", HU_EXC_PIECES_403, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fm.", HU_EXC_PIECES_404, false, "HU_ABBR_EXC"),
        StaticWordException::unit("foglalk.", HU_EXC_PIECES_405, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ford.", HU_EXC_PIECES_406, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fp.", HU_EXC_PIECES_407, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fr.", HU_EXC_PIECES_408, false, "HU_ABBR_EXC"),
        StaticWordException::unit("frsz.", HU_EXC_PIECES_409, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fszla.", HU_EXC_PIECES_410, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fszt.", HU_EXC_PIECES_411, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ft.", HU_EXC_PIECES_412, false, "HU_ABBR_EXC"),
        StaticWordException::unit("fuv.", HU_EXC_PIECES_413, false, "HU_ABBR_EXC"),
        StaticWordException::unit("főig.", HU_EXC_PIECES_414, false, "HU_ABBR_EXC"),
        StaticWordException::unit("főisk.", HU_EXC_PIECES_415, false, "HU_ABBR_EXC"),
        StaticWordException::unit("főtörm.", HU_EXC_PIECES_416, false, "HU_ABBR_EXC"),
        StaticWordException::unit("főv.", HU_EXC_PIECES_417, false, "HU_ABBR_EXC"),
        StaticWordException::unit("g.", HU_EXC_PIECES_418, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gazd.", HU_EXC_PIECES_419, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gimn.", HU_EXC_PIECES_420, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gk.", HU_EXC_PIECES_421, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gkv.", HU_EXC_PIECES_422, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gmk.", HU_EXC_PIECES_423, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gondn.", HU_EXC_PIECES_424, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gr.", HU_EXC_PIECES_425, false, "HU_ABBR_EXC"),
        StaticWordException::unit("grav.", HU_EXC_PIECES_426, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gy.", HU_EXC_PIECES_427, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gyak.", HU_EXC_PIECES_428, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gyártm.", HU_EXC_PIECES_429, false, "HU_ABBR_EXC"),
        StaticWordException::unit("gör.", HU_EXC_PIECES_430, false, "HU_ABBR_EXC"),
        StaticWordException::unit("h.", HU_EXC_PIECES_431, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hads.", HU_EXC_PIECES_432, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hallg.", HU_EXC_PIECES_433, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hdm.", HU_EXC_PIECES_434, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hdp.", HU_EXC_PIECES_435, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hds.", HU_EXC_PIECES_436, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hg.", HU_EXC_PIECES_437, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hiv.", HU_EXC_PIECES_438, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hk.", HU_EXC_PIECES_439, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hm.", HU_EXC_PIECES_440, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ho.", HU_EXC_PIECES_441, false, "HU_ABBR_EXC"),
        StaticWordException::unit("honv.", HU_EXC_PIECES_442, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hp.", HU_EXC_PIECES_443, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hr.", HU_EXC_PIECES_444, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hrsz.", HU_EXC_PIECES_445, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hsz.", HU_EXC_PIECES_446, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ht.", HU_EXC_PIECES_447, false, "HU_ABBR_EXC"),
        StaticWordException::unit("htb.", HU_EXC_PIECES_448, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hv.", HU_EXC_PIECES_449, false, "HU_ABBR_EXC"),
        StaticWordException::unit("hőm.", HU_EXC_PIECES_450, false, "HU_ABBR_EXC"),
        StaticWordException::unit("i.", HU_EXC_PIECES_451, false, "HU_ABBR_EXC"),
        StaticWordException::unit("i.e.", HU_EXC_PIECES_452, false, "HU_ABBR_EXC"),
        StaticWordException::unit("i.sz.", HU_EXC_PIECES_453, false, "HU_ABBR_EXC"),
        StaticWordException::unit("id.", HU_EXC_PIECES_454, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ie.", HU_EXC_PIECES_455, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ifj.", HU_EXC_PIECES_456, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ig.", HU_EXC_PIECES_457, false, "HU_ABBR_EXC"),
        StaticWordException::unit("igh.", HU_EXC_PIECES_458, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ill.", HU_EXC_PIECES_459, false, "HU_ABBR_EXC"),
        StaticWordException::unit("imp.", HU_EXC_PIECES_460, false, "HU_ABBR_EXC"),
        StaticWordException::unit("inc.", HU_EXC_PIECES_461, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ind.", HU_EXC_PIECES_462, false, "HU_ABBR_EXC"),
        StaticWordException::unit("inform.", HU_EXC_PIECES_463, false, "HU_ABBR_EXC"),
        StaticWordException::unit("inic.", HU_EXC_PIECES_464, false, "HU_ABBR_EXC"),
        StaticWordException::unit("int.", HU_EXC_PIECES_465, false, "HU_ABBR_EXC"),
        StaticWordException::unit("io.", HU_EXC_PIECES_466, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ip.", HU_EXC_PIECES_467, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ir.", HU_EXC_PIECES_468, false, "HU_ABBR_EXC"),
        StaticWordException::unit("irod.", HU_EXC_PIECES_469, false, "HU_ABBR_EXC"),
        StaticWordException::unit("isk.", HU_EXC_PIECES_470, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ism.", HU_EXC_PIECES_471, false, "HU_ABBR_EXC"),
        StaticWordException::unit("izr.", HU_EXC_PIECES_472, false, "HU_ABBR_EXC"),
        StaticWordException::unit("iá.", HU_EXC_PIECES_473, false, "HU_ABBR_EXC"),
        StaticWordException::unit("j.", HU_EXC_PIECES_474, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jan.", HU_EXC_PIECES_475, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jav.", HU_EXC_PIECES_476, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jegyz.", HU_EXC_PIECES_477, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jgmk.", HU_EXC_PIECES_478, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jjv.", HU_EXC_PIECES_479, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jkv.", HU_EXC_PIECES_480, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jogh.", HU_EXC_PIECES_481, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jogt.", HU_EXC_PIECES_482, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jr.", HU_EXC_PIECES_483, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jvb.", HU_EXC_PIECES_484, false, "HU_ABBR_EXC"),
        StaticWordException::unit("júl.", HU_EXC_PIECES_485, false, "HU_ABBR_EXC"),
        StaticWordException::unit("jún.", HU_EXC_PIECES_486, false, "HU_ABBR_EXC"),
        StaticWordException::unit("k.", HU_EXC_PIECES_487, false, "HU_ABBR_EXC"),
        StaticWordException::unit("karb.", HU_EXC_PIECES_488, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kat.", HU_EXC_PIECES_489, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kath.", HU_EXC_PIECES_490, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kb.", HU_EXC_PIECES_491, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kcs.", HU_EXC_PIECES_492, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kd.", HU_EXC_PIECES_493, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ker.", HU_EXC_PIECES_494, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kf.", HU_EXC_PIECES_495, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kft.", HU_EXC_PIECES_496, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kht.", HU_EXC_PIECES_497, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kir.", HU_EXC_PIECES_498, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kirend.", HU_EXC_PIECES_499, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kisip.", HU_EXC_PIECES_500, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kiv.", HU_EXC_PIECES_501, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kk.", HU_EXC_PIECES_502, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kkt.", HU_EXC_PIECES_503, false, "HU_ABBR_EXC"),
        StaticWordException::unit("klin.", HU_EXC_PIECES_504, false, "HU_ABBR_EXC"),
        StaticWordException::unit("km.", HU_EXC_PIECES_505, false, "HU_ABBR_EXC"),
        StaticWordException::unit("korm.", HU_EXC_PIECES_506, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kp.", HU_EXC_PIECES_507, false, "HU_ABBR_EXC"),
        StaticWordException::unit("krt.", HU_EXC_PIECES_508, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kt.", HU_EXC_PIECES_509, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ktsg.", HU_EXC_PIECES_510, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kult.", HU_EXC_PIECES_511, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kv.", HU_EXC_PIECES_512, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kve.", HU_EXC_PIECES_513, false, "HU_ABBR_EXC"),
        StaticWordException::unit("képv.", HU_EXC_PIECES_514, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kísérl.", HU_EXC_PIECES_515, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kóth.", HU_EXC_PIECES_516, false, "HU_ABBR_EXC"),
        StaticWordException::unit("könyvt.", HU_EXC_PIECES_517, false, "HU_ABBR_EXC"),
        StaticWordException::unit("körz.", HU_EXC_PIECES_518, false, "HU_ABBR_EXC"),
        StaticWordException::unit("köv.", HU_EXC_PIECES_519, false, "HU_ABBR_EXC"),
        StaticWordException::unit("közj.", HU_EXC_PIECES_520, false, "HU_ABBR_EXC"),
        StaticWordException::unit("közl.", HU_EXC_PIECES_521, false, "HU_ABBR_EXC"),
        StaticWordException::unit("közp.", HU_EXC_PIECES_522, false, "HU_ABBR_EXC"),
        StaticWordException::unit("közt.", HU_EXC_PIECES_523, false, "HU_ABBR_EXC"),
        StaticWordException::unit("kü.", HU_EXC_PIECES_524, false, "HU_ABBR_EXC"),
        StaticWordException::unit("l.", HU_EXC_PIECES_525, false, "HU_ABBR_EXC"),
        StaticWordException::unit("lat.", HU_EXC_PIECES_526, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ld.", HU_EXC_PIECES_527, false, "HU_ABBR_EXC"),
        StaticWordException::unit("legs.", HU_EXC_PIECES_528, false, "HU_ABBR_EXC"),
        StaticWordException::unit("lg.", HU_EXC_PIECES_529, false, "HU_ABBR_EXC"),
        StaticWordException::unit("lgv.", HU_EXC_PIECES_530, false, "HU_ABBR_EXC"),
        StaticWordException::unit("loc.", HU_EXC_PIECES_531, false, "HU_ABBR_EXC"),
        StaticWordException::unit("lt.", HU_EXC_PIECES_532, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ltd.", HU_EXC_PIECES_533, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ltp.", HU_EXC_PIECES_534, false, "HU_ABBR_EXC"),
        StaticWordException::unit("luth.", HU_EXC_PIECES_535, false, "HU_ABBR_EXC"),
        StaticWordException::unit("m.", HU_EXC_PIECES_536, false, "HU_ABBR_EXC"),
        StaticWordException::unit("m.a.", HU_EXC_PIECES_537, false, "HU_ABBR_EXC"),
        StaticWordException::unit("m.s.", HU_EXC_PIECES_538, false, "HU_ABBR_EXC"),
        StaticWordException::unit("m.sc.", HU_EXC_PIECES_539, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ma.", HU_EXC_PIECES_540, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mat.", HU_EXC_PIECES_541, false, "HU_ABBR_EXC"),
        StaticWordException::unit("max.", HU_EXC_PIECES_542, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mb.", HU_EXC_PIECES_543, false, "HU_ABBR_EXC"),
        StaticWordException::unit("med.", HU_EXC_PIECES_544, false, "HU_ABBR_EXC"),
        StaticWordException::unit("megh.", HU_EXC_PIECES_545, false, "HU_ABBR_EXC"),
        StaticWordException::unit("met.", HU_EXC_PIECES_546, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mf.", HU_EXC_PIECES_547, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mfszt.", HU_EXC_PIECES_548, false, "HU_ABBR_EXC"),
        StaticWordException::unit("min.", HU_EXC_PIECES_549, false, "HU_ABBR_EXC"),
        StaticWordException::unit("miss.", HU_EXC_PIECES_550, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mjr.", HU_EXC_PIECES_551, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mjv.", HU_EXC_PIECES_552, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mk.", HU_EXC_PIECES_553, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mlle.", HU_EXC_PIECES_554, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mme.", HU_EXC_PIECES_555, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mn.", HU_EXC_PIECES_556, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mozg.", HU_EXC_PIECES_557, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mr.", HU_EXC_PIECES_558, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mrs.", HU_EXC_PIECES_559, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ms.", HU_EXC_PIECES_560, false, "HU_ABBR_EXC"),
        StaticWordException::unit("msc.", HU_EXC_PIECES_561, false, "HU_ABBR_EXC"),
        StaticWordException::unit("má.", HU_EXC_PIECES_562, false, "HU_ABBR_EXC"),
        StaticWordException::unit("máj.", HU_EXC_PIECES_563, false, "HU_ABBR_EXC"),
        StaticWordException::unit("márc.", HU_EXC_PIECES_564, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mé.", HU_EXC_PIECES_565, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mélt.", HU_EXC_PIECES_566, false, "HU_ABBR_EXC"),
        StaticWordException::unit("mü.", HU_EXC_PIECES_567, false, "HU_ABBR_EXC"),
        StaticWordException::unit("műh.", HU_EXC_PIECES_568, false, "HU_ABBR_EXC"),
        StaticWordException::unit("műsz.", HU_EXC_PIECES_569, false, "HU_ABBR_EXC"),
        StaticWordException::unit("műv.", HU_EXC_PIECES_570, false, "HU_ABBR_EXC"),
        StaticWordException::unit("művez.", HU_EXC_PIECES_571, false, "HU_ABBR_EXC"),
        StaticWordException::unit("n.", HU_EXC_PIECES_572, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nagyker.", HU_EXC_PIECES_573, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nagys.", HU_EXC_PIECES_574, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nat.", HU_EXC_PIECES_575, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nb.", HU_EXC_PIECES_576, false, "HU_ABBR_EXC"),
        StaticWordException::unit("neg.", HU_EXC_PIECES_577, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nk.", HU_EXC_PIECES_578, false, "HU_ABBR_EXC"),
        StaticWordException::unit("no.", HU_EXC_PIECES_579, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nov.", HU_EXC_PIECES_580, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nu.", HU_EXC_PIECES_581, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ny.", HU_EXC_PIECES_582, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nyilv.", HU_EXC_PIECES_583, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nyrt.", HU_EXC_PIECES_584, false, "HU_ABBR_EXC"),
        StaticWordException::unit("nyug.", HU_EXC_PIECES_585, false, "HU_ABBR_EXC"),
        StaticWordException::unit("o.", HU_EXC_PIECES_586, false, "HU_ABBR_EXC"),
        StaticWordException::unit("o.0", HU_EXC_PIECES_587, false, "HU_ABBR_EXC"),
        StaticWordException::unit("o.O", HU_EXC_PIECES_588, false, "HU_ABBR_EXC"),
        StaticWordException::unit("o.o", HU_EXC_PIECES_589, false, "HU_ABBR_EXC"),
        StaticWordException::unit("o_0", HU_EXC_PIECES_590, false, "HU_ABBR_EXC"),
        StaticWordException::unit("o_O", HU_EXC_PIECES_591, false, "HU_ABBR_EXC"),
        StaticWordException::unit("o_o", HU_EXC_PIECES_592, false, "HU_ABBR_EXC"),
        StaticWordException::unit("obj.", HU_EXC_PIECES_593, false, "HU_ABBR_EXC"),
        StaticWordException::unit("okl.", HU_EXC_PIECES_594, false, "HU_ABBR_EXC"),
        StaticWordException::unit("okt.", HU_EXC_PIECES_595, false, "HU_ABBR_EXC"),
        StaticWordException::unit("old.", HU_EXC_PIECES_596, false, "HU_ABBR_EXC"),
        StaticWordException::unit("olv.", HU_EXC_PIECES_597, false, "HU_ABBR_EXC"),
        StaticWordException::unit("orsz.", HU_EXC_PIECES_598, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ort.", HU_EXC_PIECES_599, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ov.", HU_EXC_PIECES_600, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ovh.", HU_EXC_PIECES_601, false, "HU_ABBR_EXC"),
        StaticWordException::unit("p.", HU_EXC_PIECES_602, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pf.", HU_EXC_PIECES_603, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pg.", HU_EXC_PIECES_604, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ph.d", HU_EXC_PIECES_605, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ph.d.", HU_EXC_PIECES_606, false, "HU_ABBR_EXC"),
        StaticWordException::unit("phd.", HU_EXC_PIECES_607, false, "HU_ABBR_EXC"),
        StaticWordException::unit("phil.", HU_EXC_PIECES_608, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pjt.", HU_EXC_PIECES_609, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pk.", HU_EXC_PIECES_610, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pl.", HU_EXC_PIECES_611, false, "HU_ABBR_EXC"),
        StaticWordException::unit("plb.", HU_EXC_PIECES_612, false, "HU_ABBR_EXC"),
        StaticWordException::unit("plc.", HU_EXC_PIECES_613, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pld.", HU_EXC_PIECES_614, false, "HU_ABBR_EXC"),
        StaticWordException::unit("plur.", HU_EXC_PIECES_615, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pol.", HU_EXC_PIECES_616, false, "HU_ABBR_EXC"),
        StaticWordException::unit("polg.", HU_EXC_PIECES_617, false, "HU_ABBR_EXC"),
        StaticWordException::unit("poz.", HU_EXC_PIECES_618, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pp.", HU_EXC_PIECES_619, false, "HU_ABBR_EXC"),
        StaticWordException::unit("proc.", HU_EXC_PIECES_620, false, "HU_ABBR_EXC"),
        StaticWordException::unit("prof.", HU_EXC_PIECES_621, false, "HU_ABBR_EXC"),
        StaticWordException::unit("prot.", HU_EXC_PIECES_622, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pság.", HU_EXC_PIECES_623, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ptk.", HU_EXC_PIECES_624, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pu.", HU_EXC_PIECES_625, false, "HU_ABBR_EXC"),
        StaticWordException::unit("pü.", HU_EXC_PIECES_626, false, "HU_ABBR_EXC"),
        StaticWordException::unit("q.", HU_EXC_PIECES_627, false, "HU_ABBR_EXC"),
        StaticWordException::unit("r.", HU_EXC_PIECES_628, false, "HU_ABBR_EXC"),
        StaticWordException::unit("r.k.", HU_EXC_PIECES_629, false, "HU_ABBR_EXC"),
        StaticWordException::unit("rac.", HU_EXC_PIECES_630, false, "HU_ABBR_EXC"),
        StaticWordException::unit("rad.", HU_EXC_PIECES_631, false, "HU_ABBR_EXC"),
        StaticWordException::unit("red.", HU_EXC_PIECES_632, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ref.", HU_EXC_PIECES_633, false, "HU_ABBR_EXC"),
        StaticWordException::unit("reg.", HU_EXC_PIECES_634, false, "HU_ABBR_EXC"),
        StaticWordException::unit("rer.", HU_EXC_PIECES_635, false, "HU_ABBR_EXC"),
        StaticWordException::unit("rev.", HU_EXC_PIECES_636, false, "HU_ABBR_EXC"),
        StaticWordException::unit("rf.", HU_EXC_PIECES_637, false, "HU_ABBR_EXC"),
        StaticWordException::unit("rkp.", HU_EXC_PIECES_638, false, "HU_ABBR_EXC"),
        StaticWordException::unit("rkt.", HU_EXC_PIECES_639, false, "HU_ABBR_EXC"),
        StaticWordException::unit("rt.", HU_EXC_PIECES_640, false, "HU_ABBR_EXC"),
        StaticWordException::unit("rtg.", HU_EXC_PIECES_641, false, "HU_ABBR_EXC"),
        StaticWordException::unit("röv.", HU_EXC_PIECES_642, false, "HU_ABBR_EXC"),
        StaticWordException::unit("s.", HU_EXC_PIECES_643, false, "HU_ABBR_EXC"),
        StaticWordException::unit("s.b.", HU_EXC_PIECES_644, false, "HU_ABBR_EXC"),
        StaticWordException::unit("s.k.", HU_EXC_PIECES_645, false, "HU_ABBR_EXC"),
        StaticWordException::unit("sa.", HU_EXC_PIECES_646, false, "HU_ABBR_EXC"),
        StaticWordException::unit("sb.", HU_EXC_PIECES_647, false, "HU_ABBR_EXC"),
        StaticWordException::unit("sel.", HU_EXC_PIECES_648, false, "HU_ABBR_EXC"),
        StaticWordException::unit("sgt.", HU_EXC_PIECES_649, false, "HU_ABBR_EXC"),
        StaticWordException::unit("sm.", HU_EXC_PIECES_650, false, "HU_ABBR_EXC"),
        StaticWordException::unit("st.", HU_EXC_PIECES_651, false, "HU_ABBR_EXC"),
        StaticWordException::unit("stat.", HU_EXC_PIECES_652, false, "HU_ABBR_EXC"),
        StaticWordException::unit("stb.", HU_EXC_PIECES_653, false, "HU_ABBR_EXC"),
        StaticWordException::unit("strat.", HU_EXC_PIECES_654, false, "HU_ABBR_EXC"),
        StaticWordException::unit("stud.", HU_EXC_PIECES_655, false, "HU_ABBR_EXC"),
        StaticWordException::unit("sz.", HU_EXC_PIECES_656, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szakm.", HU_EXC_PIECES_657, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szaksz.", HU_EXC_PIECES_658, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szakszerv.", HU_EXC_PIECES_659, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szd.", HU_EXC_PIECES_660, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szds.", HU_EXC_PIECES_661, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szept.", HU_EXC_PIECES_662, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szerk.", HU_EXC_PIECES_663, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szf.", HU_EXC_PIECES_664, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szimf.", HU_EXC_PIECES_665, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szjt.", HU_EXC_PIECES_666, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szkv.", HU_EXC_PIECES_667, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szla.", HU_EXC_PIECES_668, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szn.", HU_EXC_PIECES_669, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szolg.", HU_EXC_PIECES_670, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szt.", HU_EXC_PIECES_671, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szubj.", HU_EXC_PIECES_672, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szöv.", HU_EXC_PIECES_673, false, "HU_ABBR_EXC"),
        StaticWordException::unit("szül.", HU_EXC_PIECES_674, false, "HU_ABBR_EXC"),
        StaticWordException::unit("t.", HU_EXC_PIECES_675, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tanm.", HU_EXC_PIECES_676, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tb.", HU_EXC_PIECES_677, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tbk.", HU_EXC_PIECES_678, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tc.", HU_EXC_PIECES_679, false, "HU_ABBR_EXC"),
        StaticWordException::unit("techn.", HU_EXC_PIECES_680, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tek.", HU_EXC_PIECES_681, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tel.", HU_EXC_PIECES_682, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tf.", HU_EXC_PIECES_683, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tgk.", HU_EXC_PIECES_684, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ti.", HU_EXC_PIECES_685, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tip.", HU_EXC_PIECES_686, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tisztv.", HU_EXC_PIECES_687, false, "HU_ABBR_EXC"),
        StaticWordException::unit("titks.", HU_EXC_PIECES_688, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tk.", HU_EXC_PIECES_689, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tkp.", HU_EXC_PIECES_690, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tny.", HU_EXC_PIECES_691, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tp.", HU_EXC_PIECES_692, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tszf.", HU_EXC_PIECES_693, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tszk.", HU_EXC_PIECES_694, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tszkv.", HU_EXC_PIECES_695, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tv.", HU_EXC_PIECES_696, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tvr.", HU_EXC_PIECES_697, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ty.", HU_EXC_PIECES_698, false, "HU_ABBR_EXC"),
        StaticWordException::unit("törv.", HU_EXC_PIECES_699, false, "HU_ABBR_EXC"),
        StaticWordException::unit("tü.", HU_EXC_PIECES_700, false, "HU_ABBR_EXC"),
        StaticWordException::unit("u.", HU_EXC_PIECES_701, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ua.", HU_EXC_PIECES_702, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ui.", HU_EXC_PIECES_703, false, "HU_ABBR_EXC"),
        StaticWordException::unit("unit.", HU_EXC_PIECES_704, false, "HU_ABBR_EXC"),
        StaticWordException::unit("uo.", HU_EXC_PIECES_705, false, "HU_ABBR_EXC"),
        StaticWordException::unit("uv.", HU_EXC_PIECES_706, false, "HU_ABBR_EXC"),
        StaticWordException::unit("v.", HU_EXC_PIECES_707, false, "HU_ABBR_EXC"),
        StaticWordException::unit("v.v", HU_EXC_PIECES_708, false, "HU_ABBR_EXC"),
        StaticWordException::unit("v_v", HU_EXC_PIECES_709, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vas.", HU_EXC_PIECES_710, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vb.", HU_EXC_PIECES_711, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vegy.", HU_EXC_PIECES_712, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vh.", HU_EXC_PIECES_713, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vhol.", HU_EXC_PIECES_714, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vhr.", HU_EXC_PIECES_715, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vill.", HU_EXC_PIECES_716, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vizsg.", HU_EXC_PIECES_717, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vk.", HU_EXC_PIECES_718, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vkf.", HU_EXC_PIECES_719, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vkny.", HU_EXC_PIECES_720, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vm.", HU_EXC_PIECES_721, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vol.", HU_EXC_PIECES_722, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vs.", HU_EXC_PIECES_723, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vsz.", HU_EXC_PIECES_724, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vv.", HU_EXC_PIECES_725, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vál.", HU_EXC_PIECES_726, false, "HU_ABBR_EXC"),
        StaticWordException::unit("várm.", HU_EXC_PIECES_727, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vízv.", HU_EXC_PIECES_728, false, "HU_ABBR_EXC"),
        StaticWordException::unit("vö.", HU_EXC_PIECES_729, false, "HU_ABBR_EXC"),
        StaticWordException::unit("w.", HU_EXC_PIECES_730, false, "HU_ABBR_EXC"),
        StaticWordException::unit("x.", HU_EXC_PIECES_731, false, "HU_ABBR_EXC"),
        StaticWordException::unit("xD", HU_EXC_PIECES_732, false, "HU_ABBR_EXC"),
        StaticWordException::unit("xDD", HU_EXC_PIECES_733, false, "HU_ABBR_EXC"),
        StaticWordException::unit("y.", HU_EXC_PIECES_734, false, "HU_ABBR_EXC"),
        StaticWordException::unit("z.", HU_EXC_PIECES_735, false, "HU_ABBR_EXC"),
        StaticWordException::unit("zrt.", HU_EXC_PIECES_736, false, "HU_ABBR_EXC"),
        StaticWordException::unit("zs.", HU_EXC_PIECES_737, false, "HU_ABBR_EXC"),
        StaticWordException::unit("¯\\(ツ)/¯", HU_EXC_PIECES_738, false, "HU_ABBR_EXC"),
        StaticWordException::unit("°C", HU_EXC_PIECES_739, false, "HU_ABBR_EXC"),
        StaticWordException::unit("°C.", HU_EXC_PIECES_740, false, "HU_TEMP_PERIOD_EXC"),
        StaticWordException::unit("°F", HU_EXC_PIECES_741, false, "HU_ABBR_EXC"),
        StaticWordException::unit("°F.", HU_EXC_PIECES_742, false, "HU_TEMP_PERIOD_EXC"),
        StaticWordException::unit("°K", HU_EXC_PIECES_743, false, "HU_ABBR_EXC"),
        StaticWordException::unit("°K.", HU_EXC_PIECES_744, false, "HU_TEMP_PERIOD_EXC"),
        StaticWordException::unit("°c", HU_EXC_PIECES_745, false, "HU_ABBR_EXC"),
        StaticWordException::unit("°c.", HU_EXC_PIECES_746, false, "HU_TEMP_PERIOD_EXC"),
        StaticWordException::unit("°f", HU_EXC_PIECES_747, false, "HU_ABBR_EXC"),
        StaticWordException::unit("°f.", HU_EXC_PIECES_748, false, "HU_TEMP_PERIOD_EXC"),
        StaticWordException::unit("°k", HU_EXC_PIECES_749, false, "HU_ABBR_EXC"),
        StaticWordException::unit("°k.", HU_EXC_PIECES_750, false, "HU_TEMP_PERIOD_EXC"),
        StaticWordException::unit("Á.", HU_EXC_PIECES_751, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Áe.", HU_EXC_PIECES_752, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Áht.", HU_EXC_PIECES_753, false, "HU_ABBR_EXC"),
        StaticWordException::unit("É.", HU_EXC_PIECES_754, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Épt.", HU_EXC_PIECES_755, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ész.", HU_EXC_PIECES_756, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Új-Z.", HU_EXC_PIECES_757, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ÚjZ.", HU_EXC_PIECES_758, false, "HU_ABBR_EXC"),
        StaticWordException::unit("Ún.", HU_EXC_PIECES_759, false, "HU_ABBR_EXC"),
        StaticWordException::unit("á.", HU_EXC_PIECES_760, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ált.", HU_EXC_PIECES_761, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ápr.", HU_EXC_PIECES_762, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ásv.", HU_EXC_PIECES_763, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ä.", HU_EXC_PIECES_764, false, "HU_ABBR_EXC"),
        StaticWordException::unit("é.", HU_EXC_PIECES_765, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ék.", HU_EXC_PIECES_766, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ény.", HU_EXC_PIECES_767, false, "HU_ABBR_EXC"),
        StaticWordException::unit("érk.", HU_EXC_PIECES_768, false, "HU_ABBR_EXC"),
        StaticWordException::unit("évf.", HU_EXC_PIECES_769, false, "HU_ABBR_EXC"),
        StaticWordException::unit("í.", HU_EXC_PIECES_770, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ó.", HU_EXC_PIECES_771, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ö.", HU_EXC_PIECES_772, false, "HU_ABBR_EXC"),
        StaticWordException::unit("össz.", HU_EXC_PIECES_773, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ötk.", HU_EXC_PIECES_774, false, "HU_ABBR_EXC"),
        StaticWordException::unit("özv.", HU_EXC_PIECES_775, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ú.", HU_EXC_PIECES_776, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ú.n.", HU_EXC_PIECES_777, false, "HU_ABBR_EXC"),
        StaticWordException::unit("úm.", HU_EXC_PIECES_778, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ún.", HU_EXC_PIECES_779, false, "HU_ABBR_EXC"),
        StaticWordException::unit("út.", HU_EXC_PIECES_780, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ü.", HU_EXC_PIECES_781, false, "HU_ABBR_EXC"),
        StaticWordException::unit("üag.", HU_EXC_PIECES_782, false, "HU_ABBR_EXC"),
        StaticWordException::unit("üd.", HU_EXC_PIECES_783, false, "HU_ABBR_EXC"),
        StaticWordException::unit("üdv.", HU_EXC_PIECES_784, false, "HU_ABBR_EXC"),
        StaticWordException::unit("üe.", HU_EXC_PIECES_785, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ümk.", HU_EXC_PIECES_786, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ütk.", HU_EXC_PIECES_787, false, "HU_ABBR_EXC"),
        StaticWordException::unit("üv.", HU_EXC_PIECES_788, false, "HU_ABBR_EXC"),
        StaticWordException::unit("őrgy.", HU_EXC_PIECES_789, false, "HU_ABBR_EXC"),
        StaticWordException::unit("őrpk.", HU_EXC_PIECES_790, false, "HU_ABBR_EXC"),
        StaticWordException::unit("őrv.", HU_EXC_PIECES_791, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ű.", HU_EXC_PIECES_792, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ಠ_ಠ", HU_EXC_PIECES_793, false, "HU_ABBR_EXC"),
        StaticWordException::unit("ಠ︵ಠ", HU_EXC_PIECES_794, false, "HU_ABBR_EXC"),
    ]
}
