//! Turkish (`tr`) lexical tables: `STOP_WORDS`, `tr_like_num`, locale case-folding, and
//! 143 `spaCy` v3.8.21 (`MIT`) abbreviation exceptions.

use crate::engines::affix_fst::{MorphemeRole, StaticExceptionPiece, StaticWordException};

// DD:DQ-63 — Bind spaCy Turkish STOP_WORDS (551), tr_like_num (cardinal/ordinal suffixes), and 143 abbreviation exceptions.

/// Canonical `spaCy` v3.8.21 (`MIT`) Turkish stop-word list (`551` unique entries).
pub const TR_STOP_WORDS: &[&str] = &[
    "acaba",
    "acep",
    "adamakıllı",
    "adeta",
    "ait",
    "ama",
    "amma",
    "anca",
    "ancak",
    "arada",
    "artık",
    "aslında",
    "aynen",
    "ayrıca",
    "az",
    "açıkça",
    "açıkçası",
    "bana",
    "bari",
    "bazen",
    "bazı",
    "bazısı",
    "bazısına",
    "bazısında",
    "bazısından",
    "bazısını",
    "bazısının",
    "başka",
    "başkası",
    "başkasına",
    "başkasında",
    "başkasından",
    "başkasını",
    "başkasının",
    "belki",
    "ben",
    "bende",
    "benden",
    "beni",
    "benim",
    "beri",
    "beriki",
    "berikinin",
    "berikiyi",
    "berisi",
    "bilcümle",
    "bile",
    "binaen",
    "binaenaleyh",
    "biraz",
    "birazdan",
    "birbiri",
    "birbirinde",
    "birbirinden",
    "birbirine",
    "birbirini",
    "birbirinin",
    "birden",
    "birdenbire",
    "biri",
    "birice",
    "birileri",
    "birilerinde",
    "birilerinden",
    "birilerine",
    "birilerini",
    "birilerinin",
    "birinde",
    "birinden",
    "birine",
    "birini",
    "birinin",
    "birisi",
    "birisinde",
    "birisinden",
    "birisine",
    "birisini",
    "birisinin",
    "birkaç",
    "birkaçı",
    "birkaçına",
    "birkaçında",
    "birkaçından",
    "birkaçını",
    "birkaçının",
    "birkez",
    "birlikte",
    "birçok",
    "birçoğu",
    "birçoğuna",
    "birçoğunda",
    "birçoğundan",
    "birçoğunu",
    "birçoğunun",
    "birşey",
    "birşeyi",
    "bitevi",
    "biteviye",
    "bittabi",
    "biz",
    "bizatihi",
    "bizce",
    "bizcileyin",
    "bizden",
    "bize",
    "bizi",
    "bizim",
    "bizimki",
    "bizzat",
    "boşuna",
    "bu",
    "buna",
    "bunda",
    "bundan",
    "bunlar",
    "bunları",
    "bunların",
    "bunu",
    "bunun",
    "buracıkta",
    "burada",
    "buradan",
    "burası",
    "burasına",
    "burasında",
    "burasından",
    "burasını",
    "burasının",
    "böyle",
    "böylece",
    "böylecene",
    "böylelikle",
    "böylemesine",
    "böylesine",
    "büsbütün",
    "bütün",
    "cuk",
    "cümlemizden",
    "cümlemize",
    "cümlemizi",
    "cümlesi",
    "cümlesinden",
    "cümlesine",
    "cümlesini",
    "cümlesinin",
    "da",
    "daha",
    "dahası",
    "dahi",
    "dahil",
    "dahilen",
    "daima",
    "dair",
    "dayanarak",
    "de",
    "defa",
    "dek",
    "demin",
    "demincek",
    "deminden",
    "denli",
    "derakap",
    "derhal",
    "derken",
    "değil",
    "değin",
    "diye",
    "diğer",
    "diğeri",
    "diğerinden",
    "diğerine",
    "diğerini",
    "dolayı",
    "dolayısıyla",
    "doğru",
    "edecek",
    "eden",
    "ederek",
    "edilecek",
    "ediliyor",
    "edilmesi",
    "ediyor",
    "elbet",
    "elbette",
    "emme",
    "en",
    "enikonu",
    "epey",
    "epeyce",
    "epeyi",
    "esasen",
    "esnasında",
    "etmesi",
    "etraflı",
    "etraflıca",
    "etti",
    "ettiği",
    "ettiğini",
    "evleviyetle",
    "evvel",
    "evvela",
    "evvelce",
    "evvelden",
    "evvelemirde",
    "evveli",
    "eğer",
    "fakat",
    "filanca",
    "filancanın",
    "gah",
    "gayet",
    "gayetle",
    "gayri",
    "gayrı",
    "gelgelelim",
    "gene",
    "gerek",
    "gerçi",
    "geçende",
    "geçenlerde",
    "gibi",
    "gibilerden",
    "gibisinden",
    "gine",
    "göre",
    "gırla",
    "hakeza",
    "halbuki",
    "halen",
    "halihazırda",
    "haliyle",
    "handiyse",
    "hangi",
    "hangisi",
    "hangisinde",
    "hangisinden",
    "hangisine",
    "hani",
    "hariç",
    "hasebiyle",
    "hasılı",
    "hatta",
    "hele",
    "hem",
    "henüz",
    "hep",
    "hepsi",
    "hepsinde",
    "hepsinden",
    "hepsini",
    "hepsinin",
    "her",
    "herhangi",
    "herkes",
    "herkesi",
    "herkesin",
    "herkesten",
    "hiç",
    "hiçbir",
    "hiçbiri",
    "hiçbirinde",
    "hiçbirinden",
    "hiçbirine",
    "hiçbirini",
    "hiçbirinin",
    "hoş",
    "hulasaten",
    "iken",
    "ila",
    "ile",
    "ilen",
    "ilgili",
    "ilk",
    "illa",
    "illaki",
    "imdi",
    "indinde",
    "inen",
    "insermi",
    "ise",
    "ister",
    "itibaren",
    "itibariyle",
    "itibarıyla",
    "iyi",
    "iyice",
    "iyicene",
    "için",
    "iş",
    "işte",
    "kadar",
    "kaffesi",
    "kah",
    "kala",
    "kanımca",
    "karşın",
    "kaynak",
    "kaçı",
    "kaçına",
    "kaçında",
    "kaçından",
    "kaçını",
    "kaçının",
    "kelli",
    "kendi",
    "kendilerinde",
    "kendilerinden",
    "kendilerine",
    "kendilerini",
    "kendilerinin",
    "kendini",
    "kendisi",
    "kendisinde",
    "kendisinden",
    "kendisine",
    "kendisini",
    "kendisinin",
    "kere",
    "kez",
    "keza",
    "kezalik",
    "keşke",
    "ki",
    "kim",
    "kimden",
    "kime",
    "kimi",
    "kiminin",
    "kimisi",
    "kimisinde",
    "kimisinden",
    "kimisine",
    "kimisinin",
    "kimse",
    "kimsecik",
    "kimsecikler",
    "külliyen",
    "kısaca",
    "kısacası",
    "lakin",
    "leh",
    "lütfen",
    "maada",
    "madem",
    "mademki",
    "mamafih",
    "mebni",
    "međer",
    "meğer",
    "meğerki",
    "meğerse",
    "mi",
    "mu",
    "mü",
    "mı",
    "nasıl",
    "nasılsa",
    "nazaran",
    "naşi",
    "ne",
    "neden",
    "nedeniyle",
    "nedenle",
    "nedenler",
    "nedenlerden",
    "nedense",
    "nerde",
    "nerden",
    "nerdeyse",
    "nere",
    "nerede",
    "nereden",
    "neredeyse",
    "neresi",
    "nereye",
    "netekim",
    "neye",
    "neyi",
    "neyse",
    "nice",
    "nihayet",
    "nihayetinde",
    "nitekim",
    "niye",
    "niçin",
    "o",
    "olan",
    "olarak",
    "oldu",
    "olduklarını",
    "oldukça",
    "olduğu",
    "olduğunu",
    "olmak",
    "olması",
    "olsa",
    "olsun",
    "olup",
    "olur",
    "olursa",
    "oluyor",
    "ona",
    "onca",
    "onculayın",
    "onda",
    "ondan",
    "onlar",
    "onlara",
    "onlardan",
    "onları",
    "onların",
    "onu",
    "onun",
    "ora",
    "oracık",
    "oracıkta",
    "orada",
    "oradan",
    "oranca",
    "oranla",
    "oraya",
    "oysa",
    "oysaki",
    "pek",
    "pekala",
    "peki",
    "pekçe",
    "peyderpey",
    "rağmen",
    "sadece",
    "sahi",
    "sahiden",
    "sana",
    "sanki",
    "sen",
    "senden",
    "seni",
    "senin",
    "siz",
    "sizden",
    "sizi",
    "sizin",
    "sonra",
    "sonradan",
    "sonraları",
    "sonunda",
    "tabii",
    "tam",
    "tamam",
    "tamamen",
    "tamamıyla",
    "tarafından",
    "tek",
    "tüm",
    "var",
    "vardı",
    "vasıtasıyla",
    "ve",
    "velev",
    "velhasıl",
    "velhasılıkelam",
    "veya",
    "veyahut",
    "ya",
    "yahut",
    "yakinen",
    "yakında",
    "yakından",
    "yakınlarda",
    "yalnız",
    "yalnızca",
    "yani",
    "yapacak",
    "yapmak",
    "yaptı",
    "yaptıkları",
    "yaptığı",
    "yaptığını",
    "yapılan",
    "yapılması",
    "yapıyor",
    "yeniden",
    "yenilerde",
    "yerine",
    "yine",
    "yok",
    "yoksa",
    "yoluyla",
    "yüzünden",
    "zarfında",
    "zaten",
    "zati",
    "zira",
    "çabuk",
    "çabukça",
    "çeşitli",
    "çok",
    "çokları",
    "çoklarınca",
    "çokluk",
    "çoklukla",
    "çokça",
    "çoğu",
    "çoğun",
    "çoğunca",
    "çoğunda",
    "çoğundan",
    "çoğunlukla",
    "çoğunu",
    "çoğunun",
    "çünkü",
    "öbür",
    "öbürkü",
    "öbürü",
    "öbüründe",
    "öbüründen",
    "öbürüne",
    "öbürünü",
    "önce",
    "önceden",
    "önceleri",
    "öncelikle",
    "öteki",
    "ötekisi",
    "öyle",
    "öylece",
    "öylelikle",
    "öylemesine",
    "öz",
    "üzere",
    "şayet",
    "şey",
    "şeyden",
    "şeyi",
    "şeyler",
    "şimdi",
    "şu",
    "şuna",
    "şuncacık",
    "şunda",
    "şundan",
    "şunlar",
    "şunları",
    "şunların",
    "şunu",
    "şunun",
    "şura",
    "şuracık",
    "şuracıkta",
    "şurası",
    "şöyle",
];

const TR_NUM_WORDS: &[&str] = &[
    "bir",
    "iki",
    "üç",
    "dört",
    "beş",
    "altı",
    "yedi",
    "sekiz",
    "dokuz",
    "on",
    "yirmi",
    "otuz",
    "kırk",
    "elli",
    "altmış",
    "yetmiş",
    "seksen",
    "doksan",
    "yüz",
    "bin",
    "milyon",
    "milyar",
    "trilyon",
    "katrilyon",
    "kentilyon",
];

const TR_ORDINAL_WORDS: &[&str] = &[
    "birinci",
    "ikinci",
    "üçüncü",
    "dördüncü",
    "beşinci",
    "altıncı",
    "yedinci",
    "sekizinci",
    "dokuzuncu",
    "onuncu",
    "yirminci",
    "otuzuncu",
    "kırkıncı",
    "ellinci",
    "altmışıncı",
    "yetmişinci",
    "sekseninci",
    "doksanıncı",
    "yüzüncü",
    "bininci",
    "milyonuncu",
    "milyarıncı",
    "trilyonuncu",
    "katrilyonuncu",
    "kentilyonuncu",
];

const TR_ORDINAL_ENDINGS: &[&str] = &["inci", "ıncı", "nci", "ncı", "uncu", "üncü"];

// DD:DQ-83 — Keep Turkish locale case-folding and circumflex helpers crate-private inside tr_lex.

/// Lowercases a single Unicode scalar under Turkish locale rules (`'İ' -> 'i'`, `'I' -> 'ı'`).
#[must_use]
pub(crate) fn tr_char_to_lowercase(ch: char) -> char {
    match ch {
        'İ' => 'i',
        'I' => 'ı',
        'Ç' => 'ç',
        'Ğ' => 'ğ',
        'Ö' => 'ö',
        'Ş' => 'ş',
        'Ü' => 'ü',
        'Â' => 'â',
        'Î' => 'î',
        'Û' => 'û',
        other if other.is_ascii_uppercase() => other.to_ascii_lowercase(),
        other => other.to_lowercase().next().unwrap_or(other),
    }
}

/// Uppercases a single Unicode scalar under Turkish locale rules (`'i' -> 'İ'`, `'ı' -> 'I'`).
#[must_use]
pub(crate) fn tr_char_to_uppercase(ch: char) -> char {
    match ch {
        'i' => 'İ',
        'ı' => 'I',
        'ç' => 'Ç',
        'ğ' => 'Ğ',
        'ö' => 'Ö',
        'ş' => 'Ş',
        'ü' => 'Ü',
        'â' => 'Â',
        'î' => 'Î',
        'û' => 'Û',
        other if other.is_ascii_lowercase() => other.to_ascii_uppercase(),
        other => other.to_uppercase().next().unwrap_or(other),
    }
}

/// Lowercases `text` preserving 1-to-1 character count under Turkish locale rules.
#[must_use]
pub(crate) fn tr_to_lowercase(text: &str) -> String {
    text.chars().map(tr_char_to_lowercase).collect()
}

/// Folds Turkish circumflex vowels (`â -> a`, `î -> i`, `û -> u`) 1-to-1.
#[must_use]
pub(crate) const fn tr_fold_circumflex(ch: char) -> char {
    match ch {
        'â' => 'a',
        'î' => 'i',
        'û' => 'u',
        'Â' => 'A',
        'Î' => 'I',
        'Û' => 'U',
        other => other,
    }
}

/// Evaluates the `LIKE_NUM` lexical attribute for Turkish (`tr`), matching `spacy/lang/tr/lex_attrs.py`.
#[must_use]
pub fn tr_like_num(text: &str) -> bool {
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
    let cleaned: String = s.chars().filter(|&c| c != ',' && c != '.').collect();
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

    let tr_low = tr_to_lowercase(&cleaned);
    let uni_low = cleaned.to_lowercase();
    for candidate in [tr_low.as_str(), uni_low.as_str()] {
        if TR_NUM_WORDS.contains(&candidate) || TR_ORDINAL_WORDS.contains(&candidate) {
            return true;
        }
        if TR_ORDINAL_ENDINGS
            .iter()
            .any(|&end| candidate.ends_with(end))
        {
            let chars: Vec<char> = candidate.chars().collect();
            for drop_n in [3usize, 4usize] {
                if chars.len() > drop_n
                    && chars[..chars.len() - drop_n].iter().all(|c| c.is_numeric())
                {
                    return true;
                }
            }
        }
    }
    false
}

const TR_EXC_PIECES_0: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("A.B.D.", MorphemeRole::Stem).with_norm("Amerika")];
const TR_EXC_PIECES_1: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("AB", MorphemeRole::Stem).with_norm("Avrupa Birliği")];
const TR_EXC_PIECES_2: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ABD", MorphemeRole::Stem).with_norm("Amerika")];
const TR_EXC_PIECES_3: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ABS", MorphemeRole::Stem).with_norm("fren")];
const TR_EXC_PIECES_4: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("AOÇ", MorphemeRole::Stem)];
const TR_EXC_PIECES_5: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ASKİ", MorphemeRole::Stem)];
const TR_EXC_PIECES_6: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Alb.", MorphemeRole::Stem).with_norm("albay")];
const TR_EXC_PIECES_7: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ank.", MorphemeRole::Stem).with_norm("Ankara")];
const TR_EXC_PIECES_8: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Apt.", MorphemeRole::Stem).with_norm("apartmanı")];
const TR_EXC_PIECES_9: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ar.Gör.", MorphemeRole::Stem)];
const TR_EXC_PIECES_10: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Arş.Gör.", MorphemeRole::Stem)];
const TR_EXC_PIECES_11: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("As.İz.", MorphemeRole::Stem)];
const TR_EXC_PIECES_12: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Asb.", MorphemeRole::Stem).with_norm("astsubay")];
const TR_EXC_PIECES_13: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Astsb.", MorphemeRole::Stem).with_norm("astsubay")];
const TR_EXC_PIECES_14: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Atğm", MorphemeRole::Stem).with_norm("asteğmen")];
const TR_EXC_PIECES_15: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Av.", MorphemeRole::Stem).with_norm("avukat")];
const TR_EXC_PIECES_16: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("BDDK", MorphemeRole::Stem)];
const TR_EXC_PIECES_17: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("BJK", MorphemeRole::Stem).with_norm("Beşiktaş")];
const TR_EXC_PIECES_18: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bağ-kur", MorphemeRole::Stem).with_norm("Bağkur")];
const TR_EXC_PIECES_19: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bnb.", MorphemeRole::Stem).with_norm("binbaşı")];
const TR_EXC_PIECES_20: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bul.", MorphemeRole::Stem).with_norm("bulvarı")];
const TR_EXC_PIECES_21: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bçvş.", MorphemeRole::Stem).with_norm("başçavuş")];
const TR_EXC_PIECES_22: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Böl.", MorphemeRole::Stem).with_norm("bölümü")];
const TR_EXC_PIECES_23: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bşk.", MorphemeRole::Stem).with_norm("başkanlığı")];
const TR_EXC_PIECES_24: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Bştbp.", MorphemeRole::Stem).with_norm("baştabip")];
const TR_EXC_PIECES_25: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Cad.", MorphemeRole::Stem).with_norm("caddesi")];
const TR_EXC_PIECES_26: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Doç.", MorphemeRole::Stem).with_norm("doçent")];
const TR_EXC_PIECES_27: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Dr.", MorphemeRole::Stem).with_norm("doktor")];
const TR_EXC_PIECES_28: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Dz.", MorphemeRole::Stem).with_norm("deniz")];
const TR_EXC_PIECES_29: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Dz.K.K.lığı", MorphemeRole::Stem)];
const TR_EXC_PIECES_30: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Dz.Kuv.", MorphemeRole::Stem)];
const TR_EXC_PIECES_31: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Dz.Kuv.K.", MorphemeRole::Stem)];
const TR_EXC_PIECES_32: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ESA", MorphemeRole::Stem).with_norm("Avrupa uzay ajansı")];
const TR_EXC_PIECES_33: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ecz.", MorphemeRole::Stem).with_norm("eczanesi")];
const TR_EXC_PIECES_34: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("FB", MorphemeRole::Stem).with_norm("Fenerbahçe")];
const TR_EXC_PIECES_35: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Fak.", MorphemeRole::Stem).with_norm("fakültesi")];
const TR_EXC_PIECES_36: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("GATA", MorphemeRole::Stem)];
const TR_EXC_PIECES_37: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("GS", MorphemeRole::Stem).with_norm("Galatasaray")];
const TR_EXC_PIECES_38: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Gn.", MorphemeRole::Stem).with_norm("genel")];
const TR_EXC_PIECES_39: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Gn.Kur.", MorphemeRole::Stem).with_norm("Genelkurmay")];
const TR_EXC_PIECES_40: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Gnkur.", MorphemeRole::Stem).with_norm("Genelkurmay")];
const TR_EXC_PIECES_41: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Hs.Uzm.", MorphemeRole::Stem)];
const TR_EXC_PIECES_42: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Hst.", MorphemeRole::Stem).with_norm("hastanesi")];
const TR_EXC_PIECES_43: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Hv.", MorphemeRole::Stem).with_norm("hava")];
const TR_EXC_PIECES_44: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Hv.K.K.lığı", MorphemeRole::Stem)];
const TR_EXC_PIECES_45: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Hv.Kuv.", MorphemeRole::Stem)];
const TR_EXC_PIECES_46: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Hv.Kuv.K.", MorphemeRole::Stem)];
const TR_EXC_PIECES_47: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Hz.", MorphemeRole::Stem).with_norm("hazreti")];
const TR_EXC_PIECES_48: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Hz.Öz.", MorphemeRole::Stem)];
const TR_EXC_PIECES_49: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Jeol.", MorphemeRole::Stem).with_norm("jeoloji")];
const TR_EXC_PIECES_50: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("KBB", MorphemeRole::Stem)];
const TR_EXC_PIECES_51: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Korg.", MorphemeRole::Stem).with_norm("korgeneral")];
const TR_EXC_PIECES_52: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kur.", MorphemeRole::Stem).with_norm("kurmay")];
const TR_EXC_PIECES_53: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kur.Bşk.", MorphemeRole::Stem)];
const TR_EXC_PIECES_54: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Kuv.", MorphemeRole::Stem).with_norm("kuvvetleri")];
const TR_EXC_PIECES_55: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ltd.", MorphemeRole::Stem).with_norm("limited")];
const TR_EXC_PIECES_56: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("M.S.", MorphemeRole::Stem)];
const TR_EXC_PIECES_57: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("M.Ö.", MorphemeRole::Stem)];
const TR_EXC_PIECES_58: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Mah.", MorphemeRole::Stem).with_norm("mahallesi")];
const TR_EXC_PIECES_59: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Müh.", MorphemeRole::Stem).with_norm("mühendisliği")];
const TR_EXC_PIECES_60: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Onb.", MorphemeRole::Stem).with_norm("onbaşı")];
const TR_EXC_PIECES_61: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ord.", MorphemeRole::Stem).with_norm("ordinaryüs")];
const TR_EXC_PIECES_62: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Org.", MorphemeRole::Stem).with_norm("orgeneral")];
const TR_EXC_PIECES_63: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ped.", MorphemeRole::Stem).with_norm("pedagoji")];
const TR_EXC_PIECES_64: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Prof.", MorphemeRole::Stem).with_norm("profesör")];
const TR_EXC_PIECES_65: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("RTÜK", MorphemeRole::Stem)
        .with_norm("radyo ve televizyon üst kurulu")];
const TR_EXC_PIECES_66: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Sb.", MorphemeRole::Stem).with_norm("subay")];
const TR_EXC_PIECES_67: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Sn.", MorphemeRole::Stem).with_norm("sayın")];
const TR_EXC_PIECES_68: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Sok.", MorphemeRole::Stem).with_norm("sokak")];
const TR_EXC_PIECES_69: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("T.C.", MorphemeRole::Stem)];
const TR_EXC_PIECES_70: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("TBMM", MorphemeRole::Stem)];
const TR_EXC_PIECES_71: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("TC", MorphemeRole::Stem)];
const TR_EXC_PIECES_72: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Tbp.", MorphemeRole::Stem).with_norm("tabip")];
const TR_EXC_PIECES_73: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Tel.", MorphemeRole::Stem).with_norm("telefon")];
const TR_EXC_PIECES_74: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Tug.", MorphemeRole::Stem).with_norm("tugay")];
const TR_EXC_PIECES_75: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Tuğg.", MorphemeRole::Stem).with_norm("tuğgeneral")];
const TR_EXC_PIECES_76: &[StaticExceptionPiece] =
    &[
        StaticExceptionPiece::new("TÜİK", MorphemeRole::Stem)
            .with_norm("Türkiye istatistik kurumu"),
    ];
const TR_EXC_PIECES_77: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Tümg.", MorphemeRole::Stem).with_norm("tümgeneral")];
const TR_EXC_PIECES_78: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Tğm.", MorphemeRole::Stem).with_norm("teğmen")];
const TR_EXC_PIECES_79: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Uzm.", MorphemeRole::Stem).with_norm("uzman")];
const TR_EXC_PIECES_80: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Y.Mim.", MorphemeRole::Stem)];
const TR_EXC_PIECES_81: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Y.Müh.", MorphemeRole::Stem)];
const TR_EXC_PIECES_82: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Yar.", MorphemeRole::Stem).with_norm("yardımcı")];
const TR_EXC_PIECES_83: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Yar.Doç.", MorphemeRole::Stem)];
const TR_EXC_PIECES_84: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Yard.", MorphemeRole::Stem).with_norm("yardımcı")];
const TR_EXC_PIECES_85: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Yard.Doç.", MorphemeRole::Stem)];
const TR_EXC_PIECES_86: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Yb.", MorphemeRole::Stem).with_norm("yarbay")];
const TR_EXC_PIECES_87: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Yd.Sb.", MorphemeRole::Stem)];
const TR_EXC_PIECES_88: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Yrd.", MorphemeRole::Stem).with_norm("yardımcı")];
const TR_EXC_PIECES_89: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Yrd.Doç.", MorphemeRole::Stem)];
const TR_EXC_PIECES_90: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("YÖK", MorphemeRole::Stem)];
const TR_EXC_PIECES_91: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("apt.", MorphemeRole::Stem).with_norm("apartmanı")];
const TR_EXC_PIECES_92: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("as.iz.", MorphemeRole::Stem)];
const TR_EXC_PIECES_93: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bk.", MorphemeRole::Stem).with_norm("bakınız")];
const TR_EXC_PIECES_94: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bknz.", MorphemeRole::Stem).with_norm("bakınız")];
const TR_EXC_PIECES_95: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bnb.", MorphemeRole::Stem).with_norm("binbaşı")];
const TR_EXC_PIECES_96: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bul.", MorphemeRole::Stem).with_norm("bulvarı")];
const TR_EXC_PIECES_97: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bçvş.", MorphemeRole::Stem).with_norm("başçavuş")];
const TR_EXC_PIECES_98: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("böl.", MorphemeRole::Stem).with_norm("bölümü")];
const TR_EXC_PIECES_99: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bşk.", MorphemeRole::Stem).with_norm("başkanlığı")];
const TR_EXC_PIECES_100: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("bştbp.", MorphemeRole::Stem).with_norm("baştabip")];
const TR_EXC_PIECES_101: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("cad.", MorphemeRole::Stem).with_norm("caddesi")];
const TR_EXC_PIECES_102: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dak.", MorphemeRole::Stem).with_norm("dakika")];
const TR_EXC_PIECES_103: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dk.", MorphemeRole::Stem).with_norm("dakika")];
const TR_EXC_PIECES_104: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("doğ.", MorphemeRole::Stem)];
const TR_EXC_PIECES_105: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dr.", MorphemeRole::Stem).with_norm("doktor")];
const TR_EXC_PIECES_106: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("drl.", MorphemeRole::Stem).with_norm("derleyen")];
const TR_EXC_PIECES_107: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("dzl.", MorphemeRole::Stem).with_norm("düzenleyen")];
const TR_EXC_PIECES_108: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ecz.", MorphemeRole::Stem).with_norm("eczanesi")];
const TR_EXC_PIECES_109: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ekon.", MorphemeRole::Stem).with_norm("ekonomi")];
const TR_EXC_PIECES_110: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("gr.", MorphemeRole::Stem).with_norm("gram")];
const TR_EXC_PIECES_111: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("hst.", MorphemeRole::Stem).with_norm("hastanesi")];
const TR_EXC_PIECES_112: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("huk.", MorphemeRole::Stem).with_norm("hukuk")];
const TR_EXC_PIECES_113: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jeol.", MorphemeRole::Stem).with_norm("jeoloji")];
const TR_EXC_PIECES_114: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ltd.", MorphemeRole::Stem).with_norm("limited")];
const TR_EXC_PIECES_115: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mah.", MorphemeRole::Stem).with_norm("mahallesi")];
const TR_EXC_PIECES_116: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("max.", MorphemeRole::Stem).with_norm("maksimum")];
const TR_EXC_PIECES_117: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("min.", MorphemeRole::Stem).with_norm("minimum")];
const TR_EXC_PIECES_118: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("müh.", MorphemeRole::Stem).with_norm("mühendisliği")];
const TR_EXC_PIECES_119: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("prof.", MorphemeRole::Stem).with_norm("profesör")];
const TR_EXC_PIECES_120: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("sn.", MorphemeRole::Stem).with_norm("saniye")];
const TR_EXC_PIECES_121: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("sok.", MorphemeRole::Stem).with_norm("sokak")];
const TR_EXC_PIECES_122: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tbp.", MorphemeRole::Stem).with_norm("tabip")];
const TR_EXC_PIECES_123: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tel.", MorphemeRole::Stem).with_norm("telefon")];
const TR_EXC_PIECES_124: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("telg.", MorphemeRole::Stem).with_norm("telgraf")];
const TR_EXC_PIECES_125: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tic.", MorphemeRole::Stem).with_norm("ticaret")];
const TR_EXC_PIECES_126: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tğm.", MorphemeRole::Stem).with_norm("teğmen")];
const TR_EXC_PIECES_127: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vb.", MorphemeRole::Stem)];
const TR_EXC_PIECES_128: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vs.", MorphemeRole::Stem).with_norm("vesaire")];
const TR_EXC_PIECES_129: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("yy.", MorphemeRole::Stem).with_norm("yüzyıl")];
const TR_EXC_PIECES_130: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Çvş.", MorphemeRole::Stem).with_norm("çavuş")];
const TR_EXC_PIECES_131: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Üni.", MorphemeRole::Stem).with_norm("üniversitesi")];
const TR_EXC_PIECES_132: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Ütğm.", MorphemeRole::Stem).with_norm("üsteğmen")];
const TR_EXC_PIECES_133: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Üçvş.", MorphemeRole::Stem).with_norm("üstçavuş")];
const TR_EXC_PIECES_134: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("çev.", MorphemeRole::Stem).with_norm("çeviren")];
const TR_EXC_PIECES_135: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("çvş.", MorphemeRole::Stem).with_norm("çavuş")];
const TR_EXC_PIECES_136: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("İSKİ", MorphemeRole::Stem)];
const TR_EXC_PIECES_137: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("İng.", MorphemeRole::Stem).with_norm("ingilizce")];
const TR_EXC_PIECES_138: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("İst.", MorphemeRole::Stem).with_norm("İstanbul")];
const TR_EXC_PIECES_139: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Şb.", MorphemeRole::Stem).with_norm("şube")];
const TR_EXC_PIECES_140: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Şti.", MorphemeRole::Stem).with_norm("şirketi")];
const TR_EXC_PIECES_141: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("şb.", MorphemeRole::Stem).with_norm("şube")];
const TR_EXC_PIECES_142: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("şti.", MorphemeRole::Stem).with_norm("şirketi")];

pub(crate) fn build_tr_exceptions() -> Vec<StaticWordException> {
    vec![
        StaticWordException::unit("A.B.D.", TR_EXC_PIECES_0, false, "TR_ABBR_EXC"),
        StaticWordException::unit("AB", TR_EXC_PIECES_1, false, "TR_ABBR_EXC"),
        StaticWordException::unit("ABD", TR_EXC_PIECES_2, false, "TR_ABBR_EXC"),
        StaticWordException::unit("ABS", TR_EXC_PIECES_3, false, "TR_ABBR_EXC"),
        StaticWordException::unit("AOÇ", TR_EXC_PIECES_4, false, "TR_ABBR_EXC"),
        StaticWordException::unit("ASKİ", TR_EXC_PIECES_5, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Alb.", TR_EXC_PIECES_6, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Ank.", TR_EXC_PIECES_7, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Apt.", TR_EXC_PIECES_8, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Ar.Gör.", TR_EXC_PIECES_9, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Arş.Gör.", TR_EXC_PIECES_10, false, "TR_ABBR_EXC"),
        StaticWordException::unit("As.İz.", TR_EXC_PIECES_11, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Asb.", TR_EXC_PIECES_12, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Astsb.", TR_EXC_PIECES_13, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Atğm", TR_EXC_PIECES_14, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Av.", TR_EXC_PIECES_15, false, "TR_ABBR_EXC"),
        StaticWordException::unit("BDDK", TR_EXC_PIECES_16, false, "TR_ABBR_EXC"),
        StaticWordException::unit("BJK", TR_EXC_PIECES_17, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Bağ-kur", TR_EXC_PIECES_18, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Bnb.", TR_EXC_PIECES_19, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Bul.", TR_EXC_PIECES_20, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Bçvş.", TR_EXC_PIECES_21, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Böl.", TR_EXC_PIECES_22, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Bşk.", TR_EXC_PIECES_23, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Bştbp.", TR_EXC_PIECES_24, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Cad.", TR_EXC_PIECES_25, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Doç.", TR_EXC_PIECES_26, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Dr.", TR_EXC_PIECES_27, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Dz.", TR_EXC_PIECES_28, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Dz.K.K.lığı", TR_EXC_PIECES_29, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Dz.Kuv.", TR_EXC_PIECES_30, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Dz.Kuv.K.", TR_EXC_PIECES_31, false, "TR_ABBR_EXC"),
        StaticWordException::unit("ESA", TR_EXC_PIECES_32, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Ecz.", TR_EXC_PIECES_33, false, "TR_ABBR_EXC"),
        StaticWordException::unit("FB", TR_EXC_PIECES_34, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Fak.", TR_EXC_PIECES_35, false, "TR_ABBR_EXC"),
        StaticWordException::unit("GATA", TR_EXC_PIECES_36, false, "TR_ABBR_EXC"),
        StaticWordException::unit("GS", TR_EXC_PIECES_37, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Gn.", TR_EXC_PIECES_38, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Gn.Kur.", TR_EXC_PIECES_39, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Gnkur.", TR_EXC_PIECES_40, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Hs.Uzm.", TR_EXC_PIECES_41, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Hst.", TR_EXC_PIECES_42, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Hv.", TR_EXC_PIECES_43, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Hv.K.K.lığı", TR_EXC_PIECES_44, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Hv.Kuv.", TR_EXC_PIECES_45, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Hv.Kuv.K.", TR_EXC_PIECES_46, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Hz.", TR_EXC_PIECES_47, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Hz.Öz.", TR_EXC_PIECES_48, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Jeol.", TR_EXC_PIECES_49, false, "TR_ABBR_EXC"),
        StaticWordException::unit("KBB", TR_EXC_PIECES_50, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Korg.", TR_EXC_PIECES_51, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Kur.", TR_EXC_PIECES_52, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Kur.Bşk.", TR_EXC_PIECES_53, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Kuv.", TR_EXC_PIECES_54, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Ltd.", TR_EXC_PIECES_55, false, "TR_ABBR_EXC"),
        StaticWordException::unit("M.S.", TR_EXC_PIECES_56, false, "TR_ABBR_EXC"),
        StaticWordException::unit("M.Ö.", TR_EXC_PIECES_57, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Mah.", TR_EXC_PIECES_58, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Müh.", TR_EXC_PIECES_59, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Onb.", TR_EXC_PIECES_60, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Ord.", TR_EXC_PIECES_61, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Org.", TR_EXC_PIECES_62, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Ped.", TR_EXC_PIECES_63, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Prof.", TR_EXC_PIECES_64, false, "TR_ABBR_EXC"),
        StaticWordException::unit("RTÜK", TR_EXC_PIECES_65, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Sb.", TR_EXC_PIECES_66, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Sn.", TR_EXC_PIECES_67, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Sok.", TR_EXC_PIECES_68, false, "TR_ABBR_EXC"),
        StaticWordException::unit("T.C.", TR_EXC_PIECES_69, false, "TR_ABBR_EXC"),
        StaticWordException::unit("TBMM", TR_EXC_PIECES_70, false, "TR_ABBR_EXC"),
        StaticWordException::unit("TC", TR_EXC_PIECES_71, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Tbp.", TR_EXC_PIECES_72, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Tel.", TR_EXC_PIECES_73, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Tug.", TR_EXC_PIECES_74, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Tuğg.", TR_EXC_PIECES_75, false, "TR_ABBR_EXC"),
        StaticWordException::unit("TÜİK", TR_EXC_PIECES_76, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Tümg.", TR_EXC_PIECES_77, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Tğm.", TR_EXC_PIECES_78, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Uzm.", TR_EXC_PIECES_79, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Y.Mim.", TR_EXC_PIECES_80, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Y.Müh.", TR_EXC_PIECES_81, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Yar.", TR_EXC_PIECES_82, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Yar.Doç.", TR_EXC_PIECES_83, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Yard.", TR_EXC_PIECES_84, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Yard.Doç.", TR_EXC_PIECES_85, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Yb.", TR_EXC_PIECES_86, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Yd.Sb.", TR_EXC_PIECES_87, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Yrd.", TR_EXC_PIECES_88, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Yrd.Doç.", TR_EXC_PIECES_89, false, "TR_ABBR_EXC"),
        StaticWordException::unit("YÖK", TR_EXC_PIECES_90, false, "TR_ABBR_EXC"),
        StaticWordException::unit("apt.", TR_EXC_PIECES_91, false, "TR_ABBR_EXC"),
        StaticWordException::unit("as.iz.", TR_EXC_PIECES_92, false, "TR_ABBR_EXC"),
        StaticWordException::unit("bk.", TR_EXC_PIECES_93, false, "TR_ABBR_EXC"),
        StaticWordException::unit("bknz.", TR_EXC_PIECES_94, false, "TR_ABBR_EXC"),
        StaticWordException::unit("bnb.", TR_EXC_PIECES_95, false, "TR_ABBR_EXC"),
        StaticWordException::unit("bul.", TR_EXC_PIECES_96, false, "TR_ABBR_EXC"),
        StaticWordException::unit("bçvş.", TR_EXC_PIECES_97, false, "TR_ABBR_EXC"),
        StaticWordException::unit("böl.", TR_EXC_PIECES_98, false, "TR_ABBR_EXC"),
        StaticWordException::unit("bşk.", TR_EXC_PIECES_99, false, "TR_ABBR_EXC"),
        StaticWordException::unit("bştbp.", TR_EXC_PIECES_100, false, "TR_ABBR_EXC"),
        StaticWordException::unit("cad.", TR_EXC_PIECES_101, false, "TR_ABBR_EXC"),
        StaticWordException::unit("dak.", TR_EXC_PIECES_102, false, "TR_ABBR_EXC"),
        StaticWordException::unit("dk.", TR_EXC_PIECES_103, false, "TR_ABBR_EXC"),
        StaticWordException::unit("doğ.", TR_EXC_PIECES_104, false, "TR_ABBR_EXC"),
        StaticWordException::unit("dr.", TR_EXC_PIECES_105, false, "TR_ABBR_EXC"),
        StaticWordException::unit("drl.", TR_EXC_PIECES_106, false, "TR_ABBR_EXC"),
        StaticWordException::unit("dzl.", TR_EXC_PIECES_107, false, "TR_ABBR_EXC"),
        StaticWordException::unit("ecz.", TR_EXC_PIECES_108, false, "TR_ABBR_EXC"),
        StaticWordException::unit("ekon.", TR_EXC_PIECES_109, false, "TR_ABBR_EXC"),
        StaticWordException::unit("gr.", TR_EXC_PIECES_110, false, "TR_ABBR_EXC"),
        StaticWordException::unit("hst.", TR_EXC_PIECES_111, false, "TR_ABBR_EXC"),
        StaticWordException::unit("huk.", TR_EXC_PIECES_112, false, "TR_ABBR_EXC"),
        StaticWordException::unit("jeol.", TR_EXC_PIECES_113, false, "TR_ABBR_EXC"),
        StaticWordException::unit("ltd.", TR_EXC_PIECES_114, false, "TR_ABBR_EXC"),
        StaticWordException::unit("mah.", TR_EXC_PIECES_115, false, "TR_ABBR_EXC"),
        StaticWordException::unit("max.", TR_EXC_PIECES_116, false, "TR_ABBR_EXC"),
        StaticWordException::unit("min.", TR_EXC_PIECES_117, false, "TR_ABBR_EXC"),
        StaticWordException::unit("müh.", TR_EXC_PIECES_118, false, "TR_ABBR_EXC"),
        StaticWordException::unit("prof.", TR_EXC_PIECES_119, false, "TR_ABBR_EXC"),
        StaticWordException::unit("sn.", TR_EXC_PIECES_120, false, "TR_ABBR_EXC"),
        StaticWordException::unit("sok.", TR_EXC_PIECES_121, false, "TR_ABBR_EXC"),
        StaticWordException::unit("tbp.", TR_EXC_PIECES_122, false, "TR_ABBR_EXC"),
        StaticWordException::unit("tel.", TR_EXC_PIECES_123, false, "TR_ABBR_EXC"),
        StaticWordException::unit("telg.", TR_EXC_PIECES_124, false, "TR_ABBR_EXC"),
        StaticWordException::unit("tic.", TR_EXC_PIECES_125, false, "TR_ABBR_EXC"),
        StaticWordException::unit("tğm.", TR_EXC_PIECES_126, false, "TR_ABBR_EXC"),
        StaticWordException::unit("vb.", TR_EXC_PIECES_127, false, "TR_ABBR_EXC"),
        StaticWordException::unit("vs.", TR_EXC_PIECES_128, false, "TR_ABBR_EXC"),
        StaticWordException::unit("yy.", TR_EXC_PIECES_129, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Çvş.", TR_EXC_PIECES_130, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Üni.", TR_EXC_PIECES_131, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Ütğm.", TR_EXC_PIECES_132, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Üçvş.", TR_EXC_PIECES_133, false, "TR_ABBR_EXC"),
        StaticWordException::unit("çev.", TR_EXC_PIECES_134, false, "TR_ABBR_EXC"),
        StaticWordException::unit("çvş.", TR_EXC_PIECES_135, false, "TR_ABBR_EXC"),
        StaticWordException::unit("İSKİ", TR_EXC_PIECES_136, false, "TR_ABBR_EXC"),
        StaticWordException::unit("İng.", TR_EXC_PIECES_137, false, "TR_ABBR_EXC"),
        StaticWordException::unit("İst.", TR_EXC_PIECES_138, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Şb.", TR_EXC_PIECES_139, false, "TR_ABBR_EXC"),
        StaticWordException::unit("Şti.", TR_EXC_PIECES_140, false, "TR_ABBR_EXC"),
        StaticWordException::unit("şb.", TR_EXC_PIECES_141, false, "TR_ABBR_EXC"),
        StaticWordException::unit("şti.", TR_EXC_PIECES_142, false, "TR_ABBR_EXC"),
    ]
}
