//! Finnish (`fi`) lexical tables: `STOP_WORDS`, `fi_like_num`, 68 abbreviations, and
//! 140 two-token conjunction-negation contractions from `spaCy` v3.8.21 (`MIT`).

use crate::engines::affix_fst::{MorphemeRole, StaticExceptionPiece, StaticWordException};

// DD:DQ-64 — Bind spaCy Finnish STOP_WORDS (822), fi_like_num (33), abbreviations (68), and 140 conjunction contractions.

/// Canonical `spaCy` v3.8.21 (`MIT`) Finnish stop-word list (`822` unique entries).
pub const FI_STOP_WORDS: &[&str] = &[
    "aiemmin",
    "aika",
    "aikaa",
    "aikaan",
    "aikaisemmin",
    "aikaisin",
    "aikana",
    "aikoina",
    "aikoo",
    "aikovat",
    "aina",
    "ainakaan",
    "ainakin",
    "ainoa",
    "ainoat",
    "aiomme",
    "aion",
    "aiotte",
    "aivan",
    "ajan",
    "alas",
    "alemmas",
    "alkuisin",
    "alkuun",
    "alla",
    "alle",
    "aloitamme",
    "aloitan",
    "aloitat",
    "aloitatte",
    "aloitattivat",
    "aloitettava",
    "aloitettavaksi",
    "aloitettu",
    "aloitimme",
    "aloitin",
    "aloitit",
    "aloititte",
    "aloittaa",
    "aloittamatta",
    "aloitti",
    "aloittivat",
    "alta",
    "aluksi",
    "alussa",
    "alusta",
    "annettava",
    "annettavaksi",
    "annettu",
    "ansiosta",
    "antaa",
    "antamatta",
    "antoi",
    "apu",
    "asia",
    "asiaa",
    "asian",
    "asiasta",
    "asiat",
    "asioiden",
    "asioihin",
    "asioita",
    "asti",
    "avuksi",
    "avulla",
    "avun",
    "avutta",
    "edelle",
    "edelleen",
    "edellä",
    "edeltä",
    "edemmäs",
    "edes",
    "edessä",
    "edestä",
    "ehkä",
    "ei",
    "eikä",
    "eilen",
    "eivät",
    "eli",
    "ellei",
    "elleivät",
    "ellemme",
    "ellen",
    "ellet",
    "ellette",
    "emme",
    "en",
    "enemmän",
    "eniten",
    "ennen",
    "ensi",
    "ensimmäinen",
    "ensimmäiseksi",
    "ensimmäisen",
    "ensimmäisenä",
    "ensimmäiset",
    "ensimmäisiksi",
    "ensimmäisinä",
    "ensimmäisiä",
    "ensimmäistä",
    "ensin",
    "entinen",
    "entisen",
    "entisiä",
    "entisten",
    "entistä",
    "enää",
    "eri",
    "erittäin",
    "erityisesti",
    "eräiden",
    "eräs",
    "eräät",
    "esi",
    "esiin",
    "esillä",
    "esimerkiksi",
    "et",
    "eteen",
    "etenkin",
    "ette",
    "ettei",
    "että",
    "halua",
    "haluaa",
    "haluamatta",
    "haluamme",
    "haluan",
    "haluat",
    "haluatte",
    "haluavat",
    "halunnut",
    "halusi",
    "halusimme",
    "halusin",
    "halusit",
    "halusitte",
    "halusivat",
    "halutessa",
    "haluton",
    "he",
    "hei",
    "heidän",
    "heidät",
    "heihin",
    "heille",
    "heillä",
    "heiltä",
    "heissä",
    "heistä",
    "heitä",
    "helposti",
    "heti",
    "hetkellä",
    "hieman",
    "hitaasti",
    "huolimatta",
    "huomenna",
    "hyvien",
    "hyviin",
    "hyviksi",
    "hyville",
    "hyviltä",
    "hyvin",
    "hyvinä",
    "hyvissä",
    "hyvistä",
    "hyviä",
    "hyvä",
    "hyvät",
    "hyvää",
    "hän",
    "häneen",
    "hänelle",
    "hänellä",
    "häneltä",
    "hänen",
    "hänessä",
    "hänestä",
    "hänet",
    "häntä",
    "ihan",
    "ilman",
    "ilmeisesti",
    "itse",
    "itsensä",
    "itseään",
    "ja",
    "jo",
    "johon",
    "joiden",
    "joihin",
    "joiksi",
    "joilla",
    "joille",
    "joilta",
    "joina",
    "joissa",
    "joista",
    "joita",
    "joka",
    "jokainen",
    "jokin",
    "joko",
    "joksi",
    "joku",
    "jolla",
    "jolle",
    "jolloin",
    "jolta",
    "jompikumpi",
    "jona",
    "jonka",
    "jonkin",
    "jonne",
    "joo",
    "jopa",
    "jos",
    "joskus",
    "jossa",
    "josta",
    "jota",
    "jotain",
    "joten",
    "jotenkin",
    "jotenkuten",
    "jotka",
    "jotta",
    "jouduimme",
    "jouduin",
    "jouduit",
    "jouduitte",
    "joudumme",
    "joudun",
    "joudutte",
    "joukkoon",
    "joukossa",
    "joukosta",
    "joutua",
    "joutui",
    "joutuivat",
    "joutumaan",
    "joutuu",
    "joutuvat",
    "juuri",
    "jälkeen",
    "jälleen",
    "jää",
    "kahdeksan",
    "kahdeksannen",
    "kahdella",
    "kahdelle",
    "kahdelta",
    "kahden",
    "kahdessa",
    "kahdesta",
    "kahta",
    "kahteen",
    "kai",
    "kaiken",
    "kaikille",
    "kaikilta",
    "kaikkea",
    "kaikki",
    "kaikkia",
    "kaikkiaan",
    "kaikkialla",
    "kaikkialle",
    "kaikkialta",
    "kaikkien",
    "kaikkiin",
    "kaksi",
    "kannalta",
    "kannattaa",
    "kanssa",
    "kanssaan",
    "kanssamme",
    "kanssani",
    "kanssanne",
    "kanssasi",
    "kauan",
    "kauemmas",
    "kaukana",
    "kautta",
    "kehen",
    "keiden",
    "keihin",
    "keiksi",
    "keille",
    "keillä",
    "keiltä",
    "keinä",
    "keissä",
    "keistä",
    "keitten",
    "keittä",
    "keitä",
    "keneen",
    "keneksi",
    "kenelle",
    "kenellä",
    "keneltä",
    "kenen",
    "kenenä",
    "kenessä",
    "kenestä",
    "kenet",
    "kenettä",
    "kenties",
    "kerran",
    "kerta",
    "kertaa",
    "keskellä",
    "kesken",
    "keskimäärin",
    "ketkä",
    "ketä",
    "kiitos",
    "kohti",
    "koko",
    "kokonaan",
    "kolmas",
    "kolme",
    "kolmen",
    "kolmesti",
    "koska",
    "koskaan",
    "kovin",
    "kuin",
    "kuinka",
    "kuinkaan",
    "kuitenkaan",
    "kuitenkin",
    "kuka",
    "kukaan",
    "kukin",
    "kumpainen",
    "kumpainenkaan",
    "kumpi",
    "kumpikaan",
    "kumpikin",
    "kun",
    "kuten",
    "kuuden",
    "kuusi",
    "kuutta",
    "kylliksi",
    "kyllä",
    "kymmenen",
    "kyse",
    "liian",
    "liki",
    "lisäksi",
    "lisää",
    "lla",
    "luo",
    "luona",
    "lähekkäin",
    "lähelle",
    "lähellä",
    "läheltä",
    "lähemmäs",
    "lähes",
    "lähinnä",
    "lähtien",
    "läpi",
    "mahdollisimman",
    "mahdollista",
    "me",
    "meidän",
    "meidät",
    "meihin",
    "meille",
    "meillä",
    "meiltä",
    "meissä",
    "meistä",
    "meitä",
    "melkein",
    "melko",
    "menee",
    "menemme",
    "menen",
    "menet",
    "menette",
    "menevät",
    "meni",
    "menimme",
    "menin",
    "menit",
    "menivät",
    "mennessä",
    "mennyt",
    "menossa",
    "mihin",
    "miksi",
    "mikä",
    "mikäli",
    "mikään",
    "mille",
    "milloin",
    "milloinkan",
    "millä",
    "miltä",
    "minkä",
    "minne",
    "minua",
    "minulla",
    "minulle",
    "minulta",
    "minun",
    "minussa",
    "minusta",
    "minut",
    "minuun",
    "minä",
    "missä",
    "mistä",
    "miten",
    "mitkä",
    "mitä",
    "mitään",
    "moi",
    "molemmat",
    "mones",
    "monesti",
    "monet",
    "moni",
    "moniaalla",
    "moniaalle",
    "moniaalta",
    "monta",
    "muassa",
    "muiden",
    "muita",
    "muka",
    "mukaan",
    "mukaansa",
    "mukana",
    "mutta",
    "muu",
    "muualla",
    "muualle",
    "muualta",
    "muuanne",
    "muulloin",
    "muun",
    "muut",
    "muuta",
    "muutama",
    "muutaman",
    "muuten",
    "myöhemmin",
    "myös",
    "myöskin",
    "myöskään",
    "myötä",
    "ne",
    "neljä",
    "neljän",
    "neljää",
    "niiden",
    "niihin",
    "niiksi",
    "niille",
    "niillä",
    "niiltä",
    "niin",
    "niinä",
    "niissä",
    "niistä",
    "niitä",
    "noiden",
    "noihin",
    "noiksi",
    "noilla",
    "noille",
    "noilta",
    "noin",
    "noina",
    "noissa",
    "noista",
    "noita",
    "nopeammin",
    "nopeasti",
    "nopeiten",
    "nro",
    "nuo",
    "nyt",
    "näiden",
    "näihin",
    "näiksi",
    "näille",
    "näillä",
    "näiltä",
    "näin",
    "näinä",
    "näissä",
    "näistä",
    "näitä",
    "nämä",
    "ohi",
    "oikea",
    "oikealla",
    "oikein",
    "ole",
    "olemme",
    "olen",
    "olet",
    "olette",
    "oleva",
    "olevan",
    "olevat",
    "oli",
    "olimme",
    "olin",
    "olisi",
    "olisimme",
    "olisin",
    "olisit",
    "olisitte",
    "olisivat",
    "olit",
    "olitte",
    "olivat",
    "olla",
    "olleet",
    "ollut",
    "oma",
    "omaa",
    "omaan",
    "omaksi",
    "omalle",
    "omalta",
    "oman",
    "omassa",
    "omat",
    "omia",
    "omien",
    "omiin",
    "omiksi",
    "omille",
    "omilta",
    "omissa",
    "omista",
    "on",
    "onkin",
    "onko",
    "ovat",
    "paikoittain",
    "paitsi",
    "pakosti",
    "paljon",
    "paremmin",
    "parempi",
    "parhaillaan",
    "parhaiten",
    "perusteella",
    "peräti",
    "pian",
    "pieneen",
    "pieneksi",
    "pienelle",
    "pienellä",
    "pieneltä",
    "pienempi",
    "pienestä",
    "pieni",
    "pienin",
    "poikki",
    "puolesta",
    "puolestaan",
    "päälle",
    "runsaasti",
    "saakka",
    "sama",
    "samaa",
    "samaan",
    "samalla",
    "saman",
    "samat",
    "samoin",
    "satojen",
    "se",
    "seitsemän",
    "sekä",
    "sen",
    "seuraavat",
    "siellä",
    "sieltä",
    "siihen",
    "siinä",
    "siis",
    "siitä",
    "sijaan",
    "siksi",
    "sille",
    "silloin",
    "sillä",
    "silti",
    "siltä",
    "sinne",
    "sinua",
    "sinulla",
    "sinulle",
    "sinulta",
    "sinun",
    "sinussa",
    "sinusta",
    "sinut",
    "sinuun",
    "sinä",
    "sisäkkäin",
    "sisällä",
    "siten",
    "sitten",
    "sitä",
    "ssa",
    "sta",
    "suoraan",
    "suuntaan",
    "suuren",
    "suuret",
    "suuri",
    "suuria",
    "suurin",
    "suurten",
    "taa",
    "taas",
    "taemmas",
    "tahansa",
    "tai",
    "takaa",
    "takaisin",
    "takana",
    "takia",
    "tallä",
    "tapauksessa",
    "tarpeeksi",
    "tavalla",
    "tavoitteena",
    "te",
    "teidän",
    "teidät",
    "teihin",
    "teille",
    "teillä",
    "teiltä",
    "teissä",
    "teistä",
    "teitä",
    "tietysti",
    "todella",
    "toinen",
    "toisaalla",
    "toisaalle",
    "toisaalta",
    "toiseen",
    "toiseksi",
    "toisella",
    "toiselle",
    "toiselta",
    "toisemme",
    "toisen",
    "toisensa",
    "toisessa",
    "toisesta",
    "toista",
    "toistaiseksi",
    "toki",
    "tosin",
    "tule",
    "tulee",
    "tulemme",
    "tulen",
    "tulet",
    "tulette",
    "tulevat",
    "tulimme",
    "tulin",
    "tulisi",
    "tulisimme",
    "tulisin",
    "tulisit",
    "tulisitte",
    "tulisivat",
    "tulit",
    "tulitte",
    "tulivat",
    "tulla",
    "tulleet",
    "tullut",
    "tuntuu",
    "tuo",
    "tuohon",
    "tuoksi",
    "tuolla",
    "tuolle",
    "tuolloin",
    "tuolta",
    "tuon",
    "tuona",
    "tuonne",
    "tuossa",
    "tuosta",
    "tuota",
    "tuskin",
    "tykö",
    "tähän",
    "täksi",
    "tälle",
    "tällä",
    "tällöin",
    "tältä",
    "tämä",
    "tämän",
    "tänne",
    "tänä",
    "tänään",
    "tässä",
    "tästä",
    "täten",
    "tätä",
    "täysin",
    "täytyvät",
    "täytyy",
    "täällä",
    "täältä",
    "ulkopuolella",
    "usea",
    "useasti",
    "useimmiten",
    "usein",
    "useita",
    "uudeksi",
    "uudelleen",
    "uuden",
    "uudet",
    "uusi",
    "uusia",
    "uusien",
    "uusinta",
    "uuteen",
    "uutta",
    "vaan",
    "vai",
    "vaiheessa",
    "vaikea",
    "vaikean",
    "vaikeat",
    "vaikeilla",
    "vaikeille",
    "vaikeilta",
    "vaikeissa",
    "vaikeista",
    "vaikka",
    "vain",
    "varmasti",
    "varsin",
    "varsinkin",
    "varten",
    "vasemmalla",
    "vasen",
    "vasta",
    "vastaan",
    "vastakkain",
    "vastan",
    "verran",
    "vielä",
    "vierekkäin",
    "vieressä",
    "vieri",
    "viiden",
    "viime",
    "viimeinen",
    "viimeisen",
    "viimeksi",
    "viisi",
    "voi",
    "voidaan",
    "voimme",
    "voin",
    "voisi",
    "voit",
    "voitte",
    "voivat",
    "vuoden",
    "vuoksi",
    "vuosi",
    "vuosien",
    "vuosina",
    "vuotta",
    "vähemmän",
    "vähintään",
    "vähiten",
    "vähän",
    "välillä",
    "yhdeksän",
    "yhden",
    "yhdessä",
    "yhteen",
    "yhteensä",
    "yhteydessä",
    "yhteyteen",
    "yhtä",
    "yhtäälle",
    "yhtäällä",
    "yhtäältä",
    "yhtään",
    "yhä",
    "yksi",
    "yksin",
    "yksittäin",
    "yleensä",
    "ylemmäs",
    "yli",
    "ylös",
    "ympäri",
    "älköön",
    "älä",
];

const FI_NUM_WORDS: &[&str] = &[
    "nolla",
    "yksi",
    "kaksi",
    "kolme",
    "neljä",
    "viisi",
    "kuusi",
    "seitsemän",
    "kahdeksan",
    "yhdeksän",
    "kymmenen",
    "yksitoista",
    "kaksitoista",
    "kolmetoista",
    "neljätoista",
    "viisitoista",
    "kuusitoista",
    "seitsemäntoista",
    "kahdeksantoista",
    "yhdeksäntoista",
    "kaksikymmentä",
    "kolmekymmentä",
    "neljäkymmentä",
    "viisikymmentä",
    "kuusikymmentä",
    "seitsemänkymmentä",
    "kahdeksankymmentä",
    "yhdeksänkymmentä",
    "sata",
    "tuhat",
    "miljoona",
    "miljardi",
    "triljoona",
];

/// Evaluates the `LIKE_NUM` lexical attribute for Finnish (`fi`), matching `spacy/lang/fi/lex_attrs.py`.
#[must_use]
pub fn fi_like_num(text: &str) -> bool {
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
    FI_NUM_WORDS.contains(&low.as_str())
}

const FI_EXC_PIECES_0: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(*_*)", MorphemeRole::Stem).with_lemma("(*_*)")];
const FI_EXC_PIECES_1: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(-8", MorphemeRole::Stem).with_lemma("(-8")];
const FI_EXC_PIECES_2: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(-:", MorphemeRole::Stem).with_lemma("(-:")];
const FI_EXC_PIECES_3: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(-;", MorphemeRole::Stem).with_lemma("(-;")];
const FI_EXC_PIECES_4: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(-_-)", MorphemeRole::Stem).with_lemma("(-_-)")];
const FI_EXC_PIECES_5: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(._.)", MorphemeRole::Stem).with_lemma("(._.)")];
const FI_EXC_PIECES_6: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(:", MorphemeRole::Stem).with_lemma("(:")];
const FI_EXC_PIECES_7: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(;", MorphemeRole::Stem).with_lemma("(;")];
const FI_EXC_PIECES_8: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(=", MorphemeRole::Stem).with_lemma("(=")];
const FI_EXC_PIECES_9: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(>_<)", MorphemeRole::Stem).with_lemma("(>_<)")];
const FI_EXC_PIECES_10: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(^_^)", MorphemeRole::Stem).with_lemma("(^_^)")];
const FI_EXC_PIECES_11: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(o:", MorphemeRole::Stem).with_lemma("(o:")];
const FI_EXC_PIECES_12: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(¬_¬)", MorphemeRole::Stem).with_lemma("(¬_¬)")];
const FI_EXC_PIECES_13: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(ಠ_ಠ)", MorphemeRole::Stem).with_lemma("(ಠ_ಠ)")];
const FI_EXC_PIECES_14: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("(╯°□°）╯︵┻━┻", MorphemeRole::Stem).with_lemma("(╯°□°）╯︵┻━┻")];
const FI_EXC_PIECES_15: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(")-:", MorphemeRole::Stem).with_lemma(")-:")];
const FI_EXC_PIECES_16: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("):", MorphemeRole::Stem).with_lemma("):")];
const FI_EXC_PIECES_17: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("-_-", MorphemeRole::Stem).with_lemma("-_-")];
const FI_EXC_PIECES_18: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("-__-", MorphemeRole::Stem).with_lemma("-__-")];
const FI_EXC_PIECES_19: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("._.", MorphemeRole::Stem).with_lemma("._.")];
const FI_EXC_PIECES_20: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("0.0", MorphemeRole::Stem).with_lemma("0.0")];
const FI_EXC_PIECES_21: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("0.o", MorphemeRole::Stem).with_lemma("0.o")];
const FI_EXC_PIECES_22: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("0_0", MorphemeRole::Stem).with_lemma("0_0")];
const FI_EXC_PIECES_23: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("0_o", MorphemeRole::Stem).with_lemma("0_o")];
const FI_EXC_PIECES_24: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("8)", MorphemeRole::Stem).with_lemma("8)")];
const FI_EXC_PIECES_25: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("8-)", MorphemeRole::Stem).with_lemma("8-)")];
const FI_EXC_PIECES_26: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("8-D", MorphemeRole::Stem).with_lemma("8-d")];
const FI_EXC_PIECES_27: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("8D", MorphemeRole::Stem).with_lemma("8d")];
const FI_EXC_PIECES_28: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":'(", MorphemeRole::Stem).with_lemma(":'(")];
const FI_EXC_PIECES_29: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":')", MorphemeRole::Stem).with_lemma(":')")];
const FI_EXC_PIECES_30: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":'-(", MorphemeRole::Stem).with_lemma(":'-(")];
const FI_EXC_PIECES_31: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":'-)", MorphemeRole::Stem).with_lemma(":'-)")];
const FI_EXC_PIECES_32: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":(", MorphemeRole::Stem).with_lemma(":(")];
const FI_EXC_PIECES_33: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":((", MorphemeRole::Stem).with_lemma(":((")];
const FI_EXC_PIECES_34: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":(((", MorphemeRole::Stem).with_lemma(":(((")];
const FI_EXC_PIECES_35: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":()", MorphemeRole::Stem).with_lemma(":()")];
const FI_EXC_PIECES_36: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":)", MorphemeRole::Stem).with_lemma(":)")];
const FI_EXC_PIECES_37: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":))", MorphemeRole::Stem).with_lemma(":))")];
const FI_EXC_PIECES_38: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":)))", MorphemeRole::Stem).with_lemma(":)))")];
const FI_EXC_PIECES_39: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":*", MorphemeRole::Stem).with_lemma(":*")];
const FI_EXC_PIECES_40: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-(", MorphemeRole::Stem).with_lemma(":-(")];
const FI_EXC_PIECES_41: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-((", MorphemeRole::Stem).with_lemma(":-((")];
const FI_EXC_PIECES_42: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-(((", MorphemeRole::Stem).with_lemma(":-(((")];
const FI_EXC_PIECES_43: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-)", MorphemeRole::Stem).with_lemma(":-)")];
const FI_EXC_PIECES_44: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-))", MorphemeRole::Stem).with_lemma(":-))")];
const FI_EXC_PIECES_45: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-)))", MorphemeRole::Stem).with_lemma(":-)))")];
const FI_EXC_PIECES_46: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-*", MorphemeRole::Stem).with_lemma(":-*")];
const FI_EXC_PIECES_47: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-/", MorphemeRole::Stem).with_lemma(":-/")];
const FI_EXC_PIECES_48: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-0", MorphemeRole::Stem).with_lemma(":-0")];
const FI_EXC_PIECES_49: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-3", MorphemeRole::Stem).with_lemma(":-3")];
const FI_EXC_PIECES_50: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":->", MorphemeRole::Stem).with_lemma(":->")];
const FI_EXC_PIECES_51: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-D", MorphemeRole::Stem).with_lemma(":-d")];
const FI_EXC_PIECES_52: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-O", MorphemeRole::Stem).with_lemma(":-o")];
const FI_EXC_PIECES_53: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-P", MorphemeRole::Stem).with_lemma(":-p")];
const FI_EXC_PIECES_54: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-X", MorphemeRole::Stem).with_lemma(":-x")];
const FI_EXC_PIECES_55: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-]", MorphemeRole::Stem).with_lemma(":-]")];
const FI_EXC_PIECES_56: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-o", MorphemeRole::Stem).with_lemma(":-o")];
const FI_EXC_PIECES_57: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-p", MorphemeRole::Stem).with_lemma(":-p")];
const FI_EXC_PIECES_58: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-x", MorphemeRole::Stem).with_lemma(":-x")];
const FI_EXC_PIECES_59: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-|", MorphemeRole::Stem).with_lemma(":-|")];
const FI_EXC_PIECES_60: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":-}", MorphemeRole::Stem).with_lemma(":-}")];
const FI_EXC_PIECES_61: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":/", MorphemeRole::Stem).with_lemma(":/")];
const FI_EXC_PIECES_62: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":0", MorphemeRole::Stem).with_lemma(":0")];
const FI_EXC_PIECES_63: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":1", MorphemeRole::Stem).with_lemma(":1")];
const FI_EXC_PIECES_64: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":3", MorphemeRole::Stem).with_lemma(":3")];
const FI_EXC_PIECES_65: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":>", MorphemeRole::Stem).with_lemma(":>")];
const FI_EXC_PIECES_66: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":D", MorphemeRole::Stem).with_lemma(":d")];
const FI_EXC_PIECES_67: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":O", MorphemeRole::Stem).with_lemma(":o")];
const FI_EXC_PIECES_68: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":P", MorphemeRole::Stem).with_lemma(":p")];
const FI_EXC_PIECES_69: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":X", MorphemeRole::Stem).with_lemma(":x")];
const FI_EXC_PIECES_70: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":]", MorphemeRole::Stem).with_lemma(":]")];
const FI_EXC_PIECES_71: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":o", MorphemeRole::Stem).with_lemma(":o")];
const FI_EXC_PIECES_72: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":o)", MorphemeRole::Stem).with_lemma(":o)")];
const FI_EXC_PIECES_73: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":p", MorphemeRole::Stem).with_lemma(":p")];
const FI_EXC_PIECES_74: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":x", MorphemeRole::Stem).with_lemma(":x")];
const FI_EXC_PIECES_75: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":|", MorphemeRole::Stem).with_lemma(":|")];
const FI_EXC_PIECES_76: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(":}", MorphemeRole::Stem).with_lemma(":}")];
const FI_EXC_PIECES_77: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";)", MorphemeRole::Stem).with_lemma(";)")];
const FI_EXC_PIECES_78: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";-)", MorphemeRole::Stem).with_lemma(";-)")];
const FI_EXC_PIECES_79: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";-D", MorphemeRole::Stem).with_lemma(";-d")];
const FI_EXC_PIECES_80: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";D", MorphemeRole::Stem).with_lemma(";d")];
const FI_EXC_PIECES_81: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(";_;", MorphemeRole::Stem).with_lemma(";_;")];
const FI_EXC_PIECES_82: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<.<", MorphemeRole::Stem).with_lemma("<.<")];
const FI_EXC_PIECES_83: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("</3", MorphemeRole::Stem).with_lemma("</3")];
const FI_EXC_PIECES_84: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<3", MorphemeRole::Stem).with_lemma("<3")];
const FI_EXC_PIECES_85: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<33", MorphemeRole::Stem).with_lemma("<33")];
const FI_EXC_PIECES_86: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<333", MorphemeRole::Stem).with_lemma("<333")];
const FI_EXC_PIECES_87: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("<space>", MorphemeRole::Stem).with_lemma("<space>")];
const FI_EXC_PIECES_88: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=(", MorphemeRole::Stem).with_lemma("=(")];
const FI_EXC_PIECES_89: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=)", MorphemeRole::Stem).with_lemma("=)")];
const FI_EXC_PIECES_90: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=/", MorphemeRole::Stem).with_lemma("=/")];
const FI_EXC_PIECES_91: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=3", MorphemeRole::Stem).with_lemma("=3")];
const FI_EXC_PIECES_92: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=D", MorphemeRole::Stem).with_lemma("=d")];
const FI_EXC_PIECES_93: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=[", MorphemeRole::Stem).with_lemma("=[")];
const FI_EXC_PIECES_94: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=]", MorphemeRole::Stem).with_lemma("=]")];
const FI_EXC_PIECES_95: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("=|", MorphemeRole::Stem).with_lemma("=|")];
const FI_EXC_PIECES_96: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(">.<", MorphemeRole::Stem).with_lemma(">.<")];
const FI_EXC_PIECES_97: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(">.>", MorphemeRole::Stem).with_lemma(">.>")];
const FI_EXC_PIECES_98: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(">:(", MorphemeRole::Stem).with_lemma(">:(")];
const FI_EXC_PIECES_99: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(">:o", MorphemeRole::Stem).with_lemma(">:o")];
const FI_EXC_PIECES_100: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("><(((*>", MorphemeRole::Stem).with_lemma("><(((*>")];
const FI_EXC_PIECES_101: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("@_@", MorphemeRole::Stem).with_lemma("@_@")];
const FI_EXC_PIECES_102: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("C++", MorphemeRole::Stem).with_lemma("c++")];
const FI_EXC_PIECES_103: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_104: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_105: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_106: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_107: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_108: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_109: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_110: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_111: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_112: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_113: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_114: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_115: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_116: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_117: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_118: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_119: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_120: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_121: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_122: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_123: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_124: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_125: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_126: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_127: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_128: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_129: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_130: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_131: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_132: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_133: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_134: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_135: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_136: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_137: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_138: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_139: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_140: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_141: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_142: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_143: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_144: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_145: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_146: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_147: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_148: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_149: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_150: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_151: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_152: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("Mm.", MorphemeRole::Stem).with_lemma("mm.")];
const FI_EXC_PIECES_153: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_154: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_155: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_156: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_157: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_158: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_159: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_160: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("N:o", MorphemeRole::Stem).with_lemma("n:o")];
const FI_EXC_PIECES_161: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("O.O", MorphemeRole::Stem).with_lemma("o.o")];
const FI_EXC_PIECES_162: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("O.o", MorphemeRole::Stem).with_lemma("o.o")];
const FI_EXC_PIECES_163: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("O_O", MorphemeRole::Stem).with_lemma("o_o")];
const FI_EXC_PIECES_164: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("O_o", MorphemeRole::Stem).with_lemma("o_o")];
const FI_EXC_PIECES_165: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_166: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_167: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_168: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_169: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_170: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_171: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_172: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("V.V", MorphemeRole::Stem).with_lemma("v.v")];
const FI_EXC_PIECES_173: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("V_V", MorphemeRole::Stem).with_lemma("v_v")];
const FI_EXC_PIECES_174: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_175: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_176: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_177: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_178: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_179: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_180: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("Vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_181: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("XD", MorphemeRole::Stem).with_lemma("xd")];
const FI_EXC_PIECES_182: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("XDD", MorphemeRole::Stem).with_lemma("xdd")];
const FI_EXC_PIECES_183: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("[-:", MorphemeRole::Stem).with_lemma("[-:")];
const FI_EXC_PIECES_184: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("[:", MorphemeRole::Stem).with_lemma("[:")];
const FI_EXC_PIECES_185: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("[=", MorphemeRole::Stem).with_lemma("[=")];
const FI_EXC_PIECES_186: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("\\\")", MorphemeRole::Stem).with_lemma("\\\")")];
const FI_EXC_PIECES_187: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("\\n", MorphemeRole::Stem).with_lemma("\\n")];
const FI_EXC_PIECES_188: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("\\t", MorphemeRole::Stem).with_lemma("\\t")];
const FI_EXC_PIECES_189: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("]=", MorphemeRole::Stem).with_lemma("]=")];
const FI_EXC_PIECES_190: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("^_^", MorphemeRole::Stem).with_lemma("^_^")];
const FI_EXC_PIECES_191: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("^__^", MorphemeRole::Stem).with_lemma("^__^")];
const FI_EXC_PIECES_192: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("^___^", MorphemeRole::Stem).with_lemma("^___^")];
const FI_EXC_PIECES_193: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("a.", MorphemeRole::Stem).with_lemma("a.")];
const FI_EXC_PIECES_194: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("aik.", MorphemeRole::Stem).with_lemma("aik.")];
const FI_EXC_PIECES_195: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("alk.", MorphemeRole::Stem).with_lemma("alk.")];
const FI_EXC_PIECES_196: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("alv.", MorphemeRole::Stem).with_lemma("alv.")];
const FI_EXC_PIECES_197: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ao.", MorphemeRole::Stem).with_lemma("ao.")];
const FI_EXC_PIECES_198: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ark.", MorphemeRole::Stem).with_lemma("ark.")];
const FI_EXC_PIECES_199: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("as.", MorphemeRole::Stem).with_lemma("as.")];
const FI_EXC_PIECES_200: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("b.", MorphemeRole::Stem).with_lemma("b.")];
const FI_EXC_PIECES_201: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("c.", MorphemeRole::Stem).with_lemma("c.")];
const FI_EXC_PIECES_202: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("d.", MorphemeRole::Stem).with_lemma("d.")];
const FI_EXC_PIECES_203: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("e.", MorphemeRole::Stem).with_lemma("e.")];
const FI_EXC_PIECES_204: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("eaa.", MorphemeRole::Stem).with_lemma("eaa.")];
const FI_EXC_PIECES_205: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ed.", MorphemeRole::Stem).with_lemma("ed.")];
const FI_EXC_PIECES_206: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_207: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_208: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_209: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_210: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_211: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_212: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ehk", MorphemeRole::Proclitic)
        .with_norm("ehkä")
        .with_lemma("ehkä"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_213: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_214: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_215: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_216: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_217: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_218: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_219: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ell", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_220: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("em.", MorphemeRole::Stem).with_lemma("em.")];
const FI_EXC_PIECES_221: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("esim.", MorphemeRole::Stem).with_lemma("esim.")];
const FI_EXC_PIECES_222: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_223: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_224: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_225: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_226: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_227: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_228: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ett", MorphemeRole::Proclitic)
        .with_norm("että")
        .with_lemma("että"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_229: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("f.", MorphemeRole::Stem).with_lemma("f.")];
const FI_EXC_PIECES_230: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("g.", MorphemeRole::Stem).with_lemma("g.")];
const FI_EXC_PIECES_231: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("h.", MorphemeRole::Stem).with_lemma("h.")];
const FI_EXC_PIECES_232: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("huom.", MorphemeRole::Stem).with_lemma("huom.")];
const FI_EXC_PIECES_233: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("i.", MorphemeRole::Stem).with_lemma("i.")];
const FI_EXC_PIECES_234: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("j.", MorphemeRole::Stem).with_lemma("j.")];
const FI_EXC_PIECES_235: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("jne.", MorphemeRole::Stem).with_lemma("jne.")];
const FI_EXC_PIECES_236: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("joht.", MorphemeRole::Stem).with_lemma("joht.")];
const FI_EXC_PIECES_237: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_238: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_239: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_240: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_241: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_242: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_243: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("joll", MorphemeRole::Proclitic)
        .with_norm("jos")
        .with_lemma("jos"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_244: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_245: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_246: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_247: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_248: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_249: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_250: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("jott", MorphemeRole::Proclitic)
        .with_norm("jotta")
        .with_lemma("jotta"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_251: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("k.", MorphemeRole::Stem).with_lemma("k.")];
const FI_EXC_PIECES_252: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ko.", MorphemeRole::Stem).with_lemma("ko.")];
const FI_EXC_PIECES_253: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_254: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_255: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_256: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_257: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_258: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_259: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("kosk", MorphemeRole::Proclitic)
        .with_norm("koska")
        .with_lemma("koska"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_260: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ks.", MorphemeRole::Stem).with_lemma("ks.")];
const FI_EXC_PIECES_261: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("l.", MorphemeRole::Stem).with_lemma("l.")];
const FI_EXC_PIECES_262: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("lk.", MorphemeRole::Stem).with_lemma("lk.")];
const FI_EXC_PIECES_263: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("lkm.", MorphemeRole::Stem).with_lemma("lkm.")];
const FI_EXC_PIECES_264: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("lyh.", MorphemeRole::Stem).with_lemma("lyh.")];
const FI_EXC_PIECES_265: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("läh.", MorphemeRole::Stem).with_lemma("läh.")];
const FI_EXC_PIECES_266: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("m.", MorphemeRole::Stem).with_lemma("m.")];
const FI_EXC_PIECES_267: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("miel.", MorphemeRole::Stem).with_lemma("miel.")];
const FI_EXC_PIECES_268: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_269: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_270: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_271: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_272: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_273: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_274: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("miks", MorphemeRole::Proclitic)
        .with_norm("miksi")
        .with_lemma("miksi"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_275: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("milj.", MorphemeRole::Stem).with_lemma("milj.")];
const FI_EXC_PIECES_276: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ml.", MorphemeRole::Stem).with_lemma("ml.")];
const FI_EXC_PIECES_277: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("mm.", MorphemeRole::Stem).with_lemma("mm.")];
const FI_EXC_PIECES_278: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_279: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_280: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_281: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_282: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_283: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_284: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("mutt", MorphemeRole::Proclitic)
        .with_norm("mutta")
        .with_lemma("mutta"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_285: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("myöh.", MorphemeRole::Stem).with_lemma("myöh.")];
const FI_EXC_PIECES_286: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("n.", MorphemeRole::Stem).with_lemma("n.")];
const FI_EXC_PIECES_287: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("n:o", MorphemeRole::Stem).with_lemma("n:o")];
const FI_EXC_PIECES_288: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nimim.", MorphemeRole::Stem).with_lemma("nimim.")];
const FI_EXC_PIECES_289: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nro", MorphemeRole::Stem).with_lemma("nro")];
const FI_EXC_PIECES_290: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ns.", MorphemeRole::Stem).with_lemma("ns.")];
const FI_EXC_PIECES_291: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("nyk.", MorphemeRole::Stem).with_lemma("nyk.")];
const FI_EXC_PIECES_292: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o.", MorphemeRole::Stem).with_lemma("o.")];
const FI_EXC_PIECES_293: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o.0", MorphemeRole::Stem).with_lemma("o.0")];
const FI_EXC_PIECES_294: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o.O", MorphemeRole::Stem).with_lemma("o.o")];
const FI_EXC_PIECES_295: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o.o", MorphemeRole::Stem).with_lemma("o.o")];
const FI_EXC_PIECES_296: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o_0", MorphemeRole::Stem).with_lemma("o_0")];
const FI_EXC_PIECES_297: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o_O", MorphemeRole::Stem).with_lemma("o_o")];
const FI_EXC_PIECES_298: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("o_o", MorphemeRole::Stem).with_lemma("o_o")];
const FI_EXC_PIECES_299: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("oik.", MorphemeRole::Stem).with_lemma("oik.")];
const FI_EXC_PIECES_300: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("os.", MorphemeRole::Stem).with_lemma("os.")];
const FI_EXC_PIECES_301: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("p.", MorphemeRole::Stem).with_lemma("p.")];
const FI_EXC_PIECES_302: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("par.", MorphemeRole::Stem).with_lemma("par.")];
const FI_EXC_PIECES_303: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("per.", MorphemeRole::Stem).with_lemma("per.")];
const FI_EXC_PIECES_304: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pj.", MorphemeRole::Stem).with_lemma("pj.")];
const FI_EXC_PIECES_305: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("po.", MorphemeRole::Stem).with_lemma("po.")];
const FI_EXC_PIECES_306: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("prof.", MorphemeRole::Stem).with_lemma("prof.")];
const FI_EXC_PIECES_307: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("puh.", MorphemeRole::Stem).with_lemma("puh.")];
const FI_EXC_PIECES_308: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("puh.joht.", MorphemeRole::Stem).with_lemma("puh.joht.")];
const FI_EXC_PIECES_309: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("pvm.", MorphemeRole::Stem).with_lemma("pvm.")];
const FI_EXC_PIECES_310: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("q.", MorphemeRole::Stem).with_lemma("q.")];
const FI_EXC_PIECES_311: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("r.", MorphemeRole::Stem).with_lemma("r.")];
const FI_EXC_PIECES_312: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("rak.", MorphemeRole::Stem).with_lemma("rak.")];
const FI_EXC_PIECES_313: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ry.", MorphemeRole::Stem).with_lemma("ry.")];
const FI_EXC_PIECES_314: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("s.", MorphemeRole::Stem).with_lemma("s.")];
const FI_EXC_PIECES_315: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("siht.", MorphemeRole::Stem).with_lemma("siht.")];
const FI_EXC_PIECES_316: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_317: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_318: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_319: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_320: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_321: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_322: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("siks", MorphemeRole::Proclitic)
        .with_norm("siksi")
        .with_lemma("siksi"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_323: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("so.", MorphemeRole::Stem).with_lemma("so.")];
const FI_EXC_PIECES_324: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("srk.", MorphemeRole::Stem).with_lemma("srk.")];
const FI_EXC_PIECES_325: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("synt.", MorphemeRole::Stem).with_lemma("synt.")];
const FI_EXC_PIECES_326: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("t.", MorphemeRole::Stem).with_lemma("t.")];
const FI_EXC_PIECES_327: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tark.", MorphemeRole::Stem).with_lemma("tark.")];
const FI_EXC_PIECES_328: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("til.", MorphemeRole::Stem).with_lemma("til.")];
const FI_EXC_PIECES_329: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("tms.", MorphemeRole::Stem).with_lemma("tms.")];
const FI_EXC_PIECES_330: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("toim.", MorphemeRole::Stem).with_lemma("toim.")];
const FI_EXC_PIECES_331: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ts.", MorphemeRole::Stem).with_lemma("ts.")];
const FI_EXC_PIECES_332: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("u.", MorphemeRole::Stem).with_lemma("u.")];
const FI_EXC_PIECES_333: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("v.", MorphemeRole::Stem).with_lemma("v.")];
const FI_EXC_PIECES_334: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("v.v", MorphemeRole::Stem).with_lemma("v.v")];
const FI_EXC_PIECES_335: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("v_v", MorphemeRole::Stem).with_lemma("v_v")];
const FI_EXC_PIECES_336: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("ei", MorphemeRole::Stem)
        .with_norm("ei")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_337: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("eivat", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_338: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("eivät", MorphemeRole::Stem)
        .with_norm("eivät")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_339: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("emme", MorphemeRole::Stem)
        .with_norm("emme")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_340: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("en", MorphemeRole::Stem)
        .with_norm("en")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_341: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("et", MorphemeRole::Stem)
        .with_norm("et")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_342: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("vaikk", MorphemeRole::Proclitic)
        .with_norm("vaikka")
        .with_lemma("vaikka"),
    StaticExceptionPiece::new("ette", MorphemeRole::Stem)
        .with_norm("ette")
        .with_lemma("ei"),
];
const FI_EXC_PIECES_343: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vas.", MorphemeRole::Stem).with_lemma("vas.")];
const FI_EXC_PIECES_344: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vast.", MorphemeRole::Stem).with_lemma("vast.")];
const FI_EXC_PIECES_345: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vm.", MorphemeRole::Stem).with_lemma("vm.")];
const FI_EXC_PIECES_346: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("vrt.", MorphemeRole::Stem).with_lemma("vrt.")];
const FI_EXC_PIECES_347: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("w.", MorphemeRole::Stem).with_lemma("w.")];
const FI_EXC_PIECES_348: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("x.", MorphemeRole::Stem).with_lemma("x.")];
const FI_EXC_PIECES_349: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("xD", MorphemeRole::Stem).with_lemma("xd")];
const FI_EXC_PIECES_350: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("xDD", MorphemeRole::Stem).with_lemma("xdd")];
const FI_EXC_PIECES_351: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("y.", MorphemeRole::Stem).with_lemma("y.")];
const FI_EXC_PIECES_352: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("yht.", MorphemeRole::Stem).with_lemma("yht.")];
const FI_EXC_PIECES_353: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("yl.", MorphemeRole::Stem).with_lemma("yl.")];
const FI_EXC_PIECES_354: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("yliopp.", MorphemeRole::Stem).with_lemma("yliopp.")];
const FI_EXC_PIECES_355: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ym.", MorphemeRole::Stem).with_lemma("ym.")];
const FI_EXC_PIECES_356: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("yms.", MorphemeRole::Stem).with_lemma("yms.")];
const FI_EXC_PIECES_357: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("yo.", MorphemeRole::Stem).with_lemma("yo.")];
const FI_EXC_PIECES_358: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("z.", MorphemeRole::Stem).with_lemma("z.")];
const FI_EXC_PIECES_359: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("¯\\(ツ)/¯", MorphemeRole::Stem).with_lemma("¯\\(ツ)/¯")];
const FI_EXC_PIECES_360: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°", MorphemeRole::Symbol).with_lemma("°"),
    StaticExceptionPiece::new("C", MorphemeRole::Stem).with_lemma("C"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const FI_EXC_PIECES_361: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°", MorphemeRole::Symbol).with_lemma("°"),
    StaticExceptionPiece::new("F", MorphemeRole::Stem).with_lemma("F"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const FI_EXC_PIECES_362: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°", MorphemeRole::Symbol).with_lemma("°"),
    StaticExceptionPiece::new("K", MorphemeRole::Stem).with_lemma("K"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const FI_EXC_PIECES_363: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°", MorphemeRole::Symbol).with_lemma("°"),
    StaticExceptionPiece::new("c", MorphemeRole::Stem).with_lemma("c"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const FI_EXC_PIECES_364: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°", MorphemeRole::Symbol).with_lemma("°"),
    StaticExceptionPiece::new("f", MorphemeRole::Stem).with_lemma("f"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const FI_EXC_PIECES_365: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("°", MorphemeRole::Symbol).with_lemma("°"),
    StaticExceptionPiece::new("k", MorphemeRole::Stem).with_lemma("k"),
    StaticExceptionPiece::new(".", MorphemeRole::Punct).with_lemma("."),
];
const FI_EXC_PIECES_366: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ä.", MorphemeRole::Stem).with_lemma("ä.")];
const FI_EXC_PIECES_367: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ö.", MorphemeRole::Stem).with_lemma("ö.")];
const FI_EXC_PIECES_368: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ü.", MorphemeRole::Stem).with_lemma("ü.")];
const FI_EXC_PIECES_369: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ಠ_ಠ", MorphemeRole::Stem).with_lemma("ಠ_ಠ")];
const FI_EXC_PIECES_370: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ಠ︵ಠ", MorphemeRole::Stem).with_lemma("ಠ︵ಠ")];

pub(crate) fn build_fi_exceptions() -> Vec<StaticWordException> {
    vec![
        StaticWordException::unit("(*_*)", FI_EXC_PIECES_0, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(-8", FI_EXC_PIECES_1, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(-:", FI_EXC_PIECES_2, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(-;", FI_EXC_PIECES_3, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(-_-)", FI_EXC_PIECES_4, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(._.)", FI_EXC_PIECES_5, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(:", FI_EXC_PIECES_6, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(;", FI_EXC_PIECES_7, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(=", FI_EXC_PIECES_8, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(>_<)", FI_EXC_PIECES_9, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(^_^)", FI_EXC_PIECES_10, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(o:", FI_EXC_PIECES_11, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(¬_¬)", FI_EXC_PIECES_12, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(ಠ_ಠ)", FI_EXC_PIECES_13, false, "FI_ABBR_EXC"),
        StaticWordException::unit("(╯°□°）╯︵┻━┻", FI_EXC_PIECES_14, false, "FI_ABBR_EXC"),
        StaticWordException::unit(")-:", FI_EXC_PIECES_15, false, "FI_ABBR_EXC"),
        StaticWordException::unit("):", FI_EXC_PIECES_16, false, "FI_ABBR_EXC"),
        StaticWordException::unit("-_-", FI_EXC_PIECES_17, false, "FI_ABBR_EXC"),
        StaticWordException::unit("-__-", FI_EXC_PIECES_18, false, "FI_ABBR_EXC"),
        StaticWordException::unit("._.", FI_EXC_PIECES_19, false, "FI_ABBR_EXC"),
        StaticWordException::unit("0.0", FI_EXC_PIECES_20, false, "FI_ABBR_EXC"),
        StaticWordException::unit("0.o", FI_EXC_PIECES_21, false, "FI_ABBR_EXC"),
        StaticWordException::unit("0_0", FI_EXC_PIECES_22, false, "FI_ABBR_EXC"),
        StaticWordException::unit("0_o", FI_EXC_PIECES_23, false, "FI_ABBR_EXC"),
        StaticWordException::unit("8)", FI_EXC_PIECES_24, false, "FI_ABBR_EXC"),
        StaticWordException::unit("8-)", FI_EXC_PIECES_25, false, "FI_ABBR_EXC"),
        StaticWordException::unit("8-D", FI_EXC_PIECES_26, false, "FI_ABBR_EXC"),
        StaticWordException::unit("8D", FI_EXC_PIECES_27, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":'(", FI_EXC_PIECES_28, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":')", FI_EXC_PIECES_29, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":'-(", FI_EXC_PIECES_30, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":'-)", FI_EXC_PIECES_31, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":(", FI_EXC_PIECES_32, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":((", FI_EXC_PIECES_33, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":(((", FI_EXC_PIECES_34, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":()", FI_EXC_PIECES_35, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":)", FI_EXC_PIECES_36, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":))", FI_EXC_PIECES_37, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":)))", FI_EXC_PIECES_38, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":*", FI_EXC_PIECES_39, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-(", FI_EXC_PIECES_40, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-((", FI_EXC_PIECES_41, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-(((", FI_EXC_PIECES_42, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-)", FI_EXC_PIECES_43, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-))", FI_EXC_PIECES_44, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-)))", FI_EXC_PIECES_45, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-*", FI_EXC_PIECES_46, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-/", FI_EXC_PIECES_47, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-0", FI_EXC_PIECES_48, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-3", FI_EXC_PIECES_49, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":->", FI_EXC_PIECES_50, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-D", FI_EXC_PIECES_51, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-O", FI_EXC_PIECES_52, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-P", FI_EXC_PIECES_53, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-X", FI_EXC_PIECES_54, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-]", FI_EXC_PIECES_55, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-o", FI_EXC_PIECES_56, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-p", FI_EXC_PIECES_57, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-x", FI_EXC_PIECES_58, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-|", FI_EXC_PIECES_59, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":-}", FI_EXC_PIECES_60, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":/", FI_EXC_PIECES_61, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":0", FI_EXC_PIECES_62, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":1", FI_EXC_PIECES_63, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":3", FI_EXC_PIECES_64, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":>", FI_EXC_PIECES_65, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":D", FI_EXC_PIECES_66, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":O", FI_EXC_PIECES_67, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":P", FI_EXC_PIECES_68, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":X", FI_EXC_PIECES_69, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":]", FI_EXC_PIECES_70, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":o", FI_EXC_PIECES_71, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":o)", FI_EXC_PIECES_72, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":p", FI_EXC_PIECES_73, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":x", FI_EXC_PIECES_74, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":|", FI_EXC_PIECES_75, false, "FI_ABBR_EXC"),
        StaticWordException::unit(":}", FI_EXC_PIECES_76, false, "FI_ABBR_EXC"),
        StaticWordException::unit(";)", FI_EXC_PIECES_77, false, "FI_ABBR_EXC"),
        StaticWordException::unit(";-)", FI_EXC_PIECES_78, false, "FI_ABBR_EXC"),
        StaticWordException::unit(";-D", FI_EXC_PIECES_79, false, "FI_ABBR_EXC"),
        StaticWordException::unit(";D", FI_EXC_PIECES_80, false, "FI_ABBR_EXC"),
        StaticWordException::unit(";_;", FI_EXC_PIECES_81, false, "FI_ABBR_EXC"),
        StaticWordException::unit("<.<", FI_EXC_PIECES_82, false, "FI_ABBR_EXC"),
        StaticWordException::unit("</3", FI_EXC_PIECES_83, false, "FI_ABBR_EXC"),
        StaticWordException::unit("<3", FI_EXC_PIECES_84, false, "FI_ABBR_EXC"),
        StaticWordException::unit("<33", FI_EXC_PIECES_85, false, "FI_ABBR_EXC"),
        StaticWordException::unit("<333", FI_EXC_PIECES_86, false, "FI_ABBR_EXC"),
        StaticWordException::unit("<space>", FI_EXC_PIECES_87, false, "FI_ABBR_EXC"),
        StaticWordException::unit("=(", FI_EXC_PIECES_88, false, "FI_ABBR_EXC"),
        StaticWordException::unit("=)", FI_EXC_PIECES_89, false, "FI_ABBR_EXC"),
        StaticWordException::unit("=/", FI_EXC_PIECES_90, false, "FI_ABBR_EXC"),
        StaticWordException::unit("=3", FI_EXC_PIECES_91, false, "FI_ABBR_EXC"),
        StaticWordException::unit("=D", FI_EXC_PIECES_92, false, "FI_ABBR_EXC"),
        StaticWordException::unit("=[", FI_EXC_PIECES_93, false, "FI_ABBR_EXC"),
        StaticWordException::unit("=]", FI_EXC_PIECES_94, false, "FI_ABBR_EXC"),
        StaticWordException::unit("=|", FI_EXC_PIECES_95, false, "FI_ABBR_EXC"),
        StaticWordException::unit(">.<", FI_EXC_PIECES_96, false, "FI_ABBR_EXC"),
        StaticWordException::unit(">.>", FI_EXC_PIECES_97, false, "FI_ABBR_EXC"),
        StaticWordException::unit(">:(", FI_EXC_PIECES_98, false, "FI_ABBR_EXC"),
        StaticWordException::unit(">:o", FI_EXC_PIECES_99, false, "FI_ABBR_EXC"),
        StaticWordException::unit("><(((*>", FI_EXC_PIECES_100, false, "FI_ABBR_EXC"),
        StaticWordException::unit("@_@", FI_EXC_PIECES_101, false, "FI_ABBR_EXC"),
        StaticWordException::unit("C++", FI_EXC_PIECES_102, false, "FI_ABBR_EXC"),
        StaticWordException::unit("Ehkei", FI_EXC_PIECES_103, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ehkeivat", FI_EXC_PIECES_104, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ehkeivät", FI_EXC_PIECES_105, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ehkemme", FI_EXC_PIECES_106, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ehken", FI_EXC_PIECES_107, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ehket", FI_EXC_PIECES_108, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ehkette", FI_EXC_PIECES_109, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ellei", FI_EXC_PIECES_110, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Elleivat", FI_EXC_PIECES_111, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Elleivät", FI_EXC_PIECES_112, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ellemme", FI_EXC_PIECES_113, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ellen", FI_EXC_PIECES_114, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ellet", FI_EXC_PIECES_115, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ellette", FI_EXC_PIECES_116, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ettei", FI_EXC_PIECES_117, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Etteivat", FI_EXC_PIECES_118, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Etteivät", FI_EXC_PIECES_119, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ettemme", FI_EXC_PIECES_120, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Etten", FI_EXC_PIECES_121, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ettet", FI_EXC_PIECES_122, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Ettette", FI_EXC_PIECES_123, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jollei", FI_EXC_PIECES_124, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jolleivat", FI_EXC_PIECES_125, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jolleivät", FI_EXC_PIECES_126, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jollemme", FI_EXC_PIECES_127, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jollen", FI_EXC_PIECES_128, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jollet", FI_EXC_PIECES_129, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jollette", FI_EXC_PIECES_130, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jottei", FI_EXC_PIECES_131, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jotteivat", FI_EXC_PIECES_132, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jotteivät", FI_EXC_PIECES_133, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jottemme", FI_EXC_PIECES_134, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jotten", FI_EXC_PIECES_135, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jottet", FI_EXC_PIECES_136, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Jottette", FI_EXC_PIECES_137, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Koskei", FI_EXC_PIECES_138, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Koskeivat", FI_EXC_PIECES_139, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Koskeivät", FI_EXC_PIECES_140, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Koskemme", FI_EXC_PIECES_141, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Kosken", FI_EXC_PIECES_142, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Kosket", FI_EXC_PIECES_143, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Koskette", FI_EXC_PIECES_144, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Miksei", FI_EXC_PIECES_145, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Mikseivat", FI_EXC_PIECES_146, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Mikseivät", FI_EXC_PIECES_147, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Miksemme", FI_EXC_PIECES_148, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Miksen", FI_EXC_PIECES_149, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Mikset", FI_EXC_PIECES_150, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Miksette", FI_EXC_PIECES_151, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Mm.", FI_EXC_PIECES_152, false, "FI_ABBR_EXC"),
        StaticWordException::unit("Muttei", FI_EXC_PIECES_153, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Mutteivat", FI_EXC_PIECES_154, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Mutteivät", FI_EXC_PIECES_155, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Muttemme", FI_EXC_PIECES_156, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Mutten", FI_EXC_PIECES_157, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Muttet", FI_EXC_PIECES_158, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Muttette", FI_EXC_PIECES_159, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("N:o", FI_EXC_PIECES_160, false, "FI_ABBR_EXC"),
        StaticWordException::unit("O.O", FI_EXC_PIECES_161, false, "FI_ABBR_EXC"),
        StaticWordException::unit("O.o", FI_EXC_PIECES_162, false, "FI_ABBR_EXC"),
        StaticWordException::unit("O_O", FI_EXC_PIECES_163, false, "FI_ABBR_EXC"),
        StaticWordException::unit("O_o", FI_EXC_PIECES_164, false, "FI_ABBR_EXC"),
        StaticWordException::unit("Siksei", FI_EXC_PIECES_165, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Sikseivat", FI_EXC_PIECES_166, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Sikseivät", FI_EXC_PIECES_167, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Siksemme", FI_EXC_PIECES_168, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Siksen", FI_EXC_PIECES_169, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Sikset", FI_EXC_PIECES_170, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Siksette", FI_EXC_PIECES_171, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("V.V", FI_EXC_PIECES_172, false, "FI_ABBR_EXC"),
        StaticWordException::unit("V_V", FI_EXC_PIECES_173, false, "FI_ABBR_EXC"),
        StaticWordException::unit("Vaikkei", FI_EXC_PIECES_174, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit(
            "Vaikkeivat",
            FI_EXC_PIECES_175,
            false,
            "FI_CONJ_CONTRACTION",
        ),
        StaticWordException::unit(
            "Vaikkeivät",
            FI_EXC_PIECES_176,
            false,
            "FI_CONJ_CONTRACTION",
        ),
        StaticWordException::unit("Vaikkemme", FI_EXC_PIECES_177, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Vaikken", FI_EXC_PIECES_178, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Vaikket", FI_EXC_PIECES_179, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("Vaikkette", FI_EXC_PIECES_180, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("XD", FI_EXC_PIECES_181, false, "FI_ABBR_EXC"),
        StaticWordException::unit("XDD", FI_EXC_PIECES_182, false, "FI_ABBR_EXC"),
        StaticWordException::unit("[-:", FI_EXC_PIECES_183, false, "FI_ABBR_EXC"),
        StaticWordException::unit("[:", FI_EXC_PIECES_184, false, "FI_ABBR_EXC"),
        StaticWordException::unit("[=", FI_EXC_PIECES_185, false, "FI_ABBR_EXC"),
        StaticWordException::unit("\\\")", FI_EXC_PIECES_186, false, "FI_ABBR_EXC"),
        StaticWordException::unit("\\n", FI_EXC_PIECES_187, false, "FI_ABBR_EXC"),
        StaticWordException::unit("\\t", FI_EXC_PIECES_188, false, "FI_ABBR_EXC"),
        StaticWordException::unit("]=", FI_EXC_PIECES_189, false, "FI_ABBR_EXC"),
        StaticWordException::unit("^_^", FI_EXC_PIECES_190, false, "FI_ABBR_EXC"),
        StaticWordException::unit("^__^", FI_EXC_PIECES_191, false, "FI_ABBR_EXC"),
        StaticWordException::unit("^___^", FI_EXC_PIECES_192, false, "FI_ABBR_EXC"),
        StaticWordException::unit("a.", FI_EXC_PIECES_193, false, "FI_ABBR_EXC"),
        StaticWordException::unit("aik.", FI_EXC_PIECES_194, false, "FI_ABBR_EXC"),
        StaticWordException::unit("alk.", FI_EXC_PIECES_195, false, "FI_ABBR_EXC"),
        StaticWordException::unit("alv.", FI_EXC_PIECES_196, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ao.", FI_EXC_PIECES_197, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ark.", FI_EXC_PIECES_198, false, "FI_ABBR_EXC"),
        StaticWordException::unit("as.", FI_EXC_PIECES_199, false, "FI_ABBR_EXC"),
        StaticWordException::unit("b.", FI_EXC_PIECES_200, false, "FI_ABBR_EXC"),
        StaticWordException::unit("c.", FI_EXC_PIECES_201, false, "FI_ABBR_EXC"),
        StaticWordException::unit("d.", FI_EXC_PIECES_202, false, "FI_ABBR_EXC"),
        StaticWordException::unit("e.", FI_EXC_PIECES_203, false, "FI_ABBR_EXC"),
        StaticWordException::unit("eaa.", FI_EXC_PIECES_204, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ed.", FI_EXC_PIECES_205, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ehkei", FI_EXC_PIECES_206, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ehkeivat", FI_EXC_PIECES_207, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ehkeivät", FI_EXC_PIECES_208, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ehkemme", FI_EXC_PIECES_209, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ehken", FI_EXC_PIECES_210, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ehket", FI_EXC_PIECES_211, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ehkette", FI_EXC_PIECES_212, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ellei", FI_EXC_PIECES_213, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("elleivat", FI_EXC_PIECES_214, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("elleivät", FI_EXC_PIECES_215, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ellemme", FI_EXC_PIECES_216, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ellen", FI_EXC_PIECES_217, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ellet", FI_EXC_PIECES_218, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ellette", FI_EXC_PIECES_219, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("em.", FI_EXC_PIECES_220, false, "FI_ABBR_EXC"),
        StaticWordException::unit("esim.", FI_EXC_PIECES_221, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ettei", FI_EXC_PIECES_222, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("etteivat", FI_EXC_PIECES_223, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("etteivät", FI_EXC_PIECES_224, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ettemme", FI_EXC_PIECES_225, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("etten", FI_EXC_PIECES_226, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ettet", FI_EXC_PIECES_227, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ettette", FI_EXC_PIECES_228, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("f.", FI_EXC_PIECES_229, false, "FI_ABBR_EXC"),
        StaticWordException::unit("g.", FI_EXC_PIECES_230, false, "FI_ABBR_EXC"),
        StaticWordException::unit("h.", FI_EXC_PIECES_231, false, "FI_ABBR_EXC"),
        StaticWordException::unit("huom.", FI_EXC_PIECES_232, false, "FI_ABBR_EXC"),
        StaticWordException::unit("i.", FI_EXC_PIECES_233, false, "FI_ABBR_EXC"),
        StaticWordException::unit("j.", FI_EXC_PIECES_234, false, "FI_ABBR_EXC"),
        StaticWordException::unit("jne.", FI_EXC_PIECES_235, false, "FI_ABBR_EXC"),
        StaticWordException::unit("joht.", FI_EXC_PIECES_236, false, "FI_ABBR_EXC"),
        StaticWordException::unit("jollei", FI_EXC_PIECES_237, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jolleivat", FI_EXC_PIECES_238, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jolleivät", FI_EXC_PIECES_239, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jollemme", FI_EXC_PIECES_240, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jollen", FI_EXC_PIECES_241, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jollet", FI_EXC_PIECES_242, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jollette", FI_EXC_PIECES_243, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jottei", FI_EXC_PIECES_244, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jotteivat", FI_EXC_PIECES_245, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jotteivät", FI_EXC_PIECES_246, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jottemme", FI_EXC_PIECES_247, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jotten", FI_EXC_PIECES_248, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jottet", FI_EXC_PIECES_249, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("jottette", FI_EXC_PIECES_250, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("k.", FI_EXC_PIECES_251, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ko.", FI_EXC_PIECES_252, false, "FI_ABBR_EXC"),
        StaticWordException::unit("koskei", FI_EXC_PIECES_253, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("koskeivat", FI_EXC_PIECES_254, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("koskeivät", FI_EXC_PIECES_255, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("koskemme", FI_EXC_PIECES_256, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("kosken", FI_EXC_PIECES_257, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("kosket", FI_EXC_PIECES_258, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("koskette", FI_EXC_PIECES_259, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("ks.", FI_EXC_PIECES_260, false, "FI_ABBR_EXC"),
        StaticWordException::unit("l.", FI_EXC_PIECES_261, false, "FI_ABBR_EXC"),
        StaticWordException::unit("lk.", FI_EXC_PIECES_262, false, "FI_ABBR_EXC"),
        StaticWordException::unit("lkm.", FI_EXC_PIECES_263, false, "FI_ABBR_EXC"),
        StaticWordException::unit("lyh.", FI_EXC_PIECES_264, false, "FI_ABBR_EXC"),
        StaticWordException::unit("läh.", FI_EXC_PIECES_265, false, "FI_ABBR_EXC"),
        StaticWordException::unit("m.", FI_EXC_PIECES_266, false, "FI_ABBR_EXC"),
        StaticWordException::unit("miel.", FI_EXC_PIECES_267, false, "FI_ABBR_EXC"),
        StaticWordException::unit("miksei", FI_EXC_PIECES_268, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("mikseivat", FI_EXC_PIECES_269, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("mikseivät", FI_EXC_PIECES_270, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("miksemme", FI_EXC_PIECES_271, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("miksen", FI_EXC_PIECES_272, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("mikset", FI_EXC_PIECES_273, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("miksette", FI_EXC_PIECES_274, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("milj.", FI_EXC_PIECES_275, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ml.", FI_EXC_PIECES_276, false, "FI_ABBR_EXC"),
        StaticWordException::unit("mm.", FI_EXC_PIECES_277, false, "FI_ABBR_EXC"),
        StaticWordException::unit("muttei", FI_EXC_PIECES_278, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("mutteivat", FI_EXC_PIECES_279, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("mutteivät", FI_EXC_PIECES_280, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("muttemme", FI_EXC_PIECES_281, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("mutten", FI_EXC_PIECES_282, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("muttet", FI_EXC_PIECES_283, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("muttette", FI_EXC_PIECES_284, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("myöh.", FI_EXC_PIECES_285, false, "FI_ABBR_EXC"),
        StaticWordException::unit("n.", FI_EXC_PIECES_286, false, "FI_ABBR_EXC"),
        StaticWordException::unit("n:o", FI_EXC_PIECES_287, false, "FI_ABBR_EXC"),
        StaticWordException::unit("nimim.", FI_EXC_PIECES_288, false, "FI_ABBR_EXC"),
        StaticWordException::unit("nro", FI_EXC_PIECES_289, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ns.", FI_EXC_PIECES_290, false, "FI_ABBR_EXC"),
        StaticWordException::unit("nyk.", FI_EXC_PIECES_291, false, "FI_ABBR_EXC"),
        StaticWordException::unit("o.", FI_EXC_PIECES_292, false, "FI_ABBR_EXC"),
        StaticWordException::unit("o.0", FI_EXC_PIECES_293, false, "FI_ABBR_EXC"),
        StaticWordException::unit("o.O", FI_EXC_PIECES_294, false, "FI_ABBR_EXC"),
        StaticWordException::unit("o.o", FI_EXC_PIECES_295, false, "FI_ABBR_EXC"),
        StaticWordException::unit("o_0", FI_EXC_PIECES_296, false, "FI_ABBR_EXC"),
        StaticWordException::unit("o_O", FI_EXC_PIECES_297, false, "FI_ABBR_EXC"),
        StaticWordException::unit("o_o", FI_EXC_PIECES_298, false, "FI_ABBR_EXC"),
        StaticWordException::unit("oik.", FI_EXC_PIECES_299, false, "FI_ABBR_EXC"),
        StaticWordException::unit("os.", FI_EXC_PIECES_300, false, "FI_ABBR_EXC"),
        StaticWordException::unit("p.", FI_EXC_PIECES_301, false, "FI_ABBR_EXC"),
        StaticWordException::unit("par.", FI_EXC_PIECES_302, false, "FI_ABBR_EXC"),
        StaticWordException::unit("per.", FI_EXC_PIECES_303, false, "FI_ABBR_EXC"),
        StaticWordException::unit("pj.", FI_EXC_PIECES_304, false, "FI_ABBR_EXC"),
        StaticWordException::unit("po.", FI_EXC_PIECES_305, false, "FI_ABBR_EXC"),
        StaticWordException::unit("prof.", FI_EXC_PIECES_306, false, "FI_ABBR_EXC"),
        StaticWordException::unit("puh.", FI_EXC_PIECES_307, false, "FI_ABBR_EXC"),
        StaticWordException::unit("puh.joht.", FI_EXC_PIECES_308, false, "FI_ABBR_EXC"),
        StaticWordException::unit("pvm.", FI_EXC_PIECES_309, false, "FI_ABBR_EXC"),
        StaticWordException::unit("q.", FI_EXC_PIECES_310, false, "FI_ABBR_EXC"),
        StaticWordException::unit("r.", FI_EXC_PIECES_311, false, "FI_ABBR_EXC"),
        StaticWordException::unit("rak.", FI_EXC_PIECES_312, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ry.", FI_EXC_PIECES_313, false, "FI_ABBR_EXC"),
        StaticWordException::unit("s.", FI_EXC_PIECES_314, false, "FI_ABBR_EXC"),
        StaticWordException::unit("siht.", FI_EXC_PIECES_315, false, "FI_ABBR_EXC"),
        StaticWordException::unit("siksei", FI_EXC_PIECES_316, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("sikseivat", FI_EXC_PIECES_317, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("sikseivät", FI_EXC_PIECES_318, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("siksemme", FI_EXC_PIECES_319, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("siksen", FI_EXC_PIECES_320, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("sikset", FI_EXC_PIECES_321, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("siksette", FI_EXC_PIECES_322, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("so.", FI_EXC_PIECES_323, false, "FI_ABBR_EXC"),
        StaticWordException::unit("srk.", FI_EXC_PIECES_324, false, "FI_ABBR_EXC"),
        StaticWordException::unit("synt.", FI_EXC_PIECES_325, false, "FI_ABBR_EXC"),
        StaticWordException::unit("t.", FI_EXC_PIECES_326, false, "FI_ABBR_EXC"),
        StaticWordException::unit("tark.", FI_EXC_PIECES_327, false, "FI_ABBR_EXC"),
        StaticWordException::unit("til.", FI_EXC_PIECES_328, false, "FI_ABBR_EXC"),
        StaticWordException::unit("tms.", FI_EXC_PIECES_329, false, "FI_ABBR_EXC"),
        StaticWordException::unit("toim.", FI_EXC_PIECES_330, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ts.", FI_EXC_PIECES_331, false, "FI_ABBR_EXC"),
        StaticWordException::unit("u.", FI_EXC_PIECES_332, false, "FI_ABBR_EXC"),
        StaticWordException::unit("v.", FI_EXC_PIECES_333, false, "FI_ABBR_EXC"),
        StaticWordException::unit("v.v", FI_EXC_PIECES_334, false, "FI_ABBR_EXC"),
        StaticWordException::unit("v_v", FI_EXC_PIECES_335, false, "FI_ABBR_EXC"),
        StaticWordException::unit("vaikkei", FI_EXC_PIECES_336, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit(
            "vaikkeivat",
            FI_EXC_PIECES_337,
            false,
            "FI_CONJ_CONTRACTION",
        ),
        StaticWordException::unit(
            "vaikkeivät",
            FI_EXC_PIECES_338,
            false,
            "FI_CONJ_CONTRACTION",
        ),
        StaticWordException::unit("vaikkemme", FI_EXC_PIECES_339, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("vaikken", FI_EXC_PIECES_340, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("vaikket", FI_EXC_PIECES_341, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("vaikkette", FI_EXC_PIECES_342, false, "FI_CONJ_CONTRACTION"),
        StaticWordException::unit("vas.", FI_EXC_PIECES_343, false, "FI_ABBR_EXC"),
        StaticWordException::unit("vast.", FI_EXC_PIECES_344, false, "FI_ABBR_EXC"),
        StaticWordException::unit("vm.", FI_EXC_PIECES_345, false, "FI_ABBR_EXC"),
        StaticWordException::unit("vrt.", FI_EXC_PIECES_346, false, "FI_ABBR_EXC"),
        StaticWordException::unit("w.", FI_EXC_PIECES_347, false, "FI_ABBR_EXC"),
        StaticWordException::unit("x.", FI_EXC_PIECES_348, false, "FI_ABBR_EXC"),
        StaticWordException::unit("xD", FI_EXC_PIECES_349, false, "FI_ABBR_EXC"),
        StaticWordException::unit("xDD", FI_EXC_PIECES_350, false, "FI_ABBR_EXC"),
        StaticWordException::unit("y.", FI_EXC_PIECES_351, false, "FI_ABBR_EXC"),
        StaticWordException::unit("yht.", FI_EXC_PIECES_352, false, "FI_ABBR_EXC"),
        StaticWordException::unit("yl.", FI_EXC_PIECES_353, false, "FI_ABBR_EXC"),
        StaticWordException::unit("yliopp.", FI_EXC_PIECES_354, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ym.", FI_EXC_PIECES_355, false, "FI_ABBR_EXC"),
        StaticWordException::unit("yms.", FI_EXC_PIECES_356, false, "FI_ABBR_EXC"),
        StaticWordException::unit("yo.", FI_EXC_PIECES_357, false, "FI_ABBR_EXC"),
        StaticWordException::unit("z.", FI_EXC_PIECES_358, false, "FI_ABBR_EXC"),
        StaticWordException::unit("¯\\(ツ)/¯", FI_EXC_PIECES_359, false, "FI_ABBR_EXC"),
        StaticWordException::unit("°C.", FI_EXC_PIECES_360, false, "FI_ABBR_EXC"),
        StaticWordException::unit("°F.", FI_EXC_PIECES_361, false, "FI_ABBR_EXC"),
        StaticWordException::unit("°K.", FI_EXC_PIECES_362, false, "FI_ABBR_EXC"),
        StaticWordException::unit("°c.", FI_EXC_PIECES_363, false, "FI_ABBR_EXC"),
        StaticWordException::unit("°f.", FI_EXC_PIECES_364, false, "FI_ABBR_EXC"),
        StaticWordException::unit("°k.", FI_EXC_PIECES_365, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ä.", FI_EXC_PIECES_366, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ö.", FI_EXC_PIECES_367, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ü.", FI_EXC_PIECES_368, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ಠ_ಠ", FI_EXC_PIECES_369, false, "FI_ABBR_EXC"),
        StaticWordException::unit("ಠ︵ಠ", FI_EXC_PIECES_370, false, "FI_ABBR_EXC"),
    ]
}
