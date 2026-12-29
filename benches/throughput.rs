//! Dependency-free throughput benchmark (`harness = false`) reporting Words Per Second (`WPS`)
//! and Documents Per Second (`DPS`) via `std::time::Instant`.

#![deny(unsafe_code)]

// DD:DQ-17 — Measure offline WPS and DPS throughput with std::time::Instant without external benchmark crates.
// DD:DQ-35 — Benchmark Thai newmm segmentation throughput when lang-th and bundled-dicts are active.
// DD:DQ-36 — Benchmark Chinese Jieba DagDp segmentation throughput when lang-zh and bundled-dicts are active.
// DD:DQ-43 — Benchmark Vietnamese BiMM compound segmentation throughput when lang-vi and bundled-dicts are active.
// DD:DQ-49 — Benchmark Indonesian Sastrawi ECS segmentation throughput when lang-id and bundled-dicts are active.
// DD:DQ-50 — Benchmark Tagalog clean-room affix segmentation throughput when lang-tl and bundled-dicts are active.
// DD:DQ-51 — Benchmark Persian Hazm RTL segmentation throughput when lang-fa and bundled-dicts are active.
// DD:DQ-52 — Benchmark Urdu RTL boundary-restoration throughput when lang-ur and bundled-dicts are active.
// DD:DQ-57 — Benchmark Hebrew clean-room RTL clitic segmentation throughput when lang-he and bundled-dicts are active.
// DD:DQ-58 — Benchmark Arabic Camel Morph 3-slot matrix RTL segmentation throughput when lang-ar and bundled-dicts are active.
// DD:DQ-63 — Benchmark Turkish Zemberek morphotactic segmentation throughput when lang-tr and bundled-dicts are active.
// DD:DQ-64 — Benchmark Finnish clean-room Kotus morphotactic segmentation throughput when lang-fi and bundled-dicts are active.
// DD:DQ-65 — Benchmark Hungarian clean-room Wiktionary morphotactic segmentation throughput when lang-hu and bundled-dicts are active.
// DD:DQ-70 — Benchmark Korean Open Korean Text fixed-point profile-DP morphological segmentation throughput when lang-ko and bundled-dicts are active.
// DD:DQ-77 — Benchmark Japanese JUMAN 7.0 + Sudachi hybrid lattice segmentation throughput when lang-ja and bundled-dicts are active.
// DD:DQ-79 — Complete full 39-language-group throughput benchmark workload coverage including Japanese ("ja").
// DD:DQ-93 — Benchmark Hindi ("hi") Devanagari rule-pack segmentation throughput when lang-hi is active.
// DD:DQ-97 — Benchmark Sanskrit ("sa") Devanagari reverse-sandhi segmentation throughput when lang-sa and bundled-dicts are active.
// DD:DQ-98 — Benchmark Tamil ("ta") Nannool reverse-punarchi segmentation throughput when lang-ta and bundled-dicts are active.
// DD:DQ-99 — Benchmark Malayalam ("ml") mlmorph front-coded agglutinative segmentation throughput when lang-ml and bundled-dicts are active.
// DD:DQ-105 — Benchmark Sindhi ("sd") dual-script RTL rule-pack segmentation throughput when lang-sd is active.
// DD:DQ-106 — Benchmark Santali ("sat") Ol Chiki and Manipuri ("mni") Meetei Mayek rule-pack segmentation throughput when lang-sat and lang-mni are active.
// DD:DQ-111 — Expand throughput benchmark suite to 25 profiles across all four archetypes and Indic script families by adding en, te, and kn.

use std::sync::Arc;
use std::time::Instant;

use morpheme_segmentation::{
    EditSegment, NormalizedView, RawMorphemeSpan, RawSegmenter, SegmentationGranularity,
    SegmenterDocTokenizer, SegmenterLimits,
};
use spacy_core::parts_of_speech::Pos;
use spacy_core::vocab::Vocab;
use spacy_infra::error::Result;
use spacy_language::tokenizer::DocTokenizer;

struct BenchNormalizingSegmenter;

impl RawSegmenter for BenchNormalizingSegmenter {
    fn lang_code(&self) -> &str {
        "xx"
    }

    fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        if !chunk
            .chars()
            .any(|c| matches!(c, '\u{064B}'..='\u{065F}' | '\u{200C}' | '\u{FF10}'..='\u{FF5A}'))
        {
            return Ok(NormalizedView::identity(chunk));
        }

        let mut norm = String::with_capacity(chunk.len());
        let mut edits = Vec::new();
        for (orig_start, ch) in chunk.char_indices() {
            let orig_end = orig_start + ch.len_utf8();
            let n_start = norm.len();
            if matches!(ch, '\u{064B}'..='\u{065F}') {
                edits.push(EditSegment::new(orig_start..orig_end, n_start..n_start));
            } else if ch == '\u{200C}' {
                norm.push(' ');
                edits.push(EditSegment::new(orig_start..orig_end, n_start..norm.len()));
            } else if ('\u{FF21}'..='\u{FF3A}').contains(&ch) {
                let folded = char::from_u32(u32::from(ch) - 0xFF21 + u32::from(b'A')).unwrap_or(ch);
                norm.push(folded);
                edits.push(EditSegment::new(orig_start..orig_end, n_start..norm.len()));
            } else {
                norm.push(ch);
                edits.push(EditSegment::new(orig_start..orig_end, n_start..norm.len()));
            }
        }
        NormalizedView::from_edits(chunk, norm, edits)
    }

    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        _granularity: SegmentationGranularity,
        _limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let s = view.as_str();
        let mut spans = Vec::new();
        let mut start: Option<usize> = None;
        for (idx, ch) in s.char_indices() {
            if ch.is_whitespace() {
                if let Some(st) = start.take() {
                    spans.push(
                        RawMorphemeSpan::new(view.project_to_original(st..idx)?, "WORD")
                            .with_upos(Pos::Noun),
                    );
                }
            } else if start.is_none() {
                start = Some(idx);
            }
        }
        if let Some(st) = start {
            spans.push(
                RawMorphemeSpan::new(view.project_to_original(st..s.len())?, "WORD")
                    .with_upos(Pos::Noun),
            );
        }
        Ok(spans)
    }
}

const SAMPLE_DOCS: &[&str] = &[
    "Pure safe Rust rule-based word and morpheme segmentation preserves exact UTF-8 byte offsets.",
    "السَّلَامُ عَلَيْكُمْ می\u{200C}روم به کتاب\u{200C}خانه 東京\u{3000}ＡＩテスト 한국어 형태소 파이프라인",
    "Lock-free immutable Arc double-array tries and integer lattice scorers ensure deterministic output.",
];

const WARMUP_ROUNDS: usize = 10;
const BENCH_ROUNDS: usize = 200;

fn main() {
    let vocab = Arc::new(Vocab::new());
    let tokenizer = SegmenterDocTokenizer::new(vocab, Arc::new(BenchNormalizingSegmenter));

    for _ in 0..WARMUP_ROUNDS {
        for &text in SAMPLE_DOCS {
            if let Ok(doc) = tokenizer.tokenize(text) {
                std::hint::black_box(doc.len());
            }
        }
    }

    let mut total_docs = 0usize;
    let mut total_words = 0usize;
    let started = Instant::now();

    for _ in 0..BENCH_ROUNDS {
        for &text in SAMPLE_DOCS {
            match tokenizer.tokenize(text) {
                Ok(doc) => {
                    total_docs += 1;
                    total_words += doc.len();
                }
                Err(err) => {
                    eprintln!("benchmark tokenization failed: {err}");
                    std::process::exit(1);
                }
            }
        }
    }

    let elapsed = started.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let dps = (total_docs as f64) / secs;
    let wps = (total_words as f64) / secs;

    println!(
        "morpheme_segmentation throughput [core-dummy]: docs={total_docs}, tokens={total_words}, elapsed_ms={:.2}, DPS={dps:.1}, WPS={wps:.1}",
        secs * 1000.0
    );

    #[cfg(feature = "lang-en")]
    bench_language_pipeline(
        "en-rule-pack",
        "en",
        &[
            "Apple Inc. is considering buying a U.K. startup for $1 billion on Jan. 15, 2026!",
            "Autonomous vehicles shift insurance liability toward manufacturers across 50 U.S. states.",
            "Dr. Smith wasn't expecting 1,024 high-throughput NLP pipelines to finish in 3.5 ms.",
        ],
    );

    #[cfg(all(feature = "lang-th", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "th-newmm",
        "th",
        &[
            "ฉันรักภาษาไทยเพราะฉันเป็นคนไทย และเครื่องมือสื่อสารมีหลายชนิดสำหรับประชาชน",
            "รถไฟฟ้ากรุงเทพมหานครBTSเชื่อมต่อสนามบินสุวรรณภูมิ รางวัลมูลค่า 1,234,567.89 บาท",
            "พิสูจน์ได้ค่ะว่าหอมรดกไทยสวยงาม เรือน้อยลอยอยู่ในแม่น้ำเจ้าพระยา",
        ],
    );

    #[cfg(all(feature = "lang-zh", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "zh-jieba-dp",
        "zh",
        &[
            "小明硕士毕业于中国科学院计算所，后在日本京都大学深造。",
            "B超检查和node.js开发100%完成，post请求成功，科学发展观推动经济社会持续健康发展。",
            "工信处女干事每月经过下属科室都亲口交代24口交换机等技术性器件的安装工作。",
        ],
    );

    #[cfg(all(feature = "lang-vi", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "vi-bimm",
        "vi",
        &[
            "Thành phố Hồ Chí Minh là trung tâm kinh tế, văn hóa và giáo dục lớn của Việt Nam.",
            "Sinh viên trường Đại học Quốc gia Hà Nội nghiên cứu xử lý ngôn ngữ tự nhiên và trí tuệ nhân tạo.",
            "Tốc độ truyền dữ liệu mạng 5G đạt 1.250,5 Mbps vào ngày 27/12/2026 tại https://vnu.edu.vn.",
        ],
    );

    #[cfg(all(feature = "lang-id", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "id-sastrawi",
        "id",
        &[
            "Perekonomian nasional mempengaruhi kesejahteraan masyarakat dan pembangunan pemberdayaan desa.",
            "Mereka membacakannya buku-buku perpustakaan sekolah pada 15 Jan. 2026 dengan harga Rp1.500.000.",
            "Prof. Dr. Budi Santoso, S.H., M.Kes. menyampaikan pendapatnya mengenai kinerja tim peneliti.",
        ],
    );

    #[cfg(all(feature = "lang-tl", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "tl-affix",
        "tl",
        &[
            "Tayo'y bumili ng prutas sa palengke habang naglilinis ang mga mag-aaral sa paaralan.",
            "Siya'y nag-aral nang mabuti kaya pinag-aralan at sinulatan ang kasaysayan araw-araw.",
            "Kailangan naming bayaran ang upa, linisin ang bakuran, at tulungan ang mga magsasaka.",
        ],
    );

    #[cfg(all(feature = "lang-fa", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "fa-hazm",
        "fa",
        &[
            "پژوهشگران دانشگاه تهران کتاب‌های علمی پدرم را بررسی می‌کنند و گزارش می‌نویسند.",
            "در سال ۱۴۰۵ ه.ش مجموع ۱۲کتاب و ۲۵مجله با تخفیف ۱۵.۵٪ در نمایشگاه فروخته شد.",
            "دانشجویان مقاله‌های پژوهشی خود را نوشتند و به نشانی info@daneshgah.ac.ir فرستادند.",
        ],
    );

    #[cfg(all(feature = "lang-ur", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "ur-boundary",
        "ur",
        &[
            "حکومت نے تعلیم کے بجٹ میں 20فیصد اضافہ کردیا اور منصوبہ جلد مکمل ہوگیا۔",
            "وہ کل لاہورمیں اپنے دوست سے ملنے جارہاہے اور اردوکا نیا ناول پڑھ رہاہے۔",
            "سائنسدانوں نے یونیورسٹی میں تحقیق اور مطالعہ کرکے بہترین نتائج پیش کیے۔",
        ],
    );

    #[cfg(all(feature = "lang-he", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "he-cleanroom",
        "he",
        &[
            "סין מקימה קרן של 440 מיליון דולר להשקעה בישראל והחוקרים פרסמו מאמר באוניברסיטה.",
            "כשהמורה נכנס לכיתה, התלמידים פתחו את המחברות וקראו את הספר החדש בבית.",
            "החיילים בצה\"ל התאמנו בבסיס בדרום ורה\"מ הודיע על תוכנית לאומית חדשה.",
        ],
    );

    #[cfg(all(feature = "lang-ar", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "ar-camel",
        "ar",
        &[
            "نال الكاتب خالد توفيق جائزة الرواية العربية في معرض الشارقة الدولي للكتاب.",
            "كشفت دراسة حديثة أن الخيل تقرأ تعبيرات الوجه وتستطيع أن تتذكر مشاعر الناس وعواطفهم.",
            "سيسافر المهندسون بالقطار السريع لمسافة 14كم إلى المحطة المركزية عام 1445 .هـ.",
        ],
    );

    #[cfg(all(feature = "lang-tr", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "tr-zemberek",
        "tr",
        &[
            "Öğrenciler İstanbul'dan Ankara'ya giderek üniversite kütüphanesindeki kitapları dikkatle incelediler.",
            "1914'teki seferde A.B.D.'de ve AB ülkelerinde hava sıcaklığı -4'ten +6'ya yükseldi.",
            "Mühendisler yeni zeytinyağları üretim sürecini ve şehrin su kaynaklarını araştırıyor.",
        ],
    );

    #[cfg(all(feature = "lang-fi", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "fi-kotus",
        "fi",
        &[
            "Suomalaiset tutkijat päättivät etteivät he lähde ennen kuin VTT:ssa suoritetut mittaukset valmistuvat.",
            "Onko talokin jo valmis, vai käymmekö vielä kadulla olevassa pienessä kirjakaupassa?",
            "EU:n kokouksessa käsiteltiin 1700-luvulle sijoittuvaa taide-elokuvaa n:o 14:s.",
        ],
    );

    #[cfg(all(feature = "lang-hu", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "hu-wiktionary",
        "hu",
        &[
            "Tudod-e, hogy 2026-ban a diákok reggel busszal utaztak az egyetem új könyvtárába?",
            "A víz 100°C-ben forr, miközben a lovak a zöld bokrok mögül futottak ki a mezőre.",
            "A munkások puszta kézzel és piros almával érkeztek a Szabolcs-Szatmár-Bereg megyei házba.",
        ],
    );

    #[cfg(all(feature = "lang-ko", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "ko-okt",
        "ko",
        &[
            "서울 타워 근처에 살고 있는 연구원들이 한국어 자연어 처리 파이프라인을 검증했습니다.",
            "아름다운 강아지가 공원을 걸었다가 친구를 불러 즐겁게 노래를 불렀다.",
            "1998년 5월 28일 가격은 43,000원과 3억3천만원이며 정말 대박입니닼ㅋㅋㅋㅋ!",
        ],
    );

    #[cfg(all(feature = "lang-ja", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "ja-juman-sudachi",
        "ja",
        &[
            "東京タワーの近くに住んでいる研究員たちが選挙管理委員会の報告書を調査しました。",
            "二千二十六年四月に100万円を貯めて徳島(とくしま)に行く電車に乗った。",
            "吾輩は猫であるが昨日は寒かったし今日は暖かくて図書館は静かでした。",
        ],
    );

    #[cfg(feature = "lang-hi")]
    bench_language_pipeline(
        "hi-rule-pack",
        "hi",
        &[
            "डॉ. शर्मा और उ॰प्र॰ के १०० शोधकर्ता हिंदी-भाषी प्राकृतिक भाषा प्रसंस्करण प्रणाली का परीक्षण कर रहे हैं।",
            "एप्पल १ अरब डॉलर के लिए यू.के. स्टार्टअप खरीदने पर विचार कर रहा है॥",
            "राजेंद्र प्रसाद, भारत के पहले राष्ट्रपति, दो कार्यकाल के लिए कार्यालय रखने वाले एकमात्र व्यक्ति हैं।",
        ],
    );

    #[cfg(all(feature = "lang-sa", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "sa-vidyut-sandhi",
        "sa",
        &[
            "अभ्यावहति कल्याणं विविधं वाक् सुभाषिता । मनसि व्याकुले चक्षुः पश्यन्नपि न पश्यति ।",
            "यस्य बुद्धिर्बलं तस्य निर्बुद्धेस्तु कुतो बलम्? चेति कोऽहम् इति विचारयति ।",
            "परो अपि हितवान् बन्धुः बन्धुः अपि अहितः परः । अहितः देहजः व्याधिः हितम् आरण्यं औषधम् ॥",
        ],
    );

    #[cfg(all(feature = "lang-ta", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "ta-punarchi",
        "ta",
        &[
            "திரு. குமார் மரத்தில் மலையும் பார்த்தார். குழந்தைகள் புத்தகங்களைப் படிக்கிறார்கள்.",
            "ஆப்பிள் நிறுவனம் யு.கே. தொடக்க நிறுவனத்தை ஒரு லட்சம் கோடிக்கு வாங்கப் பார்க்கிறது.",
            "மட்டக்களப்பில் பல இடங்களில் வீட்டுத் திட்டங்களுக்கு இன்று அடிக்கல் நாட்டல்.",
        ],
    );

    #[cfg(all(feature = "lang-ml", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "ml-mlmorph",
        "ml",
        &[
            "അനാവശ്യമായി കണ്ണിലും മൂക്കിലും വായിലും സ്പർശിക്കാതിരിക്കുക.",
            "കേരളത്തിലെ വിദ്യാലയത്തിൽ കുട്ടികൾക്ക് പുസ്തകങ്ങളും പഠനസഹായികളും ലഭിച്ചു.",
            "പതിനൊന്നുപേർ വീതമുള്ള രണ്ടു ടീമുകൾ കളിക്കുന്ന സംഘകായിക വിനോദമാണു ക്രിക്കറ്റ്.",
        ],
    );

    #[cfg(all(feature = "lang-te", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "te-sandhi",
        "te",
        &[
            "డా. రావు ఇంటిలో పుస్తకాలు చదివారు మరియు నీటిలో చేపలు ఈదుతున్నాయి.",
            "కంటికి నీరు మంచిది, చేతితో పని చేశారు, ఊరిలో పండుగ జరిగింది.",
            "అతనుకూడా పాఠశాలకు వచ్చాడు మరియు నదియే జీవనాధారం.",
        ],
    );

    #[cfg(all(feature = "lang-kn", feature = "bundled-dicts"))]
    bench_language_pipeline(
        "kn-sandhi-guesser",
        "kn",
        &[
            "ಆಪಲ್ ಒಂದು ಯು.ಕೆ. ಸ್ಟಾರ್ಟ್ಅಪ್ ಅನ್ನು ೧ ಶತಕೋಟಿ ಡಾಲರ್ಗಳಿಗೆ ಖರೀದಿಸಲು ನೋಡುತ್ತಿದೆ.",
            "ಸ್ವಾಯತ್ತ ಕಾರುಗಳು ವಿಮಾ ಹೊಣೆಗಾರಿಕೆಯನ್ನು ತಯಾರಕರ ಕಡೆಗೆ ಬದಲಾಯಿಸುತ್ತವೆ.",
            "ಕಾಲುದಾರಿ ವಿತರಣಾ ರೋಬೋಟ್\u{200C}ಗಳನ್ನು ನಿಷೇಧಿಸುವುದನ್ನು ಸ್ಯಾನ್ ಫ್ರಾನ್ಸಿಸ್ಕೊ ಪರಿಗಣಿಸುತ್ತದೆ.",
        ],
    );

    #[cfg(feature = "lang-sd")]
    bench_language_pipeline(
        "sd-dual-rtl",
        "sd",
        &[
            "ڊاڪٽر. سومرو ۽ پروفيسر. ميمڻ سنڌي ڪتاب ۽ اخبار اسڪول ۾ پڙهون ٿا۔",
            "ڪراچي-حيدرآباد رستو ١٦٠ ڪلوميٽر ڊگهو آهي ۽ ۲۰۲۶ ۾ هڪ هزار شاگردن امتحان ڏنو۔",
            "डॉ. आडवाणी ऐं श्री. लालवाणी सिन्धी स्कूल में १०० शागिर्दनि सां गड्डु ५ कि.मी. हलिया॥",
        ],
    );

    #[cfg(feature = "lang-sat")]
    bench_language_pipeline(
        "sat-ol-chiki",
        "sat",
        &[
            "ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ ᱟᱹᱰᱤ ᱱᱟᱯᱟᱭ ᱠᱟᱱᱟ᱾ ᱤᱧ ᱚᱲᱟᱜ ᱨᱮ ᱢᱮᱱᱟᱜᱼᱟ ᱟᱨ ᱟᱞᱮ ᱤᱛᱩᱱ ᱟᱥᱲᱟ ᱛᱮ ᱥᱮᱱᱚᱜ ᱠᱟᱱᱟ᱾",
            "᱒᱐᱒᱖ ᱥᱮᱨᱢᱟ ᱨᱮ ᱢᱤᱫ ᱦᱟᱡᱟᱨ ᱯᱟᱹᱴᱷᱩᱣᱟᱹ ᱠᱚ ᱚᱞ-ᱪᱤᱠᱤ ᱛᱮ ᱯᱚᱛᱚᱵ ᱠᱚ ᱯᱟᱲᱦᱟᱣᱮᱫ ᱠᱟᱱᱟ᱿",
            "ᱮᱴᱟᱜᱼᱤᱡ ᱟᱨ ᱱᱚᱜᱼᱚᱸᱭ ᱦᱚᱲ ᱴᱷᱮᱱ ᱑᱐+᱒᱐=᱓᱐ ᱞᱮᱠᱷᱟ ᱴᱷᱤᱠ ᱜᱮᱭᱟ᱾",
        ],
    );

    #[cfg(feature = "lang-mni")]
    bench_language_pipeline(
        "mni-meetei-mayek",
        "mni",
        &[
            "ꯃꯤꯇꯩꯂꯣꯟ ꯑꯁꯤ ꯑꯩꯈꯣꯏꯒꯤ ꯃꯃꯥꯂꯣꯟ ꯅꯤ꯫ ꯈ꯭ꯋꯥꯏ ꯗꯒꯤ ꯐꯖꯕꯥ ꯂꯩꯀꯣꯜ ꯑꯁꯤꯗ ꯂꯩ꯫",
            "꯲꯰꯲꯶ ꯇꯥ ꯆꯥ ꯑꯃꯁꯨꯡ ꯂꯤꯁꯤꯡ ꯃꯍꯩꯔꯣꯏ ꯏꯝꯐꯥꯜ-ꯀꯛꯆꯤꯡ ꯂꯝꯕꯤ ꯗꯥ ꯇꯤꯟꯈꯤ꯫",
            "ꯑꯗꯨꯕꯨ ꯅꯠꯇ꯭ꯔꯒ ꯃꯈꯣꯏ ꯅꯥ ꯀ\u{ABEC}ꯂ\u{ABED}ꯃ ꯑꯃꯁꯨꯡ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꫰ ঐখোই বাংলা ঙাংই।",
        ],
    );
}

#[cfg(any(
    feature = "lang-en",
    feature = "lang-hi",
    feature = "lang-sd",
    feature = "lang-sat",
    feature = "lang-mni",
    all(
        feature = "bundled-dicts",
        any(
            feature = "lang-th",
            feature = "lang-zh",
            feature = "lang-vi",
            feature = "lang-id",
            feature = "lang-tl",
            feature = "lang-fa",
            feature = "lang-ur",
            feature = "lang-he",
            feature = "lang-ar",
            feature = "lang-tr",
            feature = "lang-fi",
            feature = "lang-hu",
            feature = "lang-sa",
            feature = "lang-ta",
            feature = "lang-ml",
            feature = "lang-te",
            feature = "lang-kn",
            feature = "lang-ko",
            feature = "lang-ja"
        )
    )
))]
fn bench_language_pipeline(label: &str, lang: &str, samples: &[&str]) {
    let nlp = match morpheme_segmentation::blank(lang) {
        Ok(pipeline) => pipeline,
        Err(err) => {
            eprintln!("benchmark setup failed for '{lang}': {err}");
            std::process::exit(1);
        }
    };

    for _ in 0..WARMUP_ROUNDS {
        for &text in samples {
            if let Ok(doc) = nlp.call(text) {
                std::hint::black_box(doc.len());
            }
        }
    }

    let mut total_docs = 0usize;
    let mut total_tokens = 0usize;
    let started = Instant::now();

    for _ in 0..BENCH_ROUNDS {
        for &text in samples {
            match nlp.call(text) {
                Ok(doc) => {
                    total_docs += 1;
                    total_tokens += doc.len();
                }
                Err(err) => {
                    eprintln!("benchmark execution failed for '{lang}': {err}");
                    std::process::exit(1);
                }
            }
        }
    }

    let secs = started.elapsed().as_secs_f64().max(1e-9);
    let dps = (total_docs as f64) / secs;
    let wps = (total_tokens as f64) / secs;
    println!(
        "morpheme_segmentation throughput [{label}]: docs={total_docs}, tokens={total_tokens}, elapsed_ms={:.2}, DPS={dps:.1}, WPS={wps:.1}",
        secs * 1000.0
    );
}
