//! Static Persian (`fa`) stop words, `LIKE_NUM` tables, character normalizer data, and exceptions.

// DD:DQ-51 — Bind Hazm monotonic RTL character tables and spaCy v3.8.21 Persian lexical attributes.

use crate::engines::affix_fst::{MorphemeRole, StaticExceptionPiece, StaticWordException};

/// Canonical Persian (`fa`) stop-word list adapted from `spacy/lang/fa/stop_words.py`.
pub static FA_STOP_WORDS: &[&str] = &[
    "آخرین",
    "آقای",
    "آمد",
    "آمده",
    "آمده\u{200C}است",
    "آن",
    "آنان",
    "آنجا",
    "آنها",
    "آنچه",
    "آنکه",
    "آورد",
    "آوری",
    "آیا",
    "ابتدا",
    "اثر",
    "اجرا",
    "اخیر",
    "از",
    "است",
    "اش",
    "اغلب",
    "افراد",
    "افرادی",
    "افزود",
    "البته",
    "اما",
    "امر",
    "امکان",
    "اند",
    "او",
    "اول",
    "اولین",
    "اکنون",
    "اگر",
    "ایشان",
    "این",
    "اینجا",
    "اینکه",
    "با",
    "بار",
    "باره",
    "باز",
    "باشد",
    "باشند",
    "باعث",
    "بالا",
    "باید",
    "بخش",
    "بخشی",
    "بدون",
    "بر",
    "برابر",
    "براساس",
    "برای",
    "برخی",
    "برداری",
    "بروز",
    "بزرگ",
    "بسیار",
    "بسیاری",
    "بعد",
    "بعضی",
    "بلکه",
    "بنابراین",
    "بندی",
    "به",
    "بهتر",
    "بهترین",
    "بود",
    "بودن",
    "بودند",
    "بوده",
    "بوده\u{200C}است",
    "بی",
    "بیان",
    "بیرون",
    "بیش",
    "بیشتر",
    "بیشتری",
    "بین",
    "تا",
    "تاکنون",
    "تبدیل",
    "تحت",
    "ترتیب",
    "تعداد",
    "تعیین",
    "تغییر",
    "تمام",
    "تمامی",
    "تنها",
    "تهیه",
    "تو",
    "جا",
    "جاری",
    "جای",
    "جایی",
    "جدی",
    "جدید",
    "جریان",
    "جز",
    "جمع",
    "جمعی",
    "حال",
    "حالا",
    "حالی",
    "حتی",
    "حد",
    "حداقل",
    "حدود",
    "حل",
    "خاص",
    "خاطرنشان",
    "خصوص",
    "خطر",
    "خواهد\u{200C}بود",
    "خواهد\u{200C}شد",
    "خواهد\u{200C}کرد",
    "خوب",
    "خوبی",
    "خود",
    "خودش",
    "خویش",
    "خیلی",
    "داد",
    "دادن",
    "دادند",
    "داده",
    "داده\u{200C}است",
    "دار",
    "دارای",
    "دارد",
    "دارند",
    "داریم",
    "داشت",
    "داشتن",
    "داشتند",
    "داشته",
    "داشته\u{200C}است",
    "داشته\u{200C}باشد",
    "داشته\u{200C}باشند",
    "دانست",
    "در",
    "درباره",
    "درون",
    "دسته",
    "دهد",
    "دهند",
    "دهه",
    "دو",
    "دوباره",
    "دور",
    "دوم",
    "دچار",
    "دیگر",
    "دیگران",
    "دیگری",
    "را",
    "راه",
    "رسید",
    "رسیدن",
    "رشد",
    "رفت",
    "رو",
    "روبه",
    "روش",
    "روند",
    "روی",
    "ریزی",
    "زاده",
    "زیاد",
    "زیادی",
    "زیر",
    "زیرا",
    "ساز",
    "سازی",
    "ساله",
    "سالهای",
    "سال\u{200C}های",
    "سایر",
    "سبب",
    "سراسر",
    "سعی",
    "سمت",
    "سه",
    "سهم",
    "سوم",
    "سوی",
    "سپس",
    "سی",
    "شامل",
    "شان",
    "شاید",
    "شخصی",
    "شد",
    "شدن",
    "شدند",
    "شده",
    "شده\u{200C}است",
    "شده\u{200C}اند",
    "شده\u{200C}بود",
    "شروع",
    "شش",
    "شما",
    "شمار",
    "شود",
    "شوند",
    "صرف",
    "ضمن",
    "طبق",
    "طرف",
    "طور",
    "طول",
    "طی",
    "ع",
    "عالی",
    "عدم",
    "علاوه",
    "علت",
    "علیه",
    "عهده",
    "عین",
    "غیر",
    "فرد",
    "فردی",
    "فقط",
    "فوق",
    "فکر",
    "قابل",
    "قبل",
    "لازم",
    "لحاظ",
    "لذا",
    "ما",
    "مانند",
    "متاسفانه",
    "متر",
    "متفاوت",
    "مثل",
    "محسوب",
    "مدت",
    "مربوط",
    "مشخص",
    "ممکن",
    "من",
    "مناسب",
    "منظور",
    "مهم",
    "مواجه",
    "موجب",
    "مورد",
    "می",
    "میان",
    "می\u{200C}آید",
    "می\u{200C}باشد",
    "می\u{200C}توان",
    "می\u{200C}تواند",
    "می\u{200C}توانند",
    "می\u{200C}دهد",
    "می\u{200C}دهند",
    "می\u{200C}رسد",
    "می\u{200C}رود",
    "می\u{200C}شد",
    "می\u{200C}شود",
    "می\u{200C}شوند",
    "می\u{200C}کرد",
    "می\u{200C}کردند",
    "می\u{200C}کند",
    "می\u{200C}کنم",
    "می\u{200C}کنند",
    "می\u{200C}کنیم",
    "می\u{200C}گوید",
    "می\u{200C}گویند",
    "می\u{200C}گیرد",
    "می\u{200C}یابد",
    "ناشی",
    "نباید",
    "نبود",
    "نحوه",
    "نخست",
    "نخستین",
    "ندارد",
    "ندارند",
    "نزدیک",
    "نسبت",
    "نشست",
    "نظر",
    "نظیر",
    "نمی\u{200C}شود",
    "نه",
    "نوع",
    "نوعی",
    "نیاز",
    "نیز",
    "نیست",
    "نیستند",
    "نیمه",
    "هایی",
    "هر",
    "هستند",
    "هستیم",
    "هم",
    "همان",
    "همه",
    "همواره",
    "همچنان",
    "همچنین",
    "همچون",
    "همیشه",
    "همین",
    "هنوز",
    "هنگام",
    "هیچ",
    "و",
    "وارد",
    "وجود",
    "وقتی",
    "ولی",
    "وگو",
    "وی",
    "ویژه",
    "پخش",
    "پر",
    "پس",
    "پشت",
    "پنج",
    "پی",
    "پیدا",
    "پیش",
    "چرا",
    "چند",
    "چنین",
    "چه",
    "چهار",
    "چهارم",
    "چون",
    "چگونه",
    "چیز",
    "چیزی",
    "کافی",
    "کامل",
    "کاملا",
    "کدام",
    "کرد",
    "کردم",
    "کردن",
    "کردند",
    "کرده",
    "کرده\u{200C}است",
    "کرده\u{200C}اند",
    "کرده\u{200C}بود",
    "کسانی",
    "کسی",
    "کل",
    "کلی",
    "کم",
    "کمی",
    "کنار",
    "کند",
    "کنم",
    "کنند",
    "کننده",
    "کنندگان",
    "کنید",
    "کنیم",
    "که",
    "کوچک",
    "گاه",
    "گذاری",
    "گردد",
    "گرفت",
    "گرفته",
    "گرفته\u{200C}است",
    "گروهی",
    "گفت",
    "گفته",
    "گونه",
    "گیرد",
    "گیری",
    "یا",
    "یابد",
    "یافت",
    "یافته",
    "یافته\u{200C}است",
    "یعنی",
    "یک",
    "یکدیگر",
    "یکی",
];

const FA_NUM_WORDS: &[&str] = &[
    "بیست",
    "بیلیارد",
    "بیلیون",
    "تریلیارد",
    "تریلیون",
    "ده",
    "دو",
    "دوازده",
    "دویست",
    "سه",
    "سی",
    "سیزده",
    "سیصد",
    "شانزده",
    "شش",
    "ششصد",
    "شصت",
    "شونزده",
    "شیش",
    "شیشصد",
    "صد",
    "صفر",
    "میلیارد",
    "میلیون",
    "نه",
    "نهصد",
    "نود",
    "نوزده",
    "هجده",
    "هزار",
    "هشت",
    "هشتاد",
    "هشتصد",
    "هفت",
    "هفتاد",
    "هفتصد",
    "هفده",
    "هفصد",
    "هیجده",
    "پانزده",
    "پانصد",
    "پنج",
    "پنجاه",
    "پونزده",
    "پونصد",
    "چهار",
    "چهارده",
    "چهارصد",
    "چهل",
    "کادریلیارد",
    "کوادریلیون",
    "کوینتیلیون",
    "یازده",
    "یک",
    "یکصد",
    "یک\u{200C}صد",
];

const FA_ORDINAL_WORDS: &[&str] = &[
    "اول",
    "اولین",
    "بیستم",
    "بیستمین",
    "بیست\u{200C}ام",
    "بیست\u{200C}امین",
    "بیلیاردم",
    "بیلیاردمین",
    "بیلیارد\u{200C}ام",
    "بیلیارد\u{200C}امین",
    "بیلیونم",
    "بیلیونمین",
    "بیلیون\u{200C}ام",
    "بیلیون\u{200C}امین",
    "تریلیاردم",
    "تریلیاردمین",
    "تریلیارد\u{200C}ام",
    "تریلیارد\u{200C}امین",
    "تریلیونم",
    "تریلیونمین",
    "تریلیون\u{200C}ام",
    "تریلیون\u{200C}امین",
    "دهم",
    "دهمین",
    "ده\u{200C}ام",
    "ده\u{200C}امین",
    "دوازدهم",
    "دوازدهمین",
    "دوازده\u{200C}ام",
    "دوازده\u{200C}امین",
    "دوم",
    "دومین",
    "دویستم",
    "دویستمین",
    "دویست\u{200C}ام",
    "دویست\u{200C}امین",
    "دو\u{200C}ام",
    "دو\u{200C}امین",
    "سهم",
    "سهمین",
    "سه\u{200C}ام",
    "سه\u{200C}امین",
    "سوم",
    "سومین",
    "سیزدهم",
    "سیزدهمین",
    "سیزده\u{200C}ام",
    "سیزده\u{200C}امین",
    "سیصدم",
    "سیصدمین",
    "سیصد\u{200C}ام",
    "سیصد\u{200C}امین",
    "سیم",
    "سیمین",
    "سی\u{200C}ام",
    "سی\u{200C}امین",
    "شانزدهم",
    "شانزدهمین",
    "شانزده\u{200C}ام",
    "شانزده\u{200C}امین",
    "ششصدم",
    "ششصدمین",
    "ششصد\u{200C}ام",
    "ششصد\u{200C}امین",
    "ششم",
    "ششمین",
    "شش\u{200C}ام",
    "شش\u{200C}امین",
    "شصتم",
    "شصتمین",
    "شصت\u{200C}ام",
    "شصت\u{200C}امین",
    "شونزدهم",
    "شونزدهمین",
    "شونزده\u{200C}ام",
    "شونزده\u{200C}امین",
    "شیشصدم",
    "شیشصدمین",
    "شیشصد\u{200C}ام",
    "شیشصد\u{200C}امین",
    "شیشم",
    "شیشمین",
    "شیش\u{200C}ام",
    "شیش\u{200C}امین",
    "صدم",
    "صدمین",
    "صد\u{200C}ام",
    "صد\u{200C}امین",
    "صفرم",
    "صفرمین",
    "صفر\u{200C}ام",
    "صفر\u{200C}امین",
    "میلیاردم",
    "میلیاردمین",
    "میلیارد\u{200C}ام",
    "میلیارد\u{200C}امین",
    "میلیونم",
    "میلیونمین",
    "میلیون\u{200C}ام",
    "میلیون\u{200C}امین",
    "نهصدم",
    "نهصدمین",
    "نهصد\u{200C}ام",
    "نهصد\u{200C}امین",
    "نهم",
    "نهمین",
    "نه\u{200C}ام",
    "نه\u{200C}امین",
    "نودم",
    "نودمین",
    "نود\u{200C}ام",
    "نود\u{200C}امین",
    "نوزدهم",
    "نوزدهمین",
    "نوزده\u{200C}ام",
    "نوزده\u{200C}امین",
    "هجدهم",
    "هجدهمین",
    "هجده\u{200C}ام",
    "هجده\u{200C}امین",
    "هزارم",
    "هزارمین",
    "هزار\u{200C}ام",
    "هزار\u{200C}امین",
    "هشتادم",
    "هشتادمین",
    "هشتاد\u{200C}ام",
    "هشتاد\u{200C}امین",
    "هشتصدم",
    "هشتصدمین",
    "هشتصد\u{200C}ام",
    "هشتصد\u{200C}امین",
    "هشتم",
    "هشتمین",
    "هشت\u{200C}ام",
    "هشت\u{200C}امین",
    "هفتادم",
    "هفتادمین",
    "هفتاد\u{200C}ام",
    "هفتاد\u{200C}امین",
    "هفتصدم",
    "هفتصدمین",
    "هفتصد\u{200C}ام",
    "هفتصد\u{200C}امین",
    "هفتم",
    "هفتمین",
    "هفت\u{200C}ام",
    "هفت\u{200C}امین",
    "هفدهم",
    "هفدهمین",
    "هفده\u{200C}ام",
    "هفده\u{200C}امین",
    "هفصدم",
    "هفصدمین",
    "هفصد\u{200C}ام",
    "هفصد\u{200C}امین",
    "هیجدهم",
    "هیجدهمین",
    "هیجده\u{200C}ام",
    "هیجده\u{200C}امین",
    "پانزدهم",
    "پانزدهمین",
    "پانزده\u{200C}ام",
    "پانزده\u{200C}امین",
    "پانصدم",
    "پانصدمین",
    "پانصد\u{200C}ام",
    "پانصد\u{200C}امین",
    "پنجاهم",
    "پنجاهمین",
    "پنجاه\u{200C}ام",
    "پنجاه\u{200C}امین",
    "پنجم",
    "پنجمین",
    "پنج\u{200C}ام",
    "پنج\u{200C}امین",
    "پونزدهم",
    "پونزدهمین",
    "پونزده\u{200C}ام",
    "پونزده\u{200C}امین",
    "پونصدم",
    "پونصدمین",
    "پونصد\u{200C}ام",
    "پونصد\u{200C}امین",
    "چهاردهم",
    "چهاردهمین",
    "چهارده\u{200C}ام",
    "چهارده\u{200C}امین",
    "چهارصدم",
    "چهارصدمین",
    "چهارصد\u{200C}ام",
    "چهارصد\u{200C}امین",
    "چهارم",
    "چهارمین",
    "چهار\u{200C}ام",
    "چهار\u{200C}امین",
    "چهلم",
    "چهلمین",
    "چهل\u{200C}ام",
    "چهل\u{200C}امین",
    "کادریلیاردم",
    "کادریلیاردمین",
    "کادریلیارد\u{200C}ام",
    "کادریلیارد\u{200C}امین",
    "کوادریلیونم",
    "کوادریلیونمین",
    "کوادریلیون\u{200C}ام",
    "کوادریلیون\u{200C}امین",
    "کوینتیلیونم",
    "کوینتیلیونمین",
    "کوینتیلیون\u{200C}ام",
    "کوینتیلیون\u{200C}امین",
    "یازدهم",
    "یازدهمین",
    "یازده\u{200C}ام",
    "یازده\u{200C}امین",
    "یکصدم",
    "یکصدمین",
    "یکصد\u{200C}ام",
    "یکصد\u{200C}امین",
    "یکم",
    "یکمین",
    "یک\u{200C}ام",
    "یک\u{200C}امین",
    "یک\u{200C}صدم",
    "یک\u{200C}صدمین",
    "یک\u{200C}صد\u{200C}ام",
    "یک\u{200C}صد\u{200C}امین",
];

pub(crate) static FA_CHAR_DELETIONS: &[char] = &[
    '\u{0605}', '\u{0610}', '\u{0611}', '\u{0612}', '\u{0613}', '\u{0614}', '\u{0615}', '\u{0616}',
    '\u{0618}', '\u{0619}', '\u{061A}', '\u{061E}', '\u{0640}', '\u{064B}', '\u{064C}', '\u{064D}',
    '\u{064E}', '\u{064F}', '\u{0650}', '\u{0651}', '\u{0652}', '\u{0653}', '\u{0654}', '\u{0655}',
    '\u{0656}', '\u{0657}', '\u{0658}', '\u{0659}', '\u{065A}', '\u{065B}', '\u{065C}', '\u{065D}',
    '\u{065E}', '\u{065F}', '\u{0670}', '\u{06D4}', '\u{06D6}', '\u{06D7}', '\u{06D8}', '\u{06D9}',
    '\u{06DA}', '\u{06DB}', '\u{06DC}', '\u{06DD}', '\u{06DE}', '\u{06DF}', '\u{06E0}', '\u{06E1}',
    '\u{06E2}', '\u{06E3}', '\u{06E4}', '\u{06E5}', '\u{06E6}', '\u{06E7}', '\u{06E8}', '\u{06E9}',
    '\u{06EA}', '\u{06EB}', '\u{06EC}', '\u{06ED}', '\u{06FD}', '\u{06FE}', '\u{08AD}', '\u{08D4}',
    '\u{08D5}', '\u{08D6}', '\u{08D7}', '\u{08D8}', '\u{08D9}', '\u{08DA}', '\u{08DB}', '\u{08DC}',
    '\u{08DD}', '\u{08DE}', '\u{08DF}', '\u{08E0}', '\u{08E1}', '\u{08E2}', '\u{08E3}', '\u{08E4}',
    '\u{08E5}', '\u{08E6}', '\u{08E7}', '\u{08E8}', '\u{08E9}', '\u{08EA}', '\u{08EB}', '\u{08EC}',
    '\u{08ED}', '\u{08EE}', '\u{08EF}', '\u{08F0}', '\u{08F1}', '\u{08F2}', '\u{08F3}', '\u{08F4}',
    '\u{08F5}', '\u{08F6}', '\u{08F7}', '\u{08F8}', '\u{08F9}', '\u{08FA}', '\u{08FB}', '\u{08FC}',
    '\u{08FD}', '\u{08FE}', '\u{08FF}', '\u{FBB2}', '\u{FBB3}', '\u{FBB4}', '\u{FBB5}', '\u{FBB6}',
    '\u{FBB7}', '\u{FBB8}', '\u{FBB9}', '\u{FBBA}', '\u{FBBB}', '\u{FBBC}', '\u{FBBD}', '\u{FBBE}',
    '\u{FBBF}', '\u{FBC0}', '\u{FBC1}', '\u{FC5E}', '\u{FC5F}', '\u{FC60}', '\u{FC61}', '\u{FC62}',
    '\u{FC63}', '\u{FCF2}', '\u{FCF3}', '\u{FCF4}', '\u{FD3E}', '\u{FD3F}', '\u{FDFA}', '\u{FDFB}',
    '\u{FE70}', '\u{FE71}', '\u{FE72}', '\u{FE76}', '\u{FE77}', '\u{FE78}', '\u{FE79}', '\u{FE7A}',
    '\u{FE7B}', '\u{FE7C}', '\u{FE7D}', '\u{FE7E}', '\u{FE7F}',
];

pub(crate) static FA_CHAR_REPLACEMENTS: &[(char, &str)] = &[
    ('\u{00A0}', " "),
    ('\u{0620}', "ی"),
    ('\u{063B}', "ک"),
    ('\u{063D}', "ی"),
    ('\u{063E}', "ی"),
    ('\u{063F}', "ی"),
    ('\u{0643}', "ک"),
    ('\u{0649}', "ی"),
    ('\u{064A}', "ی"),
    ('\u{066E}', "ب"),
    ('\u{066F}', "ق"),
    ('\u{0675}', "ا"),
    ('\u{0676}', "و"),
    ('\u{0677}', "و"),
    ('\u{0678}', "ی"),
    ('\u{0679}', "ت"),
    ('\u{067A}', "ت"),
    ('\u{067B}', "ب"),
    ('\u{067C}', "ت"),
    ('\u{067D}', "ت"),
    ('\u{067F}', "ت"),
    ('\u{0680}', "ب"),
    ('\u{0681}', "ح"),
    ('\u{0682}', "ح"),
    ('\u{0685}', "ح"),
    ('\u{0687}', "چ"),
    ('\u{0688}', "د"),
    ('\u{0689}', "د"),
    ('\u{068A}', "د"),
    ('\u{068B}', "د"),
    ('\u{068C}', "د"),
    ('\u{068D}', "د"),
    ('\u{068E}', "د"),
    ('\u{068F}', "د"),
    ('\u{0690}', "د"),
    ('\u{0691}', "ر"),
    ('\u{0692}', "ر"),
    ('\u{0693}', "ر"),
    ('\u{0694}', "ر"),
    ('\u{0695}', "ر"),
    ('\u{0696}', "ر"),
    ('\u{0697}', "ر"),
    ('\u{0699}', "ر"),
    ('\u{069A}', "س"),
    ('\u{069B}', "س"),
    ('\u{069C}', "س"),
    ('\u{069D}', "ص"),
    ('\u{069E}', "ص"),
    ('\u{069F}', "ط"),
    ('\u{06A0}', "ع"),
    ('\u{06A1}', "ف"),
    ('\u{06A2}', "ف"),
    ('\u{06A3}', "ف"),
    ('\u{06A4}', "ف"),
    ('\u{06A5}', "ف"),
    ('\u{06A6}', "ف"),
    ('\u{06A7}', "ق"),
    ('\u{06A8}', "ق"),
    ('\u{06AA}', "ک"),
    ('\u{06AB}', "ک"),
    ('\u{06AC}', "ک"),
    ('\u{06AD}', "ک"),
    ('\u{06AE}', "ک"),
    ('\u{06B0}', "گ"),
    ('\u{06B1}', "گ"),
    ('\u{06B2}', "گ"),
    ('\u{06B3}', "گ"),
    ('\u{06B4}', "گ"),
    ('\u{06B5}', "ل"),
    ('\u{06B6}', "ل"),
    ('\u{06B7}', "ل"),
    ('\u{06B8}', "ل"),
    ('\u{06B9}', "ن"),
    ('\u{06BA}', "ن"),
    ('\u{06BB}', "ن"),
    ('\u{06BC}', "ن"),
    ('\u{06BD}', "ن"),
    ('\u{06BE}', "ه"),
    ('\u{06BF}', "چ"),
    ('\u{06C1}', "ه"),
    ('\u{06C2}', "ه"),
    ('\u{06C3}', "ه"),
    ('\u{06C4}', "و"),
    ('\u{06C5}', "و"),
    ('\u{06C6}', "و"),
    ('\u{06C7}', "و"),
    ('\u{06C8}', "و"),
    ('\u{06C9}', "و"),
    ('\u{06CA}', "و"),
    ('\u{06CB}', "و"),
    ('\u{06CD}', "ی"),
    ('\u{06CE}', "ی"),
    ('\u{06CF}', "و"),
    ('\u{06D0}', "ی"),
    ('\u{06D1}', "ی"),
    ('\u{06D2}', "ی"),
    ('\u{06D3}', "ی"),
    ('\u{06D5}', "ه"),
    ('\u{06EE}', "د"),
    ('\u{06EF}', "ر"),
    ('\u{06FA}', "ش"),
    ('\u{06FB}', "ض"),
    ('\u{06FC}', "غ"),
    ('\u{06FF}', "ه"),
    ('\u{0750}', "ب"),
    ('\u{0751}', "ب"),
    ('\u{0752}', "ب"),
    ('\u{0753}', "ب"),
    ('\u{0754}', "ب"),
    ('\u{0755}', "ب"),
    ('\u{0756}', "ب"),
    ('\u{0757}', "ح"),
    ('\u{0758}', "ح"),
    ('\u{0759}', "د"),
    ('\u{075A}', "د"),
    ('\u{075B}', "ر"),
    ('\u{075C}', "س"),
    ('\u{075D}', "ع"),
    ('\u{075E}', "ع"),
    ('\u{075F}', "ع"),
    ('\u{0760}', "ف"),
    ('\u{0761}', "ف"),
    ('\u{0762}', "ک"),
    ('\u{0763}', "ک"),
    ('\u{0764}', "ک"),
    ('\u{0765}', "م"),
    ('\u{0766}', "م"),
    ('\u{0767}', "ن"),
    ('\u{0768}', "ن"),
    ('\u{0769}', "ن"),
    ('\u{076A}', "ل"),
    ('\u{076B}', "ر"),
    ('\u{076C}', "ر"),
    ('\u{076D}', "س"),
    ('\u{076E}', "ح"),
    ('\u{076F}', "ح"),
    ('\u{0770}', "س"),
    ('\u{0771}', "ر"),
    ('\u{0772}', "ح"),
    ('\u{0773}', "ا"),
    ('\u{0774}', "ا"),
    ('\u{0775}', "ی"),
    ('\u{0776}', "ی"),
    ('\u{0777}', "ی"),
    ('\u{0778}', "و"),
    ('\u{0779}', "و"),
    ('\u{077A}', "ی"),
    ('\u{077B}', "ی"),
    ('\u{077C}', "ح"),
    ('\u{077D}', "س"),
    ('\u{077E}', "س"),
    ('\u{077F}', "ک"),
    ('\u{08A0}', "ب"),
    ('\u{08A1}', "ب"),
    ('\u{08A2}', "ج"),
    ('\u{08A3}', "ط"),
    ('\u{08A4}', "ف"),
    ('\u{08A5}', "ق"),
    ('\u{08A6}', "ل"),
    ('\u{08A7}', "م"),
    ('\u{08A8}', "ی"),
    ('\u{08A9}', "ی"),
    ('\u{08AA}', "ر"),
    ('\u{08AB}', "و"),
    ('\u{08AC}', "ی"),
    ('\u{08AE}', "د"),
    ('\u{08AF}', "ص"),
    ('\u{08B0}', "گ"),
    ('\u{08B1}', "و"),
    ('\u{08B2}', "ز"),
    ('\u{08B3}', "ع"),
    ('\u{08B4}', "ک"),
    ('\u{08B6}', "ب"),
    ('\u{08B7}', "پ"),
    ('\u{08B8}', "ت"),
    ('\u{08B9}', "ر"),
    ('\u{08BA}', "ی"),
    ('\u{08BB}', "ف"),
    ('\u{08BC}', "ق"),
    ('\u{08BD}', "ن"),
    ('\u{201C}', "\""),
    ('\u{201D}', "\""),
    ('\u{FB50}', "ا"),
    ('\u{FB51}', "ا"),
    ('\u{FB52}', "ب"),
    ('\u{FB53}', "ب"),
    ('\u{FB54}', "ب"),
    ('\u{FB55}', "ب"),
    ('\u{FB56}', "پ"),
    ('\u{FB57}', "پ"),
    ('\u{FB58}', "پ"),
    ('\u{FB59}', "پ"),
    ('\u{FB5A}', "ب"),
    ('\u{FB5B}', "ب"),
    ('\u{FB5C}', "ب"),
    ('\u{FB5D}', "ب"),
    ('\u{FB5E}', "ت"),
    ('\u{FB5F}', "ت"),
    ('\u{FB60}', "ت"),
    ('\u{FB61}', "ت"),
    ('\u{FB62}', "ت"),
    ('\u{FB63}', "ت"),
    ('\u{FB64}', "ت"),
    ('\u{FB65}', "ت"),
    ('\u{FB66}', "ت"),
    ('\u{FB67}', "ت"),
    ('\u{FB68}', "ت"),
    ('\u{FB69}', "ت"),
    ('\u{FB6E}', "ف"),
    ('\u{FB6F}', "ف"),
    ('\u{FB70}', "ف"),
    ('\u{FB71}', "ف"),
    ('\u{FB72}', "ح"),
    ('\u{FB73}', "ح"),
    ('\u{FB74}', "ح"),
    ('\u{FB75}', "ح"),
    ('\u{FB76}', "ح"),
    ('\u{FB77}', "ح"),
    ('\u{FB78}', "ح"),
    ('\u{FB79}', "ح"),
    ('\u{FB7A}', "چ"),
    ('\u{FB7B}', "چ"),
    ('\u{FB7C}', "چ"),
    ('\u{FB7D}', "چ"),
    ('\u{FB7E}', "چ"),
    ('\u{FB7F}', "چ"),
    ('\u{FB80}', "چ"),
    ('\u{FB81}', "چ"),
    ('\u{FB82}', "د"),
    ('\u{FB83}', "د"),
    ('\u{FB84}', "د"),
    ('\u{FB85}', "د"),
    ('\u{FB86}', "د"),
    ('\u{FB87}', "د"),
    ('\u{FB88}', "د"),
    ('\u{FB89}', "د"),
    ('\u{FB8A}', "ژ"),
    ('\u{FB8B}', "ژ"),
    ('\u{FB8C}', "ر"),
    ('\u{FB8D}', "ر"),
    ('\u{FB8E}', "ک"),
    ('\u{FB8F}', "ک"),
    ('\u{FB90}', "ک"),
    ('\u{FB91}', "ک"),
    ('\u{FB92}', "گ"),
    ('\u{FB93}', "گ"),
    ('\u{FB94}', "گ"),
    ('\u{FB95}', "گ"),
    ('\u{FB96}', "گ"),
    ('\u{FB97}', "گ"),
    ('\u{FB98}', "گ"),
    ('\u{FB99}', "گ"),
    ('\u{FB9A}', "گ"),
    ('\u{FB9B}', "گ"),
    ('\u{FB9C}', "گ"),
    ('\u{FB9D}', "گ"),
    ('\u{FB9E}', "ن"),
    ('\u{FB9F}', "ن"),
    ('\u{FBA0}', "ن"),
    ('\u{FBA1}', "ن"),
    ('\u{FBA2}', "ن"),
    ('\u{FBA3}', "ن"),
    ('\u{FBA4}', "ه"),
    ('\u{FBA5}', "ه"),
    ('\u{FBA6}', "ه"),
    ('\u{FBA7}', "ه"),
    ('\u{FBA8}', "ه"),
    ('\u{FBA9}', "ه"),
    ('\u{FBAA}', "ه"),
    ('\u{FBAB}', "ه"),
    ('\u{FBAC}', "ه"),
    ('\u{FBAD}', "ه"),
    ('\u{FBAE}', "ی"),
    ('\u{FBAF}', "ی"),
    ('\u{FBB0}', "ی"),
    ('\u{FBB1}', "ی"),
    ('\u{FBFC}', "ی"),
    ('\u{FBFD}', "ی"),
    ('\u{FDF0}', "صلی"),
    ('\u{FDF2}', "الله"),
    ('\u{FDF3}', "اکبر"),
    ('\u{FDF4}', "محمد"),
    ('\u{FDF5}', "صلعم"),
    ('\u{FDF6}', "رسول"),
    ('\u{FDF7}', "علیه"),
    ('\u{FDF8}', "وسلم"),
    ('\u{FDF9}', "صلی"),
    ('\u{FDFC}', "ریال"),
    ('\u{FE80}', "ء"),
    ('\u{FE81}', "ا"),
    ('\u{FE82}', "ا"),
    ('\u{FE83}', "ا"),
    ('\u{FE84}', "ا"),
    ('\u{FE85}', "و"),
    ('\u{FE86}', "و"),
    ('\u{FE87}', "ا"),
    ('\u{FE88}', "ا"),
    ('\u{FE89}', "ی"),
    ('\u{FE8A}', "ی"),
    ('\u{FE8B}', "ی"),
    ('\u{FE8C}', "ی"),
    ('\u{FE8D}', "ا"),
    ('\u{FE8E}', "ا"),
    ('\u{FE8F}', "ب"),
    ('\u{FE90}', "ب"),
    ('\u{FE91}', "ب"),
    ('\u{FE92}', "ب"),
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
    ('\u{FED9}', "ک"),
    ('\u{FEDA}', "ک"),
    ('\u{FEDB}', "ک"),
    ('\u{FEDC}', "ک"),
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
    ('\u{FEEF}', "ی"),
    ('\u{FEF0}', "ی"),
    ('\u{FEF1}', "ی"),
    ('\u{FEF2}', "ی"),
    ('\u{FEF3}', "ی"),
    ('\u{FEF4}', "ی"),
    ('\u{FEF5}', "لا"),
    ('\u{FEF6}', "لا"),
    ('\u{FEF7}', "لا"),
    ('\u{FEF8}', "لا"),
    ('\u{FEF9}', "لا"),
    ('\u{FEFA}', "لا"),
    ('\u{FEFB}', "لا"),
    ('\u{FEFC}', "لا"),
];

const FA_EXC_PIECES_0: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(".ق", MorphemeRole::Stem)];
const FA_EXC_PIECES_1: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(".م", MorphemeRole::Stem)];
const FA_EXC_PIECES_2: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new(".ه", MorphemeRole::Stem)];
const FA_EXC_PIECES_3: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آبروی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_4: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آب\u{200C}نبات", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_5: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آثار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_6: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آخر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_7: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آدمها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_8: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آرزومند", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_9: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آزاد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_10: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آسیب\u{200C}پذیر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_11: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آفریده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_12: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آمدن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_13: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آمریکا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_14: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آنجا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_15: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_16: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_17: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آن\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_18: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("آپادانا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_19: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اجتماعی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_20: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اجداد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_21: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اجداد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_22: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اجدادی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_23: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اجرا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_24: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اختیار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_25: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اخلاق", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_26: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ادعای", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_27: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اذیت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_28: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اراده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_29: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ارتباط", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_30: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ارتباط", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_31: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ارزشها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_32: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ارزی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_33: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اره\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_34: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("از", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_35: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("از", MorphemeRole::Proclitic),
    StaticExceptionPiece::new("ین", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_36: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("از", MorphemeRole::Proclitic),
    StaticExceptionPiece::new("ین\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_37: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("استخوان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_38: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اسلام", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_39: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اسلامی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_40: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اسلحه\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_41: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اسم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_42: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اسم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_43: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اشتباه", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_44: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اصل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_45: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اطاق", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_46: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اعتقاد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_47: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اعلای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_48: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("افترا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_49: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("افطار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_50: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اقوام", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_51: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("امروزی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_52: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اموال", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_53: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("امیدوار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_54: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("امیدوار", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_55: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("انتخابها", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_56: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("انتظار", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_57: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("انجمن", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_58: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اندر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_59: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("انشای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_60: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("انگشت", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_61: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("انگشتهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_62: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اهمیت", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_63: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اهمیت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_64: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اوایل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_65: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("او", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_66: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اول", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_67: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اول", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_68: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اول", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_69: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اکثر", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_70: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ایتالیا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_71: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ایرانی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_72: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("اینجا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_73: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("این\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_74: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ب.م", MorphemeRole::Stem)];
const FA_EXC_PIECES_75: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بابا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_76: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_77: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بازیگران", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_78: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بازیگر", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_79: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بازیگرها", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_80: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بازی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_81: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بالا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_82: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("باور", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_83: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بجا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_84: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ب", MorphemeRole::Proclitic),
    StaticExceptionPiece::new("دان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_85: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_86: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بد", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_87: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بدن", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_88: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بدهی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ات", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_89: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ب", MorphemeRole::Proclitic),
    StaticExceptionPiece::new("دین", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_90: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برابر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_91: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برادر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_92: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برادر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_93: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_94: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برای", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_95: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_96: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_97: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برای", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_98: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برای", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_99: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برخوردار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_100: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برنامه\u{200C}سازها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_101: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برهم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_102: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برهنه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_103: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("برگها", MorphemeRole::Stem),
    StaticExceptionPiece::new("یش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_104: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بر", MorphemeRole::Proclitic),
    StaticExceptionPiece::new("ین", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_105: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بزرگ", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_106: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بزرگ\u{200C}تر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ی", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_107: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بساط", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_108: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بعد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_109: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بعضیهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_110: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بعضی", MorphemeRole::Stem),
    StaticExceptionPiece::new("\u{200C}شان", MorphemeRole::Enclitic).with_norm("شان"),
];
const FA_EXC_PIECES_111: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بقیه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_112: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بلند", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_113: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بناگوش", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_114: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ب", MorphemeRole::Proclitic),
    StaticExceptionPiece::new("نظر", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_115: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("به", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_116: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بهتر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_117: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بهتر", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_118: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بهتر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ی", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_119: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("به", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_120: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("به\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_121: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بودم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_122: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بودن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_123: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بودن\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_124: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بوستان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_125: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بو", MorphemeRole::Stem),
    StaticExceptionPiece::new("یش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_126: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بچه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_127: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بچه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_128: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بچه\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_129: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بیانیه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_130: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بیدار", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_131: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بیناتر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ی", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_132: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بی\u{200C}اطلاع", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_133: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بی\u{200C}اطلاع", MorphemeRole::Stem),
    StaticExceptionPiece::new("ید", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_134: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بی\u{200C}بهره\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_135: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بی\u{200C}تفاوت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_136: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بی\u{200C}حساب", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_137: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("بی\u{200C}نی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_138: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تجربه\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_139: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تحریم\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_140: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تحول", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_141: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تخیلی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_142: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ت", MorphemeRole::Stem),
    StaticExceptionPiece::new("را", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_143: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ترس", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_144: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ترک", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_145: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تشنه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_146: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تشکیلاتی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_147: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تعلق", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_148: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تلاش", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_149: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تلاش", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_150: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تماشاگر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_151: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تمام", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_152: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_153: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تن", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_154: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تنهایی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_155: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("توانایی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_156: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("توجه", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_157: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تو", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_158: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("توصیه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_159: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("تیغه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_160: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_161: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جامعه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_162: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جان", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_163: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_164: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_165: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جدید", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_166: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جرمزا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_167: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جلو", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_168: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جلوی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_169: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جمهوری", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_170: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جنس", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_171: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جنس\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_172: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جوانان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_173: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جوی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_174: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("جگر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_175: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حاضر", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_176: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حالتهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_177: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حالی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_178: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حالی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_179: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حاکی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_180: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حرامزادگی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_181: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حرف", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_182: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حرف", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_183: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حرف", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_184: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حرف", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_185: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حرف\u{200C}های\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_186: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حرکت", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_187: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حریفان", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_188: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حضور", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_189: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حمایت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_190: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حواس", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_191: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حواس", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_192: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حوصله\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_193: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حکومت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_194: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حکومت", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_195: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("حیف", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_196: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خاندان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_197: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خانه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_198: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خانه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_199: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خانه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_200: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خانه\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_201: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خانواده", MorphemeRole::Stem),
    StaticExceptionPiece::new("\u{200C}ات", MorphemeRole::Enclitic).with_norm("ات"),
];
const FA_EXC_PIECES_202: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خانواده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_203: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خانواده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ام", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_204: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خانواده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_205: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خدا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_206: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خدا", MorphemeRole::Stem),
    StaticExceptionPiece::new("یش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_207: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خدای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_208: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خردسال", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_209: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خروپف", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_210: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خسته\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ای", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_211: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خط", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_212: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خواب", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_213: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خواندن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_214: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خواهر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_215: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خوب", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_216: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خود", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_217: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خود", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_218: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خود", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_219: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خود", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_220: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خود", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_221: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خورد", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_222: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خوردن", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_223: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خوش", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_224: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خوشوقت", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_225: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خون", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_226: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خوی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_227: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خویشتن", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_228: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خیال", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_229: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("خیس", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_230: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دارا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_231: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("داستانهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_232: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دختر", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_233: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دخیل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_234: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("درباره", MorphemeRole::Stem),
    StaticExceptionPiece::new("\u{200C}ات", MorphemeRole::Enclitic).with_norm("ات"),
];
const FA_EXC_PIECES_235: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("درباره\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_236: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("درد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_237: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("درد", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_238: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("درست", MorphemeRole::Stem),
    StaticExceptionPiece::new("ه", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_239: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("در", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_240: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("درون\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_241: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("در", MorphemeRole::Proclitic),
    StaticExceptionPiece::new("ین", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_242: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دریچه\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_243: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دزدان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_244: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دست", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_245: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دست", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_246: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دست", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_247: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دستهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_248: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دست\u{200C}یافتنی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_249: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دشمن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_250: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دشمنی", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_251: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دشمن", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_252: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دفتر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_253: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دفن", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_254: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_255: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_256: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دل", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_257: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دل", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_258: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دلیل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_259: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دنبال", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_260: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دنباله\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_261: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دهاتی\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_262: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دهان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_263: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دهن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_264: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دور", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_265: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دوروبریها", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_266: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دوستان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_267: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دوستان", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_268: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دوست", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_269: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دوست", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_270: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دوم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_271: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دویدن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_272: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دکورهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_273: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دیدگاه", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_274: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دیر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_275: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دیر", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_276: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دین", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_277: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دین", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_278: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دین\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_279: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دیواره\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_280: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دیوانه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ای", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_281: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دیو", MorphemeRole::Stem),
    StaticExceptionPiece::new("ی", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_282: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دیگر", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_283: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("دیگر", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_284: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ذهن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_285: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ذهن", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_286: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ذهن", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_287: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رئوس", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_288: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("راه", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_289: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("راهگشا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_290: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رایانه\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_291: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رعایت", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_292: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رفتار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_293: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رفتار", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_294: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رفتار", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_295: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رفتارها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_296: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رفتارهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_297: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رفقا", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_298: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رقیق\u{200C}تر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_299: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رنج", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_300: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("رهگشا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_301: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("روا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_302: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("روبرو", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_303: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("روحی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_304: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("روزنامه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_305: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("روزه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_306: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("روسری\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_307: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("روش", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_308: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("روی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_309: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زبان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_310: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زحمات", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_311: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زدنهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_312: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زرنگ", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_313: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زشت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_314: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زشتکاران", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_315: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زلف", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_316: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ز", MorphemeRole::Proclitic),
    StaticExceptionPiece::new("من", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_317: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زنبوری\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_318: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زندان", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_319: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زنده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ام", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_320: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زندگانی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_321: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زندگی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_322: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زندگی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ام", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_323: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زندگی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_324: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_325: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_326: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ز", MorphemeRole::Proclitic),
    StaticExceptionPiece::new("و", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_327: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زیاد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ه", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_328: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زیبا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_329: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زیبای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_330: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زیبای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ی", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_331: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زیربنا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_332: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("زیرک\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_333: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سؤال", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_334: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سؤال", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_335: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سابقه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_336: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ساختن", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_337: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ساده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_338: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ساده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_339: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سازمان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_340: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ساعت", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_341: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سال", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ه", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_342: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سال", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_343: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سالها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_344: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ساله\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_345: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ساکت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_346: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ساکن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_347: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سبز", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_348: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سبیل\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_349: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ستم\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_350: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سخنان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_351: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سخنان", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_352: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سخن", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_353: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سخن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_354: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سخن", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_355: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سرد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_356: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سرزمین", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_357: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_358: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سرمایه\u{200C}دارها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_359: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سرنوشت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_360: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سرنوشت", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_361: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سروته", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_362: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سرچشمه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_363: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سقم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_364: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_365: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سپاه", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_366: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سیاسی", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_367: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("سیاه\u{200C}چاله\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_368: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شاخه\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_369: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شالوده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_370: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شانه\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_371: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شاهد", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_372: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شاهکارهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_373: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شخصیت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_374: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شدن", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_375: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شرکتی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_376: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شعارها", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_377: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شعور", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_378: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شغل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_379: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شما", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_380: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شمشیر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_381: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شنیدن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_382: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شورا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_383: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شوم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_384: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شیرینتر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_385: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شیطان\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_386: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("شیوه\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_387: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("صاحب", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_388: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("صحنه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_389: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("صدای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_390: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("صدد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_391: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("صندوق\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_392: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("صندوق\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_393: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("صورت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_394: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ضروری\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_395: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ضمیر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_396: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("طرف", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_397: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("طلسم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_398: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("طور", MorphemeRole::Stem),
    StaticExceptionPiece::new("ه", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_399: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عاشورا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_400: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عبارت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_401: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عزیزان", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_402: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عزیزان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_403: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عزیز", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_404: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عشرت\u{200C}طلبی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_405: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عقب", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_406: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("علاقه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_407: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("علمی", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_408: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عمر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_409: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عمر", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_410: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عمل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_411: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عملی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_412: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عموی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_413: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عموی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_414: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عمیق", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_415: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عوامل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_416: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("عوض", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_417: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("غذایی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_418: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("غریبه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_419: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("غلامان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_420: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("غلطها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_421: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فراموش", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_422: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فردی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_423: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فرزندان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_424: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فرزند", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_425: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فرم\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_426: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فرهنگی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_427: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فریاد", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_428: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فضایی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_429: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فقیر", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_430: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("فوری\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_431: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("ق.م", MorphemeRole::Stem)];
const FA_EXC_PIECES_432: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قائل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_433: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قائل", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_434: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قادر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_435: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قانونمند", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_436: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قبل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_437: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قبلی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_438: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قبلی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_439: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قدری", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_440: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قدم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_441: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قسمت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_442: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قضایا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_443: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قضیه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_444: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قهرمانهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_445: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قهرمانی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_446: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("قوم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_447: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("لازمه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_448: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مأموریت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_449: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مأموریت", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_450: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مأموریت\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_451: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مادران", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_452: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مادر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_453: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مادر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_454: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مادر", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_455: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ما", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_456: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مالی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_457: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ماهیت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_458: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ما", MorphemeRole::Stem),
    StaticExceptionPiece::new("یی", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_459: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مجازات", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_460: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مجبور", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_461: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("محتاج", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_462: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("محرم", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_463: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("محل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_464: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مخالف", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_465: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مخدر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_466: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مدتها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_467: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مدرسه", MorphemeRole::Stem),
    StaticExceptionPiece::new("\u{200C}ات", MorphemeRole::Enclitic).with_norm("ات"),
];
const FA_EXC_PIECES_468: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مدرک", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_469: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مدیران", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_470: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مدیون", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_471: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مذهبی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_472: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("م", MorphemeRole::Stem),
    StaticExceptionPiece::new("را", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_473: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مراد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_474: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مردم", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_475: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مردم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_476: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مردم\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_477: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مرز", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_478: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مرزها", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_479: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مزدور", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_480: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مسئولیت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_481: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مسائل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_482: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مستحضر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ید", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_483: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مسلمان", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_484: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مسلمان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_485: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مشتریان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_486: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مشتهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_487: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مشخص", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_488: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مشغول", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_489: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مشغول", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_490: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مشهور", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_491: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مشکلات", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_492: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مشکل", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_493: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مطمئن", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_494: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("معامله\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_495: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("معتقد", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_496: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("معتقد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_497: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("معتقد", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_498: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("معرفی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_499: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("معروف", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_500: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("معضلات", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_501: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("معلم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_502: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("معنای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_503: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مغز", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_504: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مفید", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_505: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مقابل", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_506: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مقاله\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_507: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مقدم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_508: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مقر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_509: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مقصد", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_510: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مقصر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_511: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مقصود", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_512: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ملاقاتهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_513: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ممکن", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_514: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ممیزیها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_515: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("منظور", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_516: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("من", MorphemeRole::Stem),
    StaticExceptionPiece::new("ی", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_517: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("من", MorphemeRole::Stem),
    StaticExceptionPiece::new("ید", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_518: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مهربان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_519: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مهم\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_520: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مواجه", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_521: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مواجه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_522: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مواخذه", MorphemeRole::Stem),
    StaticExceptionPiece::new("\u{200C}ات", MorphemeRole::Enclitic).with_norm("ات"),
];
const FA_EXC_PIECES_523: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مواضع", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_524: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مواضع", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_525: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("موافق", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_526: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("موجودات", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_527: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("موجود", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_528: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مورد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_529: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("موضع", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_530: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("موظف", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_531: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("موهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_532: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("موهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_533: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("مو", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_534: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ناخرسند", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_535: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ناراحتی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_536: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ناراضی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_537: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ناروا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_538: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ناز", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_539: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نام", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_540: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نام", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_541: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نام", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_542: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نامه", MorphemeRole::Stem),
    StaticExceptionPiece::new("\u{200C}ات", MorphemeRole::Enclitic).with_norm("ات"),
];
const FA_EXC_PIECES_543: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نامه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("ام", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_544: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ناچار", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_545: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نخست\u{200C}وزیری\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_546: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نزد", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_547: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نشان", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_548: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نظرات\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_549: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نظر", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_550: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نظر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_551: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نظر", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_552: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نظر", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_553: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نظرهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_554: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نفاق", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_555: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نفر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_556: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نفوذی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_557: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نقطه\u{200C}نظرات", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_558: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نمایشی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_559: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نمایندگی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_560: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نمونه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_561: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نمی\u{200C}پذیرند", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_562: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نوآوری\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_563: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نوشته\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_564: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نوشته\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_565: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نکردن", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_566: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نگاهداری\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_567: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نگاه", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_568: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نگران", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_569: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نگرشهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_570: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("نیازمند", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_571: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("هدف", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_572: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("همان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_573: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("همراه", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_574: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("همسر", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_575: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("همسر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_576: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("همسر", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_577: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("همفکران", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_578: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("همه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_579: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("همه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_580: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("همکاران", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_581: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("هم\u{200C}نظر", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_582: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("هنر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_583: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("هوا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_584: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("هویت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_585: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("وابسته\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_586: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("واقف", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_587: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("والدین", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_588: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("وجدان\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_589: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("وجود", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_590: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("وطن", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_591: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("وعده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_592: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("وقت", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_593: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ولادت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_594: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پایان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_595: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_596: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پایین\u{200C}تر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_597: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پدر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_598: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پدر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_599: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پدر", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_600: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پدر", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_601: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پربار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_602: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پروردگار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_603: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پسر", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_604: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پسر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_605: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پسرعموی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_606: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پسر\u{200C}عموی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_607: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پشت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_608: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پشیمون", MorphemeRole::Stem),
    StaticExceptionPiece::new("ی", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_609: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پول", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_610: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پژوهش\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_611: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پیامبر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_612: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پیامبر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ی", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_613: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پیام", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_614: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پیدا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_615: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پیراهن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_616: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پیروان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_617: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پیشانی\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_618: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پیمان", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_619: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("پیوند", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_620: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چاپ", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_621: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چ", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_622: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چ", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Stem),
    StaticExceptionPiece::new("ه", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_623: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چرخ\u{200C}های", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_624: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چشم", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_625: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چشمهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_626: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چشمهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_627: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چمن", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_628: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چهره\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_629: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چکاره\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_630: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چیزها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_631: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چیزهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_632: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چیزی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_633: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("چی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_634: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_635: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کار", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_636: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کار", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_637: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_638: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کارها", MorphemeRole::Stem),
    StaticExceptionPiece::new("یم", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_639: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کافی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_640: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کتابخانه\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_641: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کتاب", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_642: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کتابها", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_643: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کجا", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_644: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کدورتهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_645: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کردن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_646: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کرم\u{200C}خورده\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_647: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کش", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_648: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کشور", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_649: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کشور", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_650: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کشور", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_651: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کشورها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_652: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کلیشه\u{200C}ها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_653: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کمبودها", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_654: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کمتر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ه", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_655: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کمک", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_656: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کنار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_657: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کودکان", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_658: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کوچک", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_659: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ست", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_660: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("کیف", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_661: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گذشته\u{200C}", MorphemeRole::Stem),
    StaticExceptionPiece::new("اند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_662: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گرانقدر", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_663: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گرانقدر", MorphemeRole::Stem),
    StaticExceptionPiece::new("شان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_664: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گردن", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_665: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گردن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_666: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گرفتار", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_667: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گرفتن", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_668: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گروه", MorphemeRole::Stem),
    StaticExceptionPiece::new("ند", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_669: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گروگانهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_670: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گریم", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_671: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گفتار", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_672: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گلهای", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_673: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گلوی", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_674: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گناه", MorphemeRole::Stem),
    StaticExceptionPiece::new("ت", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_675: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گوش", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_676: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گوش", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_677: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("گول", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_678: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("یاد", MorphemeRole::Stem),
    StaticExceptionPiece::new("تان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_679: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("یاد", MorphemeRole::Stem),
    StaticExceptionPiece::new("م", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_680: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("یاد", MorphemeRole::Stem),
    StaticExceptionPiece::new("مان", MorphemeRole::Enclitic),
];
const FA_EXC_PIECES_681: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("یاران", MorphemeRole::Stem),
    StaticExceptionPiece::new("ش", MorphemeRole::Enclitic),
];

pub(crate) static FA_TOKENIZER_EXCEPTIONS: &[StaticWordException] = &[
    StaticWordException::unit(".ق", FA_EXC_PIECES_0, false, "FA_ABBR_EXC"),
    StaticWordException::unit(".م", FA_EXC_PIECES_1, false, "FA_ABBR_EXC"),
    StaticWordException::unit(".ه", FA_EXC_PIECES_2, false, "FA_ABBR_EXC"),
    StaticWordException::unit("آبرویت", FA_EXC_PIECES_3, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آب\u{200C}نباتش", FA_EXC_PIECES_4, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آثارش", FA_EXC_PIECES_5, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آخرش", FA_EXC_PIECES_6, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آدمهاست", FA_EXC_PIECES_7, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آرزومندیم", FA_EXC_PIECES_8, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آزادند", FA_EXC_PIECES_9, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "آسیب\u{200C}پذیرند",
        FA_EXC_PIECES_10,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "آفریده\u{200C}اند",
        FA_EXC_PIECES_11,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("آمدنش", FA_EXC_PIECES_12, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آمریکاست", FA_EXC_PIECES_13, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آنجاست", FA_EXC_PIECES_14, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آنست", FA_EXC_PIECES_15, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آنند", FA_EXC_PIECES_16, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آن\u{200C}هاست", FA_EXC_PIECES_17, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("آپاداناست", FA_EXC_PIECES_18, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "اجتماعی\u{200C}مان",
        FA_EXC_PIECES_19,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("اجدادت", FA_EXC_PIECES_20, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اجدادش", FA_EXC_PIECES_21, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "اجدادی\u{200C}شان",
        FA_EXC_PIECES_22,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("اجراست", FA_EXC_PIECES_23, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اختیارش", FA_EXC_PIECES_24, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اخلاقشان", FA_EXC_PIECES_25, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ادعایمان", FA_EXC_PIECES_26, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اذیتش", FA_EXC_PIECES_27, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اراده\u{200C}اش", FA_EXC_PIECES_28, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ارتباطش", FA_EXC_PIECES_29, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ارتباطمان", FA_EXC_PIECES_30, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ارزشهاست", FA_EXC_PIECES_31, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ارزی\u{200C}اش", FA_EXC_PIECES_32, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اره\u{200C}اش", FA_EXC_PIECES_33, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ازش", FA_EXC_PIECES_34, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ازین", FA_EXC_PIECES_35, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ازین\u{200C}هاست", FA_EXC_PIECES_36, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("استخوانند", FA_EXC_PIECES_37, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اسلامند", FA_EXC_PIECES_38, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اسلامی\u{200C}اند", FA_EXC_PIECES_39, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "اسلحه\u{200C}هایشان",
        FA_EXC_PIECES_40,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("اسمت", FA_EXC_PIECES_41, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اسمش", FA_EXC_PIECES_42, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اشتباهند", FA_EXC_PIECES_43, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اصلش", FA_EXC_PIECES_44, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اطاقش", FA_EXC_PIECES_45, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اعتقادند", FA_EXC_PIECES_46, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اعلایش", FA_EXC_PIECES_47, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("افتراست", FA_EXC_PIECES_48, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("افطارت", FA_EXC_PIECES_49, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اقوامش", FA_EXC_PIECES_50, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("امروزیش", FA_EXC_PIECES_51, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اموالش", FA_EXC_PIECES_52, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("امیدوارند", FA_EXC_PIECES_53, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("امیدواریم", FA_EXC_PIECES_54, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("انتخابهایم", FA_EXC_PIECES_55, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("انتظارم", FA_EXC_PIECES_56, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("انجمنم", FA_EXC_PIECES_57, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اندرش", FA_EXC_PIECES_58, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("انشایش", FA_EXC_PIECES_59, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("انگشتشان", FA_EXC_PIECES_60, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("انگشتهایش", FA_EXC_PIECES_61, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اهمیتشان", FA_EXC_PIECES_62, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اهمیتند", FA_EXC_PIECES_63, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اوایلش", FA_EXC_PIECES_64, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اوست", FA_EXC_PIECES_65, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اولش", FA_EXC_PIECES_66, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اولشان", FA_EXC_PIECES_67, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اولم", FA_EXC_PIECES_68, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اکثرشان", FA_EXC_PIECES_69, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ایتالیاست", FA_EXC_PIECES_70, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ایرانی\u{200C}اش", FA_EXC_PIECES_71, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("اینجاست", FA_EXC_PIECES_72, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("این\u{200C}هاست", FA_EXC_PIECES_73, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ب.م", FA_EXC_PIECES_74, false, "FA_ABBR_EXC"),
    StaticWordException::unit("بابات", FA_EXC_PIECES_75, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بارش", FA_EXC_PIECES_76, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بازیگرانش", FA_EXC_PIECES_77, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بازیگرمان", FA_EXC_PIECES_78, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بازیگرهایم", FA_EXC_PIECES_79, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بازی\u{200C}اش", FA_EXC_PIECES_80, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بالاست", FA_EXC_PIECES_81, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("باورند", FA_EXC_PIECES_82, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بجاست", FA_EXC_PIECES_83, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بدان", FA_EXC_PIECES_84, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بدش", FA_EXC_PIECES_85, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بدشان", FA_EXC_PIECES_86, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بدنم", FA_EXC_PIECES_87, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بدهی\u{200C}ات", FA_EXC_PIECES_88, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بدین", FA_EXC_PIECES_89, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برابرش", FA_EXC_PIECES_90, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برادرت", FA_EXC_PIECES_91, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برادرش", FA_EXC_PIECES_92, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برایت", FA_EXC_PIECES_93, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برایتان", FA_EXC_PIECES_94, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برایش", FA_EXC_PIECES_95, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برایشان", FA_EXC_PIECES_96, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برایم", FA_EXC_PIECES_97, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برایمان", FA_EXC_PIECES_98, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برخوردارند", FA_EXC_PIECES_99, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "برنامه\u{200C}سازهاست",
        FA_EXC_PIECES_100,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("برهمش", FA_EXC_PIECES_101, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برهنه\u{200C}اش", FA_EXC_PIECES_102, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برگهایش", FA_EXC_PIECES_103, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("برین", FA_EXC_PIECES_104, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بزرگش", FA_EXC_PIECES_105, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بزرگ\u{200C}تری", FA_EXC_PIECES_106, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بساطش", FA_EXC_PIECES_107, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بعدش", FA_EXC_PIECES_108, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بعضیهایشان", FA_EXC_PIECES_109, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بعضی\u{200C}شان", FA_EXC_PIECES_110, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بقیه\u{200C}اش", FA_EXC_PIECES_111, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بلندش", FA_EXC_PIECES_112, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بناگوشش", FA_EXC_PIECES_113, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بنظرم", FA_EXC_PIECES_114, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بهت", FA_EXC_PIECES_115, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بهترش", FA_EXC_PIECES_116, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بهترم", FA_EXC_PIECES_117, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بهتری", FA_EXC_PIECES_118, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بهش", FA_EXC_PIECES_119, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("به\u{200C}شان", FA_EXC_PIECES_120, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بودمش", FA_EXC_PIECES_121, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بودنش", FA_EXC_PIECES_122, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بودن\u{200C}شان", FA_EXC_PIECES_123, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بوستانش", FA_EXC_PIECES_124, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بویش", FA_EXC_PIECES_125, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بچه\u{200C}اش", FA_EXC_PIECES_126, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بچه\u{200C}م", FA_EXC_PIECES_127, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بچه\u{200C}هایش", FA_EXC_PIECES_128, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "بیانیه\u{200C}شان",
        FA_EXC_PIECES_129,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("بیدارم", FA_EXC_PIECES_130, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بیناتری", FA_EXC_PIECES_131, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "بی\u{200C}اطلاعند",
        FA_EXC_PIECES_132,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "بی\u{200C}اطلاعید",
        FA_EXC_PIECES_133,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "بی\u{200C}بهره\u{200C}اند",
        FA_EXC_PIECES_134,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "بی\u{200C}تفاوتند",
        FA_EXC_PIECES_135,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("بی\u{200C}حسابش", FA_EXC_PIECES_136, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("بی\u{200C}نیش", FA_EXC_PIECES_137, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "تجربه\u{200C}هایم",
        FA_EXC_PIECES_138,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "تحریم\u{200C}هاست",
        FA_EXC_PIECES_139,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("تحولند", FA_EXC_PIECES_140, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("تخیلی\u{200C}اش", FA_EXC_PIECES_141, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ترا", FA_EXC_PIECES_142, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ترسشان", FA_EXC_PIECES_143, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ترکش", FA_EXC_PIECES_144, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("تشنه\u{200C}ت", FA_EXC_PIECES_145, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "تشکیلاتی\u{200C}اش",
        FA_EXC_PIECES_146,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("تعلقش", FA_EXC_PIECES_147, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("تلاششان", FA_EXC_PIECES_148, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("تلاشمان", FA_EXC_PIECES_149, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("تماشاگرش", FA_EXC_PIECES_150, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("تمامشان", FA_EXC_PIECES_151, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("تنش", FA_EXC_PIECES_152, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("تنمان", FA_EXC_PIECES_153, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "تنهایی\u{200C}اش",
        FA_EXC_PIECES_154,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "توانایی\u{200C}اش",
        FA_EXC_PIECES_155,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("توجهش", FA_EXC_PIECES_156, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("توست", FA_EXC_PIECES_157, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("توصیه\u{200C}اش", FA_EXC_PIECES_158, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("تیغه\u{200C}اش", FA_EXC_PIECES_159, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جاست", FA_EXC_PIECES_160, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "جامعه\u{200C}اند",
        FA_EXC_PIECES_161,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("جانم", FA_EXC_PIECES_162, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جایش", FA_EXC_PIECES_163, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جایشان", FA_EXC_PIECES_164, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جدیدش", FA_EXC_PIECES_165, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جرمزاست", FA_EXC_PIECES_166, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جلوست", FA_EXC_PIECES_167, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جلویش", FA_EXC_PIECES_168, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جمهوریست", FA_EXC_PIECES_169, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جنسش", FA_EXC_PIECES_170, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جنس\u{200C}اند", FA_EXC_PIECES_171, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جوانانش", FA_EXC_PIECES_172, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جویش", FA_EXC_PIECES_173, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("جگرش", FA_EXC_PIECES_174, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حاضرم", FA_EXC_PIECES_175, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حالتهایشان", FA_EXC_PIECES_176, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حالیست", FA_EXC_PIECES_177, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حالی\u{200C}مان", FA_EXC_PIECES_178, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حاکیست", FA_EXC_PIECES_179, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "حرامزادگی\u{200C}اش",
        FA_EXC_PIECES_180,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("حرفتان", FA_EXC_PIECES_181, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حرفش", FA_EXC_PIECES_182, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حرفشان", FA_EXC_PIECES_183, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حرفم", FA_EXC_PIECES_184, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "حرف\u{200C}های\u{200C}شان",
        FA_EXC_PIECES_185,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("حرکتمان", FA_EXC_PIECES_186, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حریفانشان", FA_EXC_PIECES_187, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حضورشان", FA_EXC_PIECES_188, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حمایتش", FA_EXC_PIECES_189, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حواسش", FA_EXC_PIECES_190, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حواسشان", FA_EXC_PIECES_191, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "حوصله\u{200C}مان",
        FA_EXC_PIECES_192,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("حکومتش", FA_EXC_PIECES_193, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حکومتشان", FA_EXC_PIECES_194, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("حیفم", FA_EXC_PIECES_195, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خاندانش", FA_EXC_PIECES_196, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خانه\u{200C}اش", FA_EXC_PIECES_197, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خانه\u{200C}شان", FA_EXC_PIECES_198, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خانه\u{200C}مان", FA_EXC_PIECES_199, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "خانه\u{200C}هایشان",
        FA_EXC_PIECES_200,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "خانواده\u{200C}ات",
        FA_EXC_PIECES_201,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "خانواده\u{200C}اش",
        FA_EXC_PIECES_202,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "خانواده\u{200C}ام",
        FA_EXC_PIECES_203,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "خانواده\u{200C}شان",
        FA_EXC_PIECES_204,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("خداست", FA_EXC_PIECES_205, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خدایش", FA_EXC_PIECES_206, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خدایشان", FA_EXC_PIECES_207, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خردسالش", FA_EXC_PIECES_208, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خروپفشان", FA_EXC_PIECES_209, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خسته\u{200C}ای", FA_EXC_PIECES_210, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خطت", FA_EXC_PIECES_211, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خوابمان", FA_EXC_PIECES_212, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خواندنش", FA_EXC_PIECES_213, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خواهرش", FA_EXC_PIECES_214, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خوبش", FA_EXC_PIECES_215, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خودت", FA_EXC_PIECES_216, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خودتان", FA_EXC_PIECES_217, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خودش", FA_EXC_PIECES_218, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خودشان", FA_EXC_PIECES_219, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خودمان", FA_EXC_PIECES_220, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خوردمان", FA_EXC_PIECES_221, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خوردنشان", FA_EXC_PIECES_222, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خوشش", FA_EXC_PIECES_223, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خوشوقتم", FA_EXC_PIECES_224, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خونشان", FA_EXC_PIECES_225, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خویش", FA_EXC_PIECES_226, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خویشتنم", FA_EXC_PIECES_227, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خیالش", FA_EXC_PIECES_228, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("خیسش", FA_EXC_PIECES_229, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("داراست", FA_EXC_PIECES_230, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("داستانهایش", FA_EXC_PIECES_231, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دخترمان", FA_EXC_PIECES_232, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دخیلند", FA_EXC_PIECES_233, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "درباره\u{200C}ات",
        FA_EXC_PIECES_234,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "درباره\u{200C}اش",
        FA_EXC_PIECES_235,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("دردش", FA_EXC_PIECES_236, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دردشان", FA_EXC_PIECES_237, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("درسته", FA_EXC_PIECES_238, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("درش", FA_EXC_PIECES_239, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("درون\u{200C}شان", FA_EXC_PIECES_240, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("درین", FA_EXC_PIECES_241, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "دریچه\u{200C}هایش",
        FA_EXC_PIECES_242,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("دزدانش", FA_EXC_PIECES_243, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دستت", FA_EXC_PIECES_244, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دستش", FA_EXC_PIECES_245, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دستمان", FA_EXC_PIECES_246, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دستهایشان", FA_EXC_PIECES_247, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "دست\u{200C}یافتنی\u{200C}ست",
        FA_EXC_PIECES_248,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("دشمنند", FA_EXC_PIECES_249, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دشمنیشان", FA_EXC_PIECES_250, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دشمنیم", FA_EXC_PIECES_251, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دفترش", FA_EXC_PIECES_252, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دفنشان", FA_EXC_PIECES_253, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دلت", FA_EXC_PIECES_254, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دلش", FA_EXC_PIECES_255, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دلشان", FA_EXC_PIECES_256, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دلم", FA_EXC_PIECES_257, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دلیلش", FA_EXC_PIECES_258, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دنبالش", FA_EXC_PIECES_259, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "دنباله\u{200C}اش",
        FA_EXC_PIECES_260,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "دهاتی\u{200C}هایش",
        FA_EXC_PIECES_261,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("دهانت", FA_EXC_PIECES_262, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دهنش", FA_EXC_PIECES_263, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دورش", FA_EXC_PIECES_264, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دوروبریهاشان", FA_EXC_PIECES_265, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دوستانش", FA_EXC_PIECES_266, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دوستانشان", FA_EXC_PIECES_267, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دوستت", FA_EXC_PIECES_268, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دوستش", FA_EXC_PIECES_269, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دومش", FA_EXC_PIECES_270, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دویدنش", FA_EXC_PIECES_271, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دکورهایمان", FA_EXC_PIECES_272, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دیدگاهش", FA_EXC_PIECES_273, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دیرت", FA_EXC_PIECES_274, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دیرم", FA_EXC_PIECES_275, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دینت", FA_EXC_PIECES_276, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دینش", FA_EXC_PIECES_277, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دین\u{200C}شان", FA_EXC_PIECES_278, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "دیواره\u{200C}هایش",
        FA_EXC_PIECES_279,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "دیوانه\u{200C}ای",
        FA_EXC_PIECES_280,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("دیوی", FA_EXC_PIECES_281, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دیگرم", FA_EXC_PIECES_282, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("دیگرمان", FA_EXC_PIECES_283, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ذهنش", FA_EXC_PIECES_284, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ذهنشان", FA_EXC_PIECES_285, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ذهنم", FA_EXC_PIECES_286, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رئوسش", FA_EXC_PIECES_287, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("راهشان", FA_EXC_PIECES_288, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("راهگشاست", FA_EXC_PIECES_289, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "رایانه\u{200C}هایشان",
        FA_EXC_PIECES_290,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("رعایتشان", FA_EXC_PIECES_291, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رفتارش", FA_EXC_PIECES_292, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رفتارشان", FA_EXC_PIECES_293, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رفتارمان", FA_EXC_PIECES_294, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رفتارهاست", FA_EXC_PIECES_295, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رفتارهایشان", FA_EXC_PIECES_296, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رفقایم", FA_EXC_PIECES_297, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رقیق\u{200C}ترش", FA_EXC_PIECES_298, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رنجند", FA_EXC_PIECES_299, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رهگشاست", FA_EXC_PIECES_300, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رواست", FA_EXC_PIECES_301, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("روبروست", FA_EXC_PIECES_302, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("روحی\u{200C}اش", FA_EXC_PIECES_303, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "روزنامه\u{200C}اش",
        FA_EXC_PIECES_304,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("روزه\u{200C}ست", FA_EXC_PIECES_305, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("روسری\u{200C}اش", FA_EXC_PIECES_306, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("روشتان", FA_EXC_PIECES_307, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("رویش", FA_EXC_PIECES_308, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زبانش", FA_EXC_PIECES_309, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زحماتشان", FA_EXC_PIECES_310, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زدنهایشان", FA_EXC_PIECES_311, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زرنگشان", FA_EXC_PIECES_312, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زشتش", FA_EXC_PIECES_313, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زشتکارانند", FA_EXC_PIECES_314, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زلفش", FA_EXC_PIECES_315, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زمن", FA_EXC_PIECES_316, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "زنبوری\u{200C}اش",
        FA_EXC_PIECES_317,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("زندانم", FA_EXC_PIECES_318, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زنده\u{200C}ام", FA_EXC_PIECES_319, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "زندگانی\u{200C}اش",
        FA_EXC_PIECES_320,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("زندگی\u{200C}اش", FA_EXC_PIECES_321, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زندگی\u{200C}ام", FA_EXC_PIECES_322, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "زندگی\u{200C}شان",
        FA_EXC_PIECES_323,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("زنش", FA_EXC_PIECES_324, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زنند", FA_EXC_PIECES_325, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زو", FA_EXC_PIECES_326, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زیاده", FA_EXC_PIECES_327, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زیباست", FA_EXC_PIECES_328, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زیبایش", FA_EXC_PIECES_329, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زیبایی", FA_EXC_PIECES_330, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زیربناست", FA_EXC_PIECES_331, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("زیرک\u{200C}اند", FA_EXC_PIECES_332, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سؤالتان", FA_EXC_PIECES_333, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سؤالم", FA_EXC_PIECES_334, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سابقه\u{200C}اش", FA_EXC_PIECES_335, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ساختنم", FA_EXC_PIECES_336, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ساده\u{200C}اش", FA_EXC_PIECES_337, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ساده\u{200C}اند", FA_EXC_PIECES_338, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سازمانش", FA_EXC_PIECES_339, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ساعتم", FA_EXC_PIECES_340, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سالته", FA_EXC_PIECES_341, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سالش", FA_EXC_PIECES_342, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سالهاست", FA_EXC_PIECES_343, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ساله\u{200C}اش", FA_EXC_PIECES_344, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ساکتند", FA_EXC_PIECES_345, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ساکنند", FA_EXC_PIECES_346, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سبزشان", FA_EXC_PIECES_347, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سبیل\u{200C}مان", FA_EXC_PIECES_348, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ستم\u{200C}هایش", FA_EXC_PIECES_349, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سخنانش", FA_EXC_PIECES_350, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سخنانشان", FA_EXC_PIECES_351, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سخنتان", FA_EXC_PIECES_352, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سخنش", FA_EXC_PIECES_353, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سخنم", FA_EXC_PIECES_354, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سردش", FA_EXC_PIECES_355, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سرزمینشان", FA_EXC_PIECES_356, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سرش", FA_EXC_PIECES_357, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "سرمایه\u{200C}دارهاست",
        FA_EXC_PIECES_358,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("سرنوشتش", FA_EXC_PIECES_359, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سرنوشتشان", FA_EXC_PIECES_360, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سروتهش", FA_EXC_PIECES_361, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "سرچشمه\u{200C}اش",
        FA_EXC_PIECES_362,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("سقمش", FA_EXC_PIECES_363, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سنش", FA_EXC_PIECES_364, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سپاهش", FA_EXC_PIECES_365, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("سیاسیشان", FA_EXC_PIECES_366, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "سیاه\u{200C}چاله\u{200C}هاست",
        FA_EXC_PIECES_367,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "شاخه\u{200C}هایشان",
        FA_EXC_PIECES_368,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "شالوده\u{200C}اش",
        FA_EXC_PIECES_369,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "شانه\u{200C}هایش",
        FA_EXC_PIECES_370,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("شاهدیم", FA_EXC_PIECES_371, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شاهکارهایش", FA_EXC_PIECES_372, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شخصیتش", FA_EXC_PIECES_373, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شدنشان", FA_EXC_PIECES_374, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شرکتیست", FA_EXC_PIECES_375, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شعارهاشان", FA_EXC_PIECES_376, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شعورش", FA_EXC_PIECES_377, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شغلش", FA_EXC_PIECES_378, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شماست", FA_EXC_PIECES_379, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شمشیرش", FA_EXC_PIECES_380, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شنیدنش", FA_EXC_PIECES_381, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شوراست", FA_EXC_PIECES_382, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شومت", FA_EXC_PIECES_383, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("شیرینترش", FA_EXC_PIECES_384, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "شیطان\u{200C}اند",
        FA_EXC_PIECES_385,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "شیوه\u{200C}هاست",
        FA_EXC_PIECES_386,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("صاحبش", FA_EXC_PIECES_387, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("صحنه\u{200C}اش", FA_EXC_PIECES_388, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("صدایش", FA_EXC_PIECES_389, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("صددند", FA_EXC_PIECES_390, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "صندوق\u{200C}هاست",
        FA_EXC_PIECES_391,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "صندوق\u{200C}هایش",
        FA_EXC_PIECES_392,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("صورتش", FA_EXC_PIECES_393, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "ضروری\u{200C}اند",
        FA_EXC_PIECES_394,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("ضمیرش", FA_EXC_PIECES_395, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("طرفش", FA_EXC_PIECES_396, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("طلسمش", FA_EXC_PIECES_397, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("طوره", FA_EXC_PIECES_398, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عاشوراست", FA_EXC_PIECES_399, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عبارتند", FA_EXC_PIECES_400, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عزیزانتان", FA_EXC_PIECES_401, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عزیزانش", FA_EXC_PIECES_402, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عزیزش", FA_EXC_PIECES_403, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "عشرت\u{200C}طلبی\u{200C}اش",
        FA_EXC_PIECES_404,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("عقبیم", FA_EXC_PIECES_405, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("علاقه\u{200C}اش", FA_EXC_PIECES_406, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("علمیمان", FA_EXC_PIECES_407, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عمرش", FA_EXC_PIECES_408, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عمرشان", FA_EXC_PIECES_409, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عملش", FA_EXC_PIECES_410, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عملی\u{200C}اند", FA_EXC_PIECES_411, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عمویت", FA_EXC_PIECES_412, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عمویش", FA_EXC_PIECES_413, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عمیقش", FA_EXC_PIECES_414, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عواملش", FA_EXC_PIECES_415, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("عوضشان", FA_EXC_PIECES_416, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "غذایی\u{200C}شان",
        FA_EXC_PIECES_417,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "غریبه\u{200C}اند",
        FA_EXC_PIECES_418,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("غلامانش", FA_EXC_PIECES_419, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("غلطهاست", FA_EXC_PIECES_420, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("فراموشتان", FA_EXC_PIECES_421, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("فردی\u{200C}اند", FA_EXC_PIECES_422, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("فرزندانش", FA_EXC_PIECES_423, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("فرزندش", FA_EXC_PIECES_424, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("فرم\u{200C}هایش", FA_EXC_PIECES_425, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "فرهنگی\u{200C}مان",
        FA_EXC_PIECES_426,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("فریادشان", FA_EXC_PIECES_427, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "فضایی\u{200C}شان",
        FA_EXC_PIECES_428,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("فقیرشان", FA_EXC_PIECES_429, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("فوری\u{200C}شان", FA_EXC_PIECES_430, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ق.م", FA_EXC_PIECES_431, false, "FA_ABBR_EXC"),
    StaticWordException::unit("قائلند", FA_EXC_PIECES_432, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قائلیم", FA_EXC_PIECES_433, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قادرند", FA_EXC_PIECES_434, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قانونمندش", FA_EXC_PIECES_435, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قبلند", FA_EXC_PIECES_436, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قبلی\u{200C}اش", FA_EXC_PIECES_437, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قبلی\u{200C}مان", FA_EXC_PIECES_438, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قدریست", FA_EXC_PIECES_439, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قدمش", FA_EXC_PIECES_440, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قسمتش", FA_EXC_PIECES_441, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قضایاست", FA_EXC_PIECES_442, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قضیه\u{200C}شان", FA_EXC_PIECES_443, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قهرمانهایشان", FA_EXC_PIECES_444, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قهرمانیش", FA_EXC_PIECES_445, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("قومت", FA_EXC_PIECES_446, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("لازمه\u{200C}اش", FA_EXC_PIECES_447, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مأموریتش", FA_EXC_PIECES_448, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مأموریتم", FA_EXC_PIECES_449, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "مأموریت\u{200C}اند",
        FA_EXC_PIECES_450,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("مادرانشان", FA_EXC_PIECES_451, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مادرت", FA_EXC_PIECES_452, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مادرش", FA_EXC_PIECES_453, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مادرم", FA_EXC_PIECES_454, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ماست", FA_EXC_PIECES_455, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مالی\u{200C}اش", FA_EXC_PIECES_456, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ماهیتش", FA_EXC_PIECES_457, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مایی", FA_EXC_PIECES_458, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مجازاتش", FA_EXC_PIECES_459, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مجبورند", FA_EXC_PIECES_460, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("محتاجند", FA_EXC_PIECES_461, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("محرمم", FA_EXC_PIECES_462, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("محلش", FA_EXC_PIECES_463, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مخالفند", FA_EXC_PIECES_464, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مخدرش", FA_EXC_PIECES_465, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مدتهاست", FA_EXC_PIECES_466, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مدرسه\u{200C}ات", FA_EXC_PIECES_467, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مدرکم", FA_EXC_PIECES_468, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مدیرانش", FA_EXC_PIECES_469, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مدیونم", FA_EXC_PIECES_470, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "مذهبی\u{200C}اند",
        FA_EXC_PIECES_471,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("مرا", FA_EXC_PIECES_472, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مرادت", FA_EXC_PIECES_473, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مردمشان", FA_EXC_PIECES_474, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مردمند", FA_EXC_PIECES_475, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مردم\u{200C}اند", FA_EXC_PIECES_476, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مرزشان", FA_EXC_PIECES_477, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مرزهاشان", FA_EXC_PIECES_478, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مزدورش", FA_EXC_PIECES_479, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مسئولیتش", FA_EXC_PIECES_480, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مسائلش", FA_EXC_PIECES_481, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مستحضرید", FA_EXC_PIECES_482, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مسلمانم", FA_EXC_PIECES_483, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مسلمانند", FA_EXC_PIECES_484, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مشتریانش", FA_EXC_PIECES_485, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مشتهایمان", FA_EXC_PIECES_486, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مشخصند", FA_EXC_PIECES_487, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مشغولند", FA_EXC_PIECES_488, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مشغولیم", FA_EXC_PIECES_489, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مشهورش", FA_EXC_PIECES_490, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مشکلاتشان", FA_EXC_PIECES_491, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مشکلم", FA_EXC_PIECES_492, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مطمئنم", FA_EXC_PIECES_493, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "معامله\u{200C}مان",
        FA_EXC_PIECES_494,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("معتقدم", FA_EXC_PIECES_495, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("معتقدند", FA_EXC_PIECES_496, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("معتقدیم", FA_EXC_PIECES_497, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("معرفی\u{200C}اش", FA_EXC_PIECES_498, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("معروفش", FA_EXC_PIECES_499, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("معضلاتمان", FA_EXC_PIECES_500, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("معلمش", FA_EXC_PIECES_501, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("معنایش", FA_EXC_PIECES_502, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مغزشان", FA_EXC_PIECES_503, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مفیدند", FA_EXC_PIECES_504, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مقابلش", FA_EXC_PIECES_505, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مقاله\u{200C}اش", FA_EXC_PIECES_506, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مقدمش", FA_EXC_PIECES_507, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مقرش", FA_EXC_PIECES_508, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مقصدشان", FA_EXC_PIECES_509, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مقصرند", FA_EXC_PIECES_510, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مقصودتان", FA_EXC_PIECES_511, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ملاقاتهایش", FA_EXC_PIECES_512, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ممکنشان", FA_EXC_PIECES_513, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ممیزیهاست", FA_EXC_PIECES_514, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("منظورم", FA_EXC_PIECES_515, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("منی", FA_EXC_PIECES_516, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("منید", FA_EXC_PIECES_517, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مهربانش", FA_EXC_PIECES_518, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مهم\u{200C}اند", FA_EXC_PIECES_519, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مواجهند", FA_EXC_PIECES_520, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "مواجه\u{200C}اند",
        FA_EXC_PIECES_521,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "مواخذه\u{200C}ات",
        FA_EXC_PIECES_522,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("مواضعشان", FA_EXC_PIECES_523, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مواضعمان", FA_EXC_PIECES_524, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("موافقند", FA_EXC_PIECES_525, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("موجوداتش", FA_EXC_PIECES_526, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("موجودند", FA_EXC_PIECES_527, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("موردش", FA_EXC_PIECES_528, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("موضعشان", FA_EXC_PIECES_529, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("موظفند", FA_EXC_PIECES_530, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("موهایش", FA_EXC_PIECES_531, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("موهایمان", FA_EXC_PIECES_532, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("مویم", FA_EXC_PIECES_533, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ناخرسندند", FA_EXC_PIECES_534, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ناراحتیش", FA_EXC_PIECES_535, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "ناراضی\u{200C}اند",
        FA_EXC_PIECES_536,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("نارواست", FA_EXC_PIECES_537, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نازش", FA_EXC_PIECES_538, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نامش", FA_EXC_PIECES_539, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نامشان", FA_EXC_PIECES_540, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نامم", FA_EXC_PIECES_541, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نامه\u{200C}ات", FA_EXC_PIECES_542, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نامه\u{200C}ام", FA_EXC_PIECES_543, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ناچارم", FA_EXC_PIECES_544, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "نخست\u{200C}وزیری\u{200C}اش",
        FA_EXC_PIECES_545,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("نزدش", FA_EXC_PIECES_546, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نشانم", FA_EXC_PIECES_547, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "نظرات\u{200C}شان",
        FA_EXC_PIECES_548,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("نظرتان", FA_EXC_PIECES_549, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نظرش", FA_EXC_PIECES_550, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نظرشان", FA_EXC_PIECES_551, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نظرم", FA_EXC_PIECES_552, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نظرهایشان", FA_EXC_PIECES_553, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نفاقش", FA_EXC_PIECES_554, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نفرند", FA_EXC_PIECES_555, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نفوذیند", FA_EXC_PIECES_556, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "نقطه\u{200C}نظراتتان",
        FA_EXC_PIECES_557,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "نمایشی\u{200C}مان",
        FA_EXC_PIECES_558,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "نمایندگی\u{200C}شان",
        FA_EXC_PIECES_559,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("نمونه\u{200C}اش", FA_EXC_PIECES_560, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "نمی\u{200C}پذیرندش",
        FA_EXC_PIECES_561,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "نوآوری\u{200C}اش",
        FA_EXC_PIECES_562,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "نوشته\u{200C}هایشان",
        FA_EXC_PIECES_563,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit(
        "نوشته\u{200C}هایم",
        FA_EXC_PIECES_564,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("نکردنشان", FA_EXC_PIECES_565, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "نگاهداری\u{200C}شان",
        FA_EXC_PIECES_566,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("نگاهش", FA_EXC_PIECES_567, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نگرانم", FA_EXC_PIECES_568, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نگرشهایشان", FA_EXC_PIECES_569, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("نیازمندند", FA_EXC_PIECES_570, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("هدفش", FA_EXC_PIECES_571, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("همانست", FA_EXC_PIECES_572, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("همراهش", FA_EXC_PIECES_573, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("همسرتان", FA_EXC_PIECES_574, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("همسرش", FA_EXC_PIECES_575, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("همسرم", FA_EXC_PIECES_576, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("همفکرانش", FA_EXC_PIECES_577, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("همه\u{200C}اش", FA_EXC_PIECES_578, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("همه\u{200C}شان", FA_EXC_PIECES_579, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("همکارانش", FA_EXC_PIECES_580, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("هم\u{200C}نظریم", FA_EXC_PIECES_581, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("هنرش", FA_EXC_PIECES_582, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("هواست", FA_EXC_PIECES_583, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("هویتش", FA_EXC_PIECES_584, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "وابسته\u{200C}اند",
        FA_EXC_PIECES_585,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("واقفند", FA_EXC_PIECES_586, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("والدینشان", FA_EXC_PIECES_587, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "وجدان\u{200C}تان",
        FA_EXC_PIECES_588,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("وجودشان", FA_EXC_PIECES_589, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("وطنم", FA_EXC_PIECES_590, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("وعده\u{200C}اش", FA_EXC_PIECES_591, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("وقتمان", FA_EXC_PIECES_592, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("ولادتش", FA_EXC_PIECES_593, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پایانش", FA_EXC_PIECES_594, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پایش", FA_EXC_PIECES_595, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "پایین\u{200C}ترند",
        FA_EXC_PIECES_596,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("پدرت", FA_EXC_PIECES_597, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پدرش", FA_EXC_PIECES_598, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پدرشان", FA_EXC_PIECES_599, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پدرم", FA_EXC_PIECES_600, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پربارش", FA_EXC_PIECES_601, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پروردگارت", FA_EXC_PIECES_602, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پسرتان", FA_EXC_PIECES_603, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پسرش", FA_EXC_PIECES_604, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پسرعمویش", FA_EXC_PIECES_605, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "پسر\u{200C}عمویت",
        FA_EXC_PIECES_606,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("پشتش", FA_EXC_PIECES_607, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پشیمونی", FA_EXC_PIECES_608, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پولش", FA_EXC_PIECES_609, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "پژوهش\u{200C}هایش",
        FA_EXC_PIECES_610,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("پیامبرش", FA_EXC_PIECES_611, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پیامبری", FA_EXC_PIECES_612, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پیامش", FA_EXC_PIECES_613, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پیداست", FA_EXC_PIECES_614, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پیراهنش", FA_EXC_PIECES_615, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پیروانش", FA_EXC_PIECES_616, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "پیشانی\u{200C}اش",
        FA_EXC_PIECES_617,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("پیمانت", FA_EXC_PIECES_618, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("پیوندشان", FA_EXC_PIECES_619, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چاپش", FA_EXC_PIECES_620, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چت", FA_EXC_PIECES_621, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چته", FA_EXC_PIECES_622, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چرخ\u{200C}هایش", FA_EXC_PIECES_623, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چشمم", FA_EXC_PIECES_624, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چشمهایش", FA_EXC_PIECES_625, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چشمهایشان", FA_EXC_PIECES_626, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چمنم", FA_EXC_PIECES_627, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چهره\u{200C}اش", FA_EXC_PIECES_628, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "چکاره\u{200C}اند",
        FA_EXC_PIECES_629,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("چیزهاست", FA_EXC_PIECES_630, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چیزهایش", FA_EXC_PIECES_631, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چیزیست", FA_EXC_PIECES_632, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("چیست", FA_EXC_PIECES_633, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کارش", FA_EXC_PIECES_634, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کارشان", FA_EXC_PIECES_635, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کارم", FA_EXC_PIECES_636, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کارند", FA_EXC_PIECES_637, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کارهایم", FA_EXC_PIECES_638, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کافیست", FA_EXC_PIECES_639, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "کتابخانه\u{200C}اش",
        FA_EXC_PIECES_640,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("کتابش", FA_EXC_PIECES_641, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کتابهاشان", FA_EXC_PIECES_642, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کجاست", FA_EXC_PIECES_643, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کدورتهایشان", FA_EXC_PIECES_644, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کردنش", FA_EXC_PIECES_645, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "کرم\u{200C}خورده\u{200C}اش",
        FA_EXC_PIECES_646,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("کشش", FA_EXC_PIECES_647, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کشورش", FA_EXC_PIECES_648, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کشورشان", FA_EXC_PIECES_649, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کشورمان", FA_EXC_PIECES_650, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کشورهاست", FA_EXC_PIECES_651, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "کلیشه\u{200C}هاست",
        FA_EXC_PIECES_652,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("کمبودهاست", FA_EXC_PIECES_653, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کمتره", FA_EXC_PIECES_654, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کمکم", FA_EXC_PIECES_655, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کنارش", FA_EXC_PIECES_656, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کودکانشان", FA_EXC_PIECES_657, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کوچکش", FA_EXC_PIECES_658, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کیست", FA_EXC_PIECES_659, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("کیفش", FA_EXC_PIECES_660, false, "FA_CLITIC_EXC"),
    StaticWordException::unit(
        "گذشته\u{200C}اند",
        FA_EXC_PIECES_661,
        false,
        "FA_CLITIC_EXC",
    ),
    StaticWordException::unit("گرانقدرش", FA_EXC_PIECES_662, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گرانقدرشان", FA_EXC_PIECES_663, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گردنتان", FA_EXC_PIECES_664, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گردنش", FA_EXC_PIECES_665, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گرفتارند", FA_EXC_PIECES_666, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گرفتنت", FA_EXC_PIECES_667, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گروهند", FA_EXC_PIECES_668, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گروگانهایش", FA_EXC_PIECES_669, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گریمش", FA_EXC_PIECES_670, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گفتارمان", FA_EXC_PIECES_671, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گلهایش", FA_EXC_PIECES_672, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گلویش", FA_EXC_PIECES_673, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گناهت", FA_EXC_PIECES_674, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گوشش", FA_EXC_PIECES_675, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گوشم", FA_EXC_PIECES_676, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("گولش", FA_EXC_PIECES_677, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("یادتان", FA_EXC_PIECES_678, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("یادم", FA_EXC_PIECES_679, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("یادمان", FA_EXC_PIECES_680, false, "FA_CLITIC_EXC"),
    StaticWordException::unit("یارانش", FA_EXC_PIECES_681, false, "FA_CLITIC_EXC"),
];

/// Evaluates spaCy `LIKE_NUM` for Persian (`fa`).
#[must_use]
pub fn fa_like_num(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let compact: String = text
        .chars()
        .filter(|&c| !matches!(c, ',' | '.' | '\u{060C}' | '\u{066B}' | '/'))
        .collect();
    if compact.is_empty() {
        return false;
    }
    if compact.chars().all(char::is_numeric) {
        return true;
    }
    FA_NUM_WORDS.binary_search(&compact.as_str()).is_ok()
        || FA_ORDINAL_WORDS.binary_search(&compact.as_str()).is_ok()
}
