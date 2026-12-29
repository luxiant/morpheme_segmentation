# morpheme_segmentation 아키텍처 정본

> **Scope:** `morpheme_segmentation` 워크스페이스의 설계 불변식, 내부 6계층(`L0`~`L5`) 모듈 경계, 5단계 비파괴 분절 파이프라인, 외부 의존성 격리 규칙 및 이연 범위를 기록합니다.
> **Audience:** 메인테이너 및 설계·실행 에이전트 (`Internal (Korean)`)

## 1. System Scope and Design Invariants

`morpheme_segmentation`(패키지명 및 라이브러리 식별자 `morpheme_segmentation`, 현행 버전 `1.0.0`, 목표 배포 버전 `v1.1.0`)은 59개 언어군(60개 정식 ISO 피처: 현재 46개 활성 언어군 · 47개 활성 ISO 코드 + 이연 `O-5` 13개 인도 지정어)의 비신경망 규칙·사전·격자 기반 단어 및 형태소 분절기를 제공하는 독립 순수 안전 Rust 크레이트이며, 외부 분절기를 교체 장착할 수 있는 `spacy-resf` v1.x 파이프라인에 플러그형 `L5` 브리지 어댑터(`"morpheme_segmentation.SegmenterTokenizer.v1"`)로 결합됩니다 (`DQ-81`, `DQ-87`). 본 크레이트는 다음 네 가지 전역 설계 불변식을 모든 모듈과 빌드 타깃에 강제합니다.

1. **소스 코드 Apache-2.0 경계, 내장 사전 분리 귀속 및 GPL·비상업 자산 격리 (`F-1`, `DQ-1`, `DQ-4`, `DQ-5`, `DQ-37`, `DQ-48`, `DQ-58`, `DQ-63`~`DQ-65`, `DQ-70`~`DQ-72`, `DQ-76`~`DQ-78`, `DQ-88`)**: 모든 Rust 소스 코드는 `Apache-2.0` 라이선스를 따르며, 순수 `MIT` 라이선스인 `spacy-resf` 코어 크레이트를 단방향으로만 참조합니다. 기본 내장 사전(`bundled-dicts`, 총 14종)에는 언어당 비압축 크기 `2 MiB` 이하이면서 출처가 투명한 `Apache-2.0`, `MIT`, `BSD`, `CC0-1.0`, `CC BY 4.0`, `CC BY-SA 4.0` 독립 어휘 데이터만 허용하며, 이에 맞추어 패키지 SPDX 라이선스 식을 `Apache-2.0 AND CC-BY-4.0 AND CC-BY-SA-4.0`으로 표기하고 `LICENSE`·`NOTICE`·`README.md`에 코드와 사전 데이터의 라이선스를 분리 고지합니다 (`6-1`에서 추가된 인도어 규칙·음절·패러다임 모듈은 신규 `.zlib` 내장 사전을 추가하지 않고 `MIT` 및 `CC BY-SA 4.0` 귀속 정적 규칙과 `BoundedResourceLoader` 런타임 로더만 사용합니다). `AGPL-3.0`, `GPL-3.0`, `LGPL` 계열 코드나 사전(`HebMorph`, `hspell`, `PyArabic`, `AraMorph`, `calima-msa-r13`, `emMorph`, `Omorfi`, `VnCoreNLP`, 카피레프트 인도어 FST 문법 포함), `2 MiB` 상한을 초과하는 위키백과 표제어·전개 사전(`Open Korean Text` `wikipedia_title_nouns.txt`, `JUMAN 7.0` `wikipediadic/Wikipedia.dic`, `mecab-ipadic`, `mecab-jumandic`, `SudachiDict`), 그리고 `CC BY-NC-SA` 또는 `VLSP 2013` 파생 자산처럼 비상업·독점 제약이 걸린 데이터는 절대로 내장하지 않고 순수 Rust 클린룸 알고리즘과 런타임 외부 리소스 로더(`BoundedResourceLoader`)로 격리합니다.
2. **비-ML 규칙 기반 실행 및 결정론적 정수 점수 산출 (`F-2`, `DQ-6`, `DQ-7`, `DQ-34`, `DQ-36`, `DQ-51`, `DQ-52`, `DQ-56`, `DQ-62`, `DQ-63`, `DQ-69`, `DQ-70`, `DQ-76`~`DQ-78`, `DQ-89`, `DQ-91`)**: 신경망 가중치 추론(`UrduHack` `SentencePiece` `wtk.py` 포함), 통계 형태소 모호성 해소 및 비지도 분절 모델(`Zemberek` `model_15k_v25.bin` 및 `indic_nlp_library`의 `Morfessor` 통계 모델 포함), 런타임 학습기(`MeCab` `lbfgs.cpp`·`learner*.cpp` 등), 통계 은닉 마르코프 모델(`finalseg` HMM 및 `Hazm` 통계 태거), 확률 샘플링을 영구히 배제합니다. 모든 분절 경로 평가는 정적 규칙, `112 × 38` 정적 음운 비트벡터 테이블(`orthographic_syllabify`), 사전 조회, 유계 깊이·분기·호환성 행렬·형태통사 접미 슬롯 탐색, `.hfstol` `f32` 가중치의 적재 시점 고정소수점 `i64` 양자화(`HFSTOL_WEIGHT_SCALE = 1_000_000`), 이진 비트 정규화와 순수 정수 홀수차 급수로 계산한 `Q40`(`1_i64 << 40`) 고정소수점 자연로그 점수, 배율 `10,000` 고정소수점 `i64` 프로파일 DP(`HeuristicProfileScorer`), 금지 전이 센티널 페널티(`PROHIBITED_EDGE_PENALTY = 1_000_000_000`) 및 `(w_conn, w_morph)` 가중치를 통합한 단일 비터비 점화식(`StaticMatrixScorer`), 고정소수점 밀리 단위 `i64` 규칙 패러다임 우선순위(`HindiMorphAnalyzer`), 그리고 부동소수점 없는 자릿수 이동 상태기계(`NumericParser`) 등 순수 정수 연산만을 사용하여 운영체제와 스레드 수에 무관하게 동일한 입력에 대해 바이트 단위로 동일한 출력을 보장합니다.
3. **비파괴 원문 오프셋 보존 (`F-3`, `DQ-10`, `DQ-33`, `DQ-47`, `DQ-57`, `DQ-58`, `DQ-63`~`DQ-65`, `DQ-69`, `DQ-70`, `DQ-77`, `DQ-78`, `DQ-90`, `DQ-91`, `DQ-93`)**: 인도 14개 스크립트 단조 정규화(`IndicScriptNormalizer`: 말라얄람 구형 3코드포인트 `ZWJ` 칠루 `9B -> 3B` 선축약, 오디아 두 부분 종속 모음 `\u{0B47}\u{0B56} -> \u{0B48}` 정칙화, 아삼어 `ৰ`/`ৱ` 보존, 신디어 `U+06AA` 및 카슈미르어 `U+0620`·`U+065F` 음소 보존, 공백 확장 및 어말 모음 절삭 전면 배제), 브라흐미 9블록·올치키·메이테이 마예크(`U+ABEC`/`U+ABED` 포함) 결합 부호 비절단 `ScriptChunker`, 발음부호(`Niqqud`, `Tashkeel`)·일반 `Tatweel` 제거, 히브리어·아랍·페르시아·우르두 표현형 이체자 단조 치환, 터키어 로케일 대소문자 접기(`İ <-> i`, `I <-> ı`), 융합 정관사(`בבית`, `للكتاب`), 핀란드어 부정 축약(`ettemme`), 헝가리어 이중자음 동화(`kézzel`, `busszal`), 한국어 구어체 종성 융합·반복자·종성 `ㄴ` 서술격 조사 복원(`입니닼ㅋㅋㅋㅋ`, `오노딘가`), 일본어 `Sudachi` 3단 단조 정규화, `ZWNJ`(`\u{200C}`) 치환, 전각·반각 치환이나 개행 청킹 및 3단 분절 입도 투영이 개입하더라도 Stage 1 공백 삽입을 금지하고 원자적 UTF-8 코드포인트 역투영(`project_pieces_atomically`, 후속 `6-2` 인도어 모음 융합 산디의 단일 원자적 원문 스팬 + `sub_morphemes` 역투영 경계 포함)으로 연속·비공백 슬라이스만 방출하여 모든 토큰이 원문 문자 경계로 역투영되며, 빈 토큰 에러(`E031`) 없이 `Doc::text() == input` 불변식을 항상 충족합니다.
4. **순수 안전 Rust, 공개 API 표면 동결, 무잠금 동시성 및 경계 입출력 (`F-4`, `DQ-11`, `DQ-34`, `DQ-47`, `DQ-62`, `DQ-69`, `DQ-72`, `DQ-76`, `DQ-78`, `DQ-83`, `DQ-86`, `DQ-89`)**: 모든 크레이트에 `#![deny(unsafe_code)]`, `missing_docs = "deny"`, `broken_intra_doc_links = "deny"`와 `edition = "2024"`(`rust-version = "1.95"`) 안정 도구 체인을 강제하며, `src/langs/*/*_lex.rs`(`src/langs/a/hi_lex.rs` 포함) 내부 사전·보조 테이블과 헬퍼를 `pub(crate)` 이하 가시성으로 격리하여 SemVer `1.x` 공개 API 표면을 보호합니다. 공유 사전과 규칙·FST·연접 행렬 테이블은 `OnceLock` 및 불변 `Arc` 슬라이스로 적재하여 무잠금 `Send + Sync` 동시 추론을 보장하고, 해시 순회 비결정성을 막기 위해 `BTreeMap`·`BTreeSet`을 사용하며, 모든 입력과 외부 리소스(`HindiMorphOptions::user_stem_lexicon_path` 포함)·정적 사전 번들·`.hfstol` 바이너리·압축 해제 경로에 `SegmenterLimits` 상한을 적용합니다.

### 명시적 영구 제외 대상 (`rejected`)

- 크레이트 배포 라이선스로 `LGPL` 또는 `GPL`을 채택하는 방안 (`rej:copyleft-crate-license`)
- GPL 계열 카피레프트(`HebMorph`, `PyArabic`, `emMorph`, `Omorfi`, `VnCoreNLP`) 및 비상업·독점 파생(`CC BY-NC-SA`, `VLSP 2013` 파생 `Model.RDR`·`VnVocab`) 자산과 `2 MiB` 초과 대형 코퍼스의 직접 번들링 (`rej:copyleft-noncommercial-bundling`)
- 신경망 토크나이저(`SentencePiece` 포함), 동적 기계 학습 모델 및 `C++` `lbfgs` 학습기 편입 (`rej:neural-and-dynamic-ml`)
- `unsafe` 메모리 매핑(`mmap`) 기반 사전·FST 파일 로더 (`rej:unsafe-mmap-loader`)
- `indic_nlp_library`의 `Morfessor` 확률 통계 형태소 모델 및 카피레프트·비상업 라이선스 인도어 FST 자산 내장 (`rej:indic-morfessor-and-copyleft-fst`)

## 2. Workspace and Layer Hierarchy

저장소 루트는 배포 대상 라이브러리 크레이트(`morpheme_segmentation` `v1.0.0`, 내장 압축 사전 `resources/*.zlib` 14종 및 자립 실행 예제 `examples/*.rs` 3종 포함)와 비배포 자동화 크레이트(`crates/xtask`)를 함께 포함하는 Cargo 워크스페이스(`resolver = "3"`)로 구성됩니다 (`DQ-2`, `DQ-16`, `DQ-81`, `DQ-84`, `DQ-85`).

```text
Workspace Root (Cargo.toml, resolver = "3")
├── morpheme_segmentation (src/lib.rs, examples/{basic_segmentation,morpheme_granularity,pipeline_integration}.rs, resources/{th_words,zh_dict_small,vi_words,id_words,tl_words,fa_words,ur_words,he_words,ar_words,tr_words,fi_words,hu_words,ko_words,ja_words}.zlib)
│     └── L5: bridge (doc_builder, tokenizer, extensions, registry ["morpheme_segmentation.SegmenterTokenizer.v1", BlankOptions::hindi_morph_options])
│           └── L4: langs (60-ISO catalog across 59 language families: 46 active families / 47 active ISO codes [32 Archetype A + 10 Archetype B + 3 Archetype C + 2 Archetype D] + 13 deferred O-5 Indic codes; resolve_segmenter_lang_alias; *_lex.rs crate-private)
│                 └── L3: engines (RawSegmenter::chunk_ranges, rule_pack, affix_fst, trie_dag, morph_lattice)
│                       └── L2: lexicon (SafeDoubleArrayTrie, PrefixMatchIter, FstRuntime [.hfstol + 6 FlagDiacritics], BoundedResourceLoader)
│                             └── L1: span, norm, chunk (RawSubMorpheme, RawMorphemeSpan [with tag], NormalizedView, IndicScriptNormalizer, orthographic_syllabify, line_chunk_ranges, multi-script ScriptChunker)
│                                   └── L0: limits, diag (SegmenterLimits, ExplainStep)
└── crates/xtask (crates/xtask/src/main.rs, publish = false)
      └── Pure-Rust RFC 8259 ledger validator (check-ledger), 6-stage CI runner (ci) & 5-stage release gate (release-check)
```

내부 `src/` 모듈은 하위 계층에서 상위 계층으로의 역참조가 없는 6계층(`L0`~`L5`) 단방향 비순환 구조를 따르며, `L0`부터 `L3`까지의 코어 알고리즘 계층은 `spacy_language::Language` 오케스트레이터에 의존하지 않도록 격리됩니다 (`DQ-9`).

| 계층 | 모듈 경로 | 단일 책임 | 허용 의존성 경계 |
| --- | --- | --- | --- |
| `L0` | `src/limits.rs`, `src/diag.rs` | 입력·리소스·사전 항목·격자 간선 상한(`SegmenterLimits`) 검증 및 `explain()` 진단 레코드(`ExplainStep`) 포맷팅 | `std`, `spacy_infra::error` |
| `L1` | `src/span.rs`, `src/norm.rs`, `src/chunk.rs` | 원문 바이트 스팬(`RawMorphemeSpan`, 세분 품사 `tag` 슬롯 포함) 및 하위 형태소(`RawSubMorpheme`) 단조성 검증, 구간별 단조 정규화 뷰(`NormalizedView`) 역투영, 14개 인도 스크립트 단조 정규화(`IndicScriptNormalizer`, `indic_normalize_view`), `112 × 38` 정적 음운 비트벡터 기반 아부기다 음절 분절(`orthographic_syllabify`), 공용 개행 경계 청킹(`line_chunk_ranges`, `NonEmptyLines`) 및 브라흐미 9블록·올치키·메이테이 마예크 결합 부호를 보존하는 선형 시간 스크립트 청킹(`ScriptChunker`) | `L0`, `spacy_infra`, `spacy_core::Pos` |
| `L2` | `src/lexicon/{mod,trie,fst,loader}.rs` | 불변 `Arc` 기반 `SafeDoubleArrayTrie`와 무할당 전방 접두사 반복자(`PrefixMatchIter`), 순수 Rust `.hfstol` 바이너리(`HFST_OL`/`HFST_OLW`) 파서·`FlagDiacriticOperation` 6종(`P, N, R, D, C, U`)·`i64` 가중치 양자화를 갖춘 `FstRuntime`, 스트리밍 상한 강제 `BoundedResourceLoader` | `L0`~`L1`, `spacy_infra` |
| `L3` | `src/engines/{mod,rule_pack,affix_fst,trie_dag,morph_lattice}.rs` | `RawSegmenter`(`chunk_ranges` 상위 청킹 훅 포함), `SegmentationGranularity`, Stage 0~3 드라이버, `RulePackSpec`·`MorphParadigmAnalyzer`, 아키타입 B 공통 `WordPunctScanner`·`AnalyzedWord` 3단 투영기·서브엔진 B1 `AffixRuleMachine`·서브엔진 B2 `CliticCompatibilityEngine`(외부 BAMA 6종 및 ALMORGEANA `.db` 로더 포함)·서브엔진 B3 `MorphotacticFstEngine`(4종 `FstAnalysisFormat` 어댑터 포함)·단조 `RtlCharNormalizer`, `TrieDagEngine` 3종 솔버·`ScrdrTree`, 아키타입 D 유계 `MorphLattice`·금지 전이 센티널(`PROHIBITED_EDGE_PENALTY`)을 포함한 듀얼 `i64` 스코어러(`HeuristicProfileScorer`, `StaticMatrixScorer`)·Sudachi 경계 지시어 호환 `CharCategoryOovProvider`·경로 재작성 패스(`NumericParser`, `JoinNumericPass`, `JoinKatakanaOovPass`)·`JapaneseSplitMode`(`A`/`B`/`C`)·외부 MeCab/`mecab-ko`/UniDic/Sudachi CSV 정적 사전 로더(`StaticLatticeDictionary`)·원자적 역투영(`project_pieces_atomically`) | `L0`~`L2`, `spacy_infra`, `spacy_core`, `spacy_language::{defaults, tokenizer::SpecialCaseToken}` (`Language` 의존 금지) |
| `L4` | `src/langs/mod.rs`, `src/langs/a/{*.rs,hi_lex.rs}`, `src/langs/b/{mod,ar,ar_lex,fa,fa_lex,fi,fi_lex,he,he_lex,hu,hu_lex,id,id_lex,tl,tl_lex,tr,tr_lex,ur,ur_lex}.rs`, `src/langs/c/{mod,th,th_lex,zh,zh_lex,vi,vi_lex}.rs`, `src/langs/d/{mod,ko,ko_lex,ja,ja_lex}.rs` | 59개 언어군(60개 정식 ISO 코드) 정적 카탈로그(`LANGUAGE_CATALOG`), 46개 활성 언어군 · 47개 활성 ISO 코드(아키타입 A 32개 [`as`, `gu`, `hi`, `mr`, `ne`, `or`, `pa` 포함] + 아키타입 B 10개 + 아키타입 C 3개 + 아키타입 D 2개 `ko`, `ja`) 및 이연 `O-5` 13개 인도 지정어 등록, 15개 `*_lex.rs` 내부 사전·보조 심볼 `pub(crate)` 비공개 격리(`DQ-83`, `DQ-86`), 인도어 18개 3자 별칭을 통합한 `resolve_segmenter_lang_alias`, 이연(`Unimplemented { deferred_id: "O-5" }`)·무사전(`Config`)·비활성(`E048`) 에러 라우팅 | `L0`~`L3`, `spacy_infra`, `spacy_core::{attrs, lex_attrs}`, `spacy_language::defaults`, `spacy_rules::{builtin_language_spec, resolve_lang_alias}` |
| `L5` | `src/bridge/{mod,doc_builder,tokenizer,extensions,registry}.rs`, `src/lib.rs` | Stage 4 `build_lossless_doc`(`TokenMut::set_tag_str` 세분 품사 투영 포함), 플러그형 `SegmenterDocTokenizer`(`DocTokenizer`), `@tokenizers` 팩토리 `"morpheme_segmentation.SegmenterTokenizer.v1"`(`SEGMENTER_TOKENIZER_FACTORY`), `Token._.morphemes` 및 `HindiMorphOptions` 최상위 `lemma`·UD `Morphology` 동시 투영, `SegmenterLanguageSpec` 어휘 속성·`WritingSystem` 바인딩, `BlankOptions`(`hindi_morph_options` 및 `japanese_options`~`vietnamese_options` 직접 장착 포함) 및 `blank`·`blank_with_options` 파사드 | `L0`~`L4`, `spacy_infra`, `spacy_core`, `spacy_language`, `spacy_rules` |

## 3. Core Data Model, Pipeline Flow, and Error Model

### 3.1 아키타입 A 규칙 컴파일 경계 및 아키타입 B~D 5단계 비파괴 분절 파이프라인 (`DQ-10`, `DQ-20`~`DQ-79`)

본 크레이트는 언어군 특성에 따라 두 가지 실행 경계를 제공합니다.

1. **아키타입 A 정적 규칙 컴파일 및 기본 `Tokenizer` 연동 (`DQ-20`~`DQ-23`, `DQ-26`~`DQ-29`, `DQ-89`, `DQ-93`)**:
   - 공백·접사 정규식·특수 예외 기반 32개 활성 언어(기존 25개 + 인도아리아어 7종 `hi`, `mr`, `gu`, `pa`, `or`, `as`, `ne`)는 `RulePackSpec::into_defaults(&self) -> Result<LanguageDefaults>`를 통해 언어 중립 기본값 위에 구두점 프리셋(`BasePunctuationPreset`), 기본 예외 제외 술어(`exclude_base_exception`), 접두·접미·중접 정규식, 정적 예외 테이블, 불용어, 정규화 예외, `LIKE_NUM` 및 `IS_CURRENCY` 술어를 결정론적으로 조립하며, 영어(`en`)는 `spacy_rules::builtin_language_spec("en")`에 직접 위임합니다. 인도아리아어 7종은 각 브라흐미 스크립트의 자모·종속 모음·결합 부호 범위를 접미·중접 문자 클래스에 명시하여 결합 부호 절단 없이 종속 모음 뒤 어말 마침표(`"છે."` -> `["છે", "."]`)와 단일·이중 단다(`।`/`॥`)를 일관되게 분리하며, 기능어를 훼손하는 접미 절단 스템머를 기본 `NORM`에 바인딩하지 않습니다.
   - 러시아어(`ru`)·우크라이나어(`uk`)용 외부 패러다임 분석기 훅(`MorphParadigmAnalyzer`), 라틴어(`LatinEncliticOptions`), `IndicScriptNormalizer`로 무파괴 위임되는 벵골어(`bn_normalize_view`), 그리고 원문 어절 바이트 스팬 분할 없이 명사·동사·폐쇄류·파생 어근과 UD `Morphology` 및 `Token._.morphemes` 후보 열을 함께 복원하는 힌디어 `HindiMorphOptions`(`HindiMorphAnalyzer`, `BoundedResourceLoader` 기반 외부 사용자 어간 사전 지원)를 제공합니다.
   - 후속 `6-2`에서 편입될 인도계 아키타입 B 역산디·교착 분절기 5종(`sa`, `ta`, `ml`, `te`, `kn`)은 외부 크레이트를 `Cargo.toml`에 추가하지 않고 순수 안전 Rust 내재 이식으로만 구현하며, 모음 융합 산디(`आ`/`ए`/`ओ` 등 단일 원문 자모 내부 경계)는 겹치거나 비정렬된 스팬으로 쪼개지 않고 단일 원자적 원문 바이트 스팬과 `sub_morphemes` 메타데이터로만 역투영합니다.
2. **아키타입 B 공통 접사·호환성 행렬·FST·RTL 파이프라인 및 9개 언어군 전수(`ar`, `fa`, `fi`, `he`, `hu`, `id`/`ms`, `tl`, `tr`, `ur`) (`DQ-46`~`DQ-66`)**:
   - 아키타입 B 분절기는 `L1` 공용 `line_chunk_ranges`로 개행 경계만 분할한 뒤, 백트래킹 정규식 없는 `WordPunctScanner`로 URL·이메일, 라틴·페르시아·아랍-인도 숫자, 언어별 약어·축약 예외(`StaticWordException`), 어절 내부 `ZWNJ`·하이픈 중첩어·아포스트로피·히브리어 `Gershayim`/`Geresh` 약어 기호(`preserve_hebrew_gershayim_geresh`)와 라틴/RTL·숫자/문자 전이 경계를 결정론적으로 스캔합니다 (`DQ-47`, `DQ-57`).
   - 각 어절은 `MorphemeRole`(`Proclitic`, `Prefix`, `Infix`, `Redup`, `Stem`, `Suffix`, `Enclitic`, `Punct`, `Symbol`)을 부여한 `AnalyzedWord`로 분석된 뒤 `project_analyzed_word`를 통해 3단 입도로 투영됩니다: `WordWithMorph`에서는 어절 단일 스팬과 `sub_morphemes` 기록을 유지하고, 기본 `CliticSplit`에서는 연속·비공백 바이트 범위를 지닌 `Proclitic`/`Enclitic`만 독립 토큰으로 분할하며, `MorphemeSplit`에서는 연속 `Prefix`/`Suffix`까지 분할하되 타갈로그어 `-um-`/`-in-` 같은 비연속 `Infix`는 어간 스팬에 유지하고 `sub_morphemes`로만 기록하여 빈 토큰(`E031`)을 원천 차단합니다 (`DQ-47`).
   - 말레이·인도네시아어(`MalayIndonesianSegmenter`, `id`·`ms` 공유)는 `Sastrawi`의 `DontStemShortWord`, `PrecedenceAdjustmentSpecification`, 불변화사·소유 후접어·파생 접미사(`-is|-isme|-isasi|-i|-kan|-an`), 38개 방문자 그룹·58개 접두사 규칙(`1a`~`42`), `LoopPengembalianAkhiran`, 하이픈 중첩어 어근 검증을 완전 이식하고, 기본 `CliticSplit`에서 어근 검증된 `ku-|kau-`, `-ku|-mu|-nya`, `-lah|-kah|-tah|-pun`만 분리하며 `id`와 `ms` 고유 어휘 테이블을 각각 바인딩합니다 (`DQ-49`).
   - 타갈로그어(`TagalogAffixSegmenter`, `tl`)는 클린룸 유계 BFS 탐색(`max_strip_depth = 6`, `max_branch_candidates = 64`)으로 초점·상 접두사, `maN-/naN-/paN-` 비음동화 복원, CV 및 하이픈 중첩 복원, 비연속 중접사(`-um-`, `-in-`), 접미사(`-han/-an`, `-hin/-in` 및 `d/r`·`u/o` 복원)와 `spaCy` 축약 예외 9종(`tayo'y`, `sa'yo`, `ano'ng` 등 `NORM` 보존)을 처리합니다 (`DQ-50`).
   - 페르시아어(`PersianHazmSegmenter`, `fa`)는 Stage 1 단조 RTL 정규화(`"﷽"` 다중 단어 확장 및 공백 삽입·삭제 배제, 어절 내부 `ZWNJ` 복원 포함) 위에 `Hazm` `Conjugation` 동사 활용 역매핑(`می‌روم` -> `رفت#رو`), 명사 복수·비교급·에자페 어간 복원, 어간 검증 결합 대명사·계사 후접어 분리, 외부 전체 `words.dat` 로더 및 RTL `WritingSystem`을 결합합니다 (`DQ-51`).
   - 우르두어(`UrduSegmenter`, `ur`)는 `SentencePiece` 모델을 배제하고 Stage 1 단조 문자·결합자·발음부호 정규화(공백 삽입 금지) 위에 숫자·영문 무공백 전이 분할(`20فیصد`, `Aliyaنے`), `WORDS_SPACE` 다중 어절 매핑(`کردیا`, `جارہاہے`), 어간 검증 및 사격 부정사 가드를 거친 비연결자 직후 후치사·조동사·접속사(`18`종) 비공백 연속 스팬 분할과 RTL `WritingSystem`을 수행합니다 (`DQ-52`).
   - 히브리어(`HebrewSegmenter`, `he`)는 AGPL-3.0 `HebMorph`/`hspell`을 완전히 배제하고 Stage 1 단조 `Niqqud`·억양 기호 제거 및 표현형 합자 치환, `Gershayim`/`Geresh` 약어 보존(`צה"ל`, `בצה"ל`, `רה"מ`, `צ'ופצ'יק`, `ג׳`), 클린룸 `מש״ה וכל״ב` 4슬롯 순차 상태기계, 2계층 Wiktionary 트라이(`#STEMS` `70,770`개 + `#POSSESSED` `39,901`개), 융합 정관사 무손실 연속 스팬 분할(`בבית` -> `"ב"` + `"בית"`, `Definite=Def`), 선택적 소유 대명사 후접어 분리(`HebrewOptions::split_possessive_suffixes`) 및 RTL `WritingSystem`을 수행합니다 (`DQ-57`).
   - 아랍어(`ArabicSegmenter`, `ar`)는 GPL `PyArabic`·`AraMorph`·`calima-msa-r13`을 완전히 배제하고 서브엔진 B2 `CliticCompatibilityEngine`(`SafeDoubleArrayTrie` 3종 + 정렬 `(u16, u16)` 쌍 기반 `TableAB`·`TableBC`·`TableAC` 3단 호환성 행렬 + 어절당 `64`후보 `i64` 우선순위 랭커) 위에 NYUAD `camel_morph_msa_v1.0.db`(`CC BY 4.0`) 정제 사전, Stage 1 `Tashkeel`·일반 `Tatweel` 제거(단어 경계의 보호 약어 `16`종 보존), `14كم` 숫자·단위 분할, `UD_Arabic-PADT` 관례에 맞춘 기본 `CliticSplit`(`ال-` 부착 유지 및 `للكتاب` -> `"ل"` + `"لكتاب"` [`norm_="الكتاب"`] 무손실 분할, `split_definite_article: true` 옵션 지원), 외부 표준 BAMA 6종 파일(Buckwalter 디코딩 포함) 및 ALMORGEANA `.db` 스트리밍 로더와 RTL `WritingSystem`을 결합합니다 (`DQ-56`, `DQ-58`).
   - 튀르키예어(`TurkishSegmenter`, `tr`)는 서브엔진 B3 `MorphotacticFstEngine` 위에 `Zemberek-NLP`(`Apache-2.0`) 9개 `.dict` 파일 전량과 특수 어근 5건을 담은 `95,901`항목 내장 사전(`model_15k_v25.bin` 통계 모델 배제), 터키어 로케일 대소문자 접기(`İ <-> i`, `I <-> ı`), 2원·4원 모음조화(`InverseHarmony`), 어말 무성 파열음 유성화·어중 모음 탈락·자음 중첩·진행형 모음 탈락·`CompoundP3sgRoot` 복원, 아포스트로피(`'`/`’`) 및 무아포스트로피 숫자·약어 굴절(`İstanbul'dan`, `1914'teki`, `Ank.'da`, `-4ten`, `2nci`) 단일 토큰 보호(`split_apostrophe_case: true` 지원), 다어절 `NORM` 예외 4건을 포함한 약어 143건 및 선택적 외부 `.dict`·`.hfstol`(`TrMorphTagged`) 로더를 결합합니다 (`DQ-62`, `DQ-63`).
   - 핀란드어(`FinnishSegmenter`, `fi`)는 GPL-3.0 `Omorfi`를 완전히 배제하고 Kotus `Nykysuomen sanalista 2024`(`CC BY 4.0`) 고유 표제어 `104,263`개 전량(`104,363`개 패러다임 조합)을 담은 내장 사전, 전설/후설 모음조화, Kotus 정량·정성 자음교체(`*`, `*A`~`*M`), 명사 15격·소유 접미사 및 동사 인칭·시제 어미 박리, 유계 2단 복합어 분해, 하이픈 복합어(`1700-luvulle`, `taide-elokuva`)·콜론 격변화(`VTT:ssa`, `EU:n`, `14:s`) 단일 토큰 보호, `spaCy` 부정 축약 140건(`ettemme` -> `ett`[`NORM="että"`] + `emme`)과 어간 검증 후접 불변화사(`-kin`, `-kaan/-kään`, `-ko/-kö`, `-han/-hän`, `-pa/-pä`, `-s`) 분리 및 외부 `.hfstol`(`OmorfiBracketed`) 로더를 결합합니다 (`DQ-62`, `DQ-64`).
   - 헝가리어(`HungarianSegmenter`, `hu`)는 GPL-3.0 / `CC BY-NC-SA 4.0` `emMorph`를 완전히 배제하고 Wiktionary(`CC BY-SA 4.0`) 3섹션 내장 사전(`#LEMMAS` `35,845`개 + `#OBLIQUE` `783`쌍 + `#FORMS` `33,068`쌍), 3원 모음조화, 어말 모음 장음화(`á->a`, `é->e`) 및 이중자음(`sz, zs, cs, gy, ly, ny, ty, dz`) 인식 `-val/-vel`·`-vá/-vé` 완전 자음 동화 복원(`kézzel -> kéz`, `busszal -> busz`, `királlyal -> király`), 각도·온도·날짜·통화 하이픈 격결합(`99°-ben`, `100°C-ben`, `2026-ban`, `-0,99%-ben`, `5$-ban`) 보호, 소문자 어절·`)` 뒤 의문 접어 `-e`(`tudod-e`, `Lakik-e`, `(lakik)-e`) 분리, 클린룸 `hu_like_num` 및 외부 `.hfstol`(`EmMorphBracketed`) 로더를 결합합니다 (`DQ-62`, `DQ-65`).
3. **아키타입 C 비공백·음절 결합 사전/그래프 파이프라인 (`th`, `zh`, `vi`) (`DQ-33`~`DQ-44`)**:
   - 태국어(`ThaiNewmmSegmenter`), 중국어(`ChineseJiebaSegmenter`), 베트남어(`VietnameseSegmenter`) 역시 `line_chunk_ranges` 위에서 29규칙 `tcc_p` + `visited` BFS `newmm`, `Q40` 순수 정수 가중 DP + 단일 트라이 `BiMm`, 백트래킹 없는 베트남어 전처리기 + 단일 공백 `BiMm` / 평탄 아레나 `ScrdrTree` `Rdr` 모드로 동작합니다.
4. **아키타입 D 유계 형태소 격자·듀얼 `i64` 스코어러 파이프라인 및 한국어·일본어 전수(`ko`, `ja`) (`DQ-68`~`DQ-79`)**:
   - 아키타입 D 분절기는 `line_chunk_ranges` 개행 경계와 초장문 줄 보조 분할기(`split_oversized_line_ranges`)로 문장 단위 연접 및 좌측 공백 페널티 문맥을 유지하며, 격자 후보 수가 `SegmenterLimits::max_lattice_edges_per_chunk`(기본 `65,536`)를 초과하면 즉시 명시적 `SpacyError::InvalidInput`을 반환합니다 (`DQ-69`).
   - 격자 내부에서 공백 구간은 노드로 삽입하지 않고 직후 시작 후보에 `preceded_by_space = true` 플래그를 기록해 직전 비공백 노드와 직접 연접시키며, 역투영 시 단일 원문 UTF-8 코드포인트 내부에서 분화된 형태소 경계와 마스킹된 요미가나 바이트는 `project_pieces_atomically`를 통해 선행 스팬이 해당 바이트 전체를 원자적으로 소유하도록 처리합니다 (`DQ-69`, `DQ-77`).
   - 한국어(`KoreanSegmenter`, `KoreanOptions`) 기본 내장 백엔드는 `Open Korean Text`(`Apache-2.0`) 코어 33종 사전과 `entity-freq` 점수표 전량(`118,344`항목, `wikipedia_title_nouns.txt` 배제)을 담은 `resources/ko_words.zlib` 위에 한글 음절·자모 코덱, 원문 공백을 변형하지 않는 단조 구어체·반복자·종성 `ㄴ`·오타 정규화기(`ko_normalize_view`), 10단계 우선순위 `KoreanChunker`, 21개 활용 분기와 `-르` 불규칙 용언 전개기, 배율 `10,000` 고정소수점 `i64` `HeuristicProfileScorer`(`MAX_TRACE_BACK = 8`, `TOP_N_PER_STATE = 5`, `posTieBreaker` 전순서 동점 해소), 그리고 3단 분절 입도(기본값 `MorphemeSplit` 최소 형태소 분할, `CliticSplit` 용언 활용형 유지, `WordWithMorph` 어절 유지)를 결합합니다. 또한 `external_mecab_dic_dir`가 주입되면 `BoundedResourceLoader` 기반 `StaticLatticeDictionary`(`char.def`, `unk.def`, `matrix.def`/`matrix.bin`, `dicrc` `left-space-penalty-factor`, 12열 CSV `expression` 하위 형태소 분해) 및 `StaticMatrixScorer` 백엔드로 전환됩니다 (`DQ-70`, `DQ-72`, `DQ-73`).
   - 일본어(`JapaneseSegmenter`, `JapaneseOptions`) 기본 내장 백엔드는 `JUMAN 7.0`(`BSD-3-Clause`, `wikipediadic/Wikipedia.dic` 배제) 코어 14종 사전·`autodic/Auto.dic`·`Rendaku.dic`·`Rengo` 연어·문법/활용(`612`형태)·`6,513`행 연접 조건표(`RENGO_ID` 경계 및 어휘 지정 `goi` 규칙 포함)·`250×213` 연접 비용 행렬과 `Sudachi`(`Apache-2.0`) `char.def`·`unk.def`·`rewrite.def` 전량을 정렬 어간 Front-coding(`SPJA0001`)으로 직렬화한 `resources/ja_words.zlib` 위에 원문 공백을 보존하고 비공백 문자의 NFKC 공백 확장을 차단하는 3단 단조 정규화기(`ja_normalize_view`: `rewrite.def` 치환·NFKC 정규화·연속 장음 축약·한자 직후 1~4자 괄호 요미가나 마스킹), 어간 트라이 전방 탐색과 `JUMAN.katuyou` 런타임 활용 어미 매처(`-eえ` 모음단 변이 및 기본형 `lemma` 복원), 연탁(`Rendaku`) 좌문맥 가드, 연어(`Rengo`), 7종 의성어 모라 매처, `Sudachi` `CharCategoryOovProvider`, 그리고 `(w_conn = 4, w_morph = 1)` 가중치 및 금지 전이 페널티(`PROHIBITED_EDGE_PENALTY`)가 바인딩된 `StaticMatrixScorer`를 결합합니다. 산출된 최적 경로는 `JoinNumericPass`와 `JoinKatakanaOovPass`, 그리고 `JapaneseSplitMode`(`A` 단단위 및 복합 활용형 분할, `B` 명사 접미 결합 중단위, `C` 연속 명사군 장단위 및 `sub_morphemes` 보존)를 거쳐 원자적으로 역투영되며, `external_mecab_dic_dir`가 주입되면 일본어 MeCab/UniDic/Sudachi CSV(`Split_A`/`Split_B` 하위 분할 열 포함) 정적 사전 번들과 `(1, 1)` `StaticMatrixScorer` 백엔드로 전환됩니다 (`DQ-76`~`DQ-79`).

```text
Input (&str)
  │
  ▼  Stage 0: InputGuard & RawSegmenter::chunk_ranges
  │    - SegmenterLimits::validate_input_len (default <= 16 MiB)
  │    - Default: ScriptChunker (paragraph breaks + script transitions)
  │    - Archetype B, C & D override: line_chunk_ranges (+ split_oversized_line_ranges for Archetype D)
  ▼  Stage 1: NormalizedView<'a>
  │    - Unmodified chunks take zero-allocation Cow::Borrowed(&str) fast path
  │    - RTL, Korean & Japanese monotonic normalizers record EditSegment mappings without inserting spaces
  ▼  Stage 2: RawSegmenter::segment_normalized
  │    - Archetype B: WordPunctScanner -> AnalyzedWord (AffixRuleMachine / CliticCompatibilityEngine / MorphotacticFstEngine)
  │    - Archetype C: PrefixMatchIter -> TrieDagEngine solvers / ScrdrTree
  │    - Archetype D: KoreanChunker + HeuristicProfileScorer / MorphLattice + StaticMatrixScorer + JoinNumericPass + JoinKatakanaOovPass
  ▼  Stage 3: SegmentationGranularity Projection & Monotonic Validation
  │    - Applies WordWithMorph / CliticSplit / MorphemeSplit (and JapaneseSplitMode C / B / A) via project_analyzed_word or project_pieces_atomically
  │    - Preserves intra-codepoint fusions, masked yomigana, and discontinuous infixes on valid UTF-8 spans while populating sub_morphemes
  ▼  Stage 4: LosslessDocBuilder (build_lossless_doc)
       - Absorbs single inter-token ASCII ' ' (0x20) into preceding token's spaces = true
       - Emits leading, consecutive, and non-ASCII whitespace (\t, \r\n, \u{3000}) as Pos::Space tokens
       - Populates POS, TAG, LEMMA, NORM, Morphology, and optional Token._.morphemes while asserting Doc::text() == input
```

### 3.2 핵심 자료구조와 무잠금 동시성 모델 (`DQ-8`, `DQ-11`, `DQ-14`, `DQ-34`, `DQ-41`~`DQ-79`)

- **`SafeDoubleArrayTrie`, `PrefixMatchIter<'a>`, `AffixRuleMachine`, `CliticCompatibilityEngine`, `FstRuntime`, `MorphotacticFstEngine`, `DenseConnectionMatrix` 및 `StaticLatticeDictionary`**: 상태·전이·페이로드 배열, 호환성 행렬(`TableAB`, `TableBC`, `TableAC`), `.hfstol` `IndexTable`/`TransitionTable`, 형태통사 접미 슬롯 규칙, MeCab/`mecab-ko`/`JUMAN 7.0` 연접 비용 행렬(`Arc<[i16]>`) 및 문자 카테고리 OOV 테이블을 불변 `Arc<[T]>` 슬라이스로 보유하며, 내장 압축 사전 14종은 `OnceLock<Arc<_>>`를 통해 프로세스당 최초 1회만 해제·구축된 뒤 모든 스레드에서 무잠금으로 공유됩니다. `FstRuntime`은 `.hfstol` 적재 시점에 `@<OP>.<FEAT>.<VAL>@` / `@<OP>.<FEAT>@` 6종 `FlagDiacriticOperation`을 정수 연산 코드로 컴파일하고 `f32` 가중치를 유한성 검사 후 고정소수점 `i64`로 양자화하며, 질의 시 호출 로컬 레지스터 슬라이스와 `max_visits` 상한을 강제합니다. `MorphotacticFstEngine`은 우-좌 접미 슬롯 박리(어간 이형태 복원 및 구속 어간 `is_bound` 구분 포함)와 선택적 외부 `.hfstol` 어댑터 4종(`OmorfiBracketed`, `EmMorphBracketed`, `TrMorphTagged`, `PlusSeparated`)을 통합합니다.
- **`MonotonicEditBuilder`, `RtlCharNormalizer`, `ko_normalize_view` 및 `ja_normalize_view`**: 공백 문자 삽입을 구조적으로 거부하면서 `1->0` 발음부호·Tatweel 삭제, `1->1` 이체자 치환, `2->1` 결합 문자 치환, 한국어 구어체 종성·반복자·종성 `ㄴ`·오타 치환, 일본어 `rewrite.def`·공백 비생성 NFKC·연속 장음 축약·한자 뒤 요미가나 마스킹을 단조 `EditSegment` 시퀀스로 조립하며, 무변형 입력에서는 `NormalizedView::identity` `Cow::Borrowed` 패스트패스를 유지합니다.
- **`SegmenterDocTokenizer` 및 `BlankOptions` 직접 장착 경로**: 인메모리·내장 사전 모드에서는 `is_serializable() == true`를, 외부 파일(`BoundedResourceLoader`, 외부 MeCab/`mecab-ko`/UniDic/Sudachi CSV 정적 사전 디렉터리, BAMA 6종 디렉터리, ALMORGEANA `.db`, 외부 `.dict`/TSV 및 `.hfstol` 바이너리 포함) 참조 모드에서는 `is_serializable() == false`를 반환합니다. `BlankOptions`에 `JapaneseOptions`, `KoreanOptions`, `TurkishOptions`, `FinnishOptions`, `HungarianOptions`, `HebrewOptions`, `ArabicOptions`, `MalayIndonesianOptions`(`"id"` 및 `"ms"` 공용, 요청된 정규 언어 코드를 분절기 `lang_code`로 바인딩), `TagalogAffixOptions`, `PersianHazmOptions`, `UrduOptions`, `ThaiNewmmOptions`, `ChineseJiebaOptions`, `VietnameseOptions`가 지정되면 전달된 옵션으로 생성한 분절기와 직렬화 플래그를 `Language`에 직접 장착합니다.

### 3.3 통합 에러 모델 (`DQ-13`, `DQ-14`, `DQ-38`, `DQ-40`, `DQ-46`, `DQ-53`, `DQ-55`, `DQ-59`, `DQ-61`, `DQ-66`, `DQ-68`, `DQ-72`, `DQ-73`, `DQ-75`, `DQ-78`, `DQ-79`)

외부 에러 타입을 공개 시그니처에 노출하지 않고 `spacy_infra::error::SpacyError` 하나로 전파합니다. 사용자에게 출력되는 `Display` 문자열에는 내부 원장 표지(`DD:`)를 포함하지 않습니다.

| 오류 상황 | 반환 변형 (`SpacyError`) | 비고 |
| --- | --- | --- |
| 입력 바이트·리소스 크기·사전 항목 수·격자 간선/트리/FST 방문 상한 초과, `.RDR`·BAMA·ALMORGEANA `.db`·`.hfstol`·`char.def`·`unk.def`·`matrix.def`/`matrix.bin`·`dicrc` 구문 오류, 공백 삽입 정규화 규칙, 비정렬 스팬 | `SpacyError::InvalidInput` | `SegmenterLimits`, `RtlCharNormalizer`, `CliticCompatibilityEngine`, `FstRuntime`, `ScrdrTree`, `StaticLatticeDictionary` 및 UTF-8 경계 검증기 강제 |
| `bundled-dicts` 비활성화 빌드에서 외부·인메모리 사전이나 `.hfstol` 없이 아키타입 B 10개 활성 언어(`ar`, `fa`, `fi`, `he`, `hu`, `id`, `ms`, `tl`, `tr`, `ur`), 아키타입 C 3개 언어(`th`, `zh`, `vi`) 또는 아키타입 D 2개 언어(`ko`, `ja`) 초기화, 또는 `BlankOptions::hindi_morph_options` 대상 언어 불일치 | `SpacyError::Config` | 빈 사전 무음 폴백 전면 금지 (`DQ-38`, `DQ-43`, `DQ-53`, `DQ-59`, `DQ-66`, `DQ-73`, `DQ-79`, `DQ-89`) |
| 파일 열기 및 스트림 읽기 실패 | `SpacyError::Io` | `BoundedResourceLoader` 스트리밍 I/O |
| `zlib` 압축 폭탄 한도 초과, 손상된 `.hfstol` 바이너리 헤더/비유한 `f32` 가중치, 비직렬화 모드 `to_bytes` 호출 | `SpacyError::Serialization` | `zlib_decompress_with_limit`, `FstRuntime::from_hfstol_bytes` 및 `SegmenterDocTokenizer` |
| 미등록 ISO 언어 코드 또는 비활성화된 `lang-*` 피처 호출 | `SpacyError::Domain { code: "E048", .. }` | 무음 공백 분절 폴백 금지 |
| `Token._.morphemes` 중복 등록 (`force == false`) | `SpacyError::Domain { code: "E090", .. }` | `force == true`일 때만 덮어쓰기 허용 |
| 카탈로그 이연 언어 호출 (`is_feature_enabled && !is_implemented`) | `SpacyError::Unimplemented { deferred_id: "O-5" }` | `"O-1"`~`"O-4"`는 전량 소비 종료(`0`건)되었으며, 잔여 예정 인도 지정어 13종(`brx`, `doi`, `gom`, `kn`, `ks`, `mai`, `ml`, `mni`, `sa`, `sat`, `sd`, `ta`, `te` 및 3자 별칭)은 무음 공백 폴백 없이 `Unimplemented { deferred_id: "O-5" }` 반환 (`DQ-87`, `DQ-92`) |

## 4. External Dependencies and Isolation Boundaries

### 4.1 승인된 외부 크레이트 목록 (`DQ-3`)

모든 외부 의존성은 루트 `Cargo.toml`의 `[workspace.dependencies]` 한 곳에만 `version = "1", default-features = false`로 선언하며(`6-1` 및 후속 `6-2` 인도어 확장에서도 외부 크레이트 추가 `0`건 유지), `crates/xtask`는 외부 의존성 0개의 순수 표준 라이브러리로 동작합니다.

| 크레이트명 (`lib` 식별자) | 라이선스 | 도입 사유 | 소비 및 격리 위치 |
| --- | --- | --- | --- |
| `spacy-resf-infra` (`spacy_infra`) | `MIT` | 통합 `SpacyError`, `Config`, `RegistryHub`, 경계 `zlib`·JSONL·MessagePack 직렬화 | `L0`~`L5` 에러 전파, `L2` `BoundedResourceLoader`, `L5` 레지스트리·직렬화 |
| `spacy-resf-core` (`spacy_core`) | `MIT` | `Vocab`, `Doc`, `Token`, `Pos`, `AttrId`, `lex_attrs`, `WritingSystem`, `Morphology`, `ExtValue` | `L1`·`L3` `Pos`, `L4` 어휘 속성(`LIKE_NUM`, `IS_CURRENCY`) 및 RTL `WritingSystem`, `L5` `doc_builder`·`extensions` |
| `spacy-resf-language` (`spacy_language`) | `MIT` | `DocTokenizer`, `DocTokenizerFactory`, `LanguageDefaults`, `LanguageSpec`, `SpecialCaseToken`, `LanguageRegistry`, `Language` | `L3`·`L4`는 `defaults` 및 `SpecialCaseToken`만 소비하며, `Language` 오케스트레이터는 `L5` (`src/bridge/*`) 전용으로 격리 |
| `spacy-resf-rules` (`spacy_rules`) | `MIT` | `LANG_ALIASES` 별칭 해석(`resolve_lang_alias`), 영어 기준선 스펙(`builtin_language_spec("en")`) 및 내장 규칙 파이프 팩토리(`builtin_factory_registry`) | `L4` (`src/langs/mod.rs` 별칭 해석, `src/langs/a/en.rs` 영어 위임) 및 `L5` (`src/bridge/registry.rs` 파이프라인 조립) |

### 4.2 3단 Cargo Feature Flag 매트릭스, 기본 피처(`all-languages`) 및 내장 압축 사전 14종 (`DQ-5`, `DQ-12`, `DQ-37`, `DQ-48`~`DQ-65`, `DQ-70`, `DQ-76`, `DQ-82`, `DQ-85`)

1. **사전 번들링 게이트 (`bundled-dicts`, `default` -> `all-languages`를 통해 기본 활성화)**: 허용 라이선스(`Apache-2.0`, `MIT`, `BSD`, `CC0-1.0`, `CC BY 4.0`, `CC BY-SA 4.0`)를 충족하면서 언어당 비압축 크기 `2 MiB`(`MAX_BUNDLED_DICT_BYTES = 2,097,152` 바이트) 이하인 핵심 어휘 사전만 `zlib` 압축 바이너리로 내장합니다. `default-features = false`에서 `bundled-dicts`를 제외하면 순수 `Apache-2.0` Rust 코드만 링크됩니다. 현재 수록된 14종의 실측 사양은 아래 표와 같습니다.

| 리소스 파일 | 대상 언어 | 원천 및 데이터 라이선스 | 수록 항목 수 | 비압축 크기 (B) | 압축 크기 (B) |
| --- | --- | --- | --- | --- | --- |
| `resources/th_words.zlib` | `th` | `PyThaiNLP` `words_th.txt` (`CC0-1.0`) | 고유 어휘 `62,106`개 | `1,520,230` | `301,233` |
| `resources/zh_dict_small.zlib` | `zh` | `Jieba` `extra_dict/dict.txt.small` 품사 열 제거본 (`MIT`) | 고유 어휘 `109,750`개 | `1,294,008` | `584,868` |
| `resources/vi_words.zlib` | `vi` | `Wiktionary` / `kaikki.org` 베트남어 복합어 정제본 (`CC BY-SA 4.0`) | 고유 복합어 `41,723`개 | `533,470` | `166,224` |
| `resources/id_words.zlib` | `id`, `ms` | `Sastrawi` `kata-dasar.txt` 오염 1행 제외본 (`MIT`) | 순수 어근 `29,931`개 | `236,286` | `85,626` |
| `resources/tl_words.zlib` | `tl` | `Wiktionary` / `kaikki.org` 타갈로그어 비파생 어근 정제본 (`CC BY-SA 4.0`) | 순수 어근 `21,284`개 | `171,563` | `63,274` |
| `resources/fa_words.zlib` | `fa` | `Hazm` `verbs.dat` + `abbreviations.dat` + `words.dat` 상위 코어 서브셋 (`MIT`) | 총 `141,618`항목 (`#VERBS` `693`, `#ABBRS` `202`, `#POS_WORDS` `27,132`, `#ZERO_WORDS` `113,591`) | `1,799,994` | `442,417` |
| `resources/ur_words.zlib` | `ur` | `UrduHack` `WORDS_SPACE`·`spaCy` (`MIT`) + `Wiktionary` / `kaikki.org` 우르두어 단일어 (`CC BY-SA 4.0`) | 총 `12,509`항목 (`#WORDS_SPACE` `3,343`쌍, `#WORDS` `9,166`개) | `198,657` | `53,934` |
| `resources/he_words.zlib` | `he` | `Wiktionary` / `kaikki.org` 히브리어 무모음 어간·소유격 굴절 정제본 (`CC BY-SA 4.0`) | 총 `110,671`항목 (`#STEMS` `70,770`개, `#POSSESSED` `39,901`개) | `1,363,951` | `272,706` |
| `resources/ar_words.zlib` | `ar` | `NYUAD CAMeL Lab` `camel_morph_msa_v1.0.db` 3단 형태소·호환성 행렬 정제본 (`CC BY 4.0`) | 전접어 `260`그룹(`cat_A` `221`), `#STEMS` `54,102`그룹 + `#WIKI_STEMS` `12,715`그룹(`cat_B` `416`), 후접어 `1,573`그룹(`cat_C` `543`), 호환 쌍 `14,726`개 | `1,799,998` | `385,371` |
| `resources/tr_words.zlib` | `tr` | `Zemberek-NLP` 9개 `.dict` 전량 + 특수 어근 5건 축약 TSV (`Apache-2.0`) | 총 `95,901`항목 (`CompoundP3sgRoot` `924`건 포함) | `1,404,204` | `379,728` |
| `resources/fi_words.zlib` | `fi` | Kotus `Nykysuomen sanalista 2024` 50종 품사·자음교체 패러다임 전량 (`CC BY 4.0`) | 고유 표제어 `104,263`개 (`104,363`개 패러다임 조합) | `1,648,934` | `448,736` |
| `resources/hu_words.zlib` | `hu` | `Wiktionary` / `kaikki.org` 헝가리어 3섹션 정제본 (`CC BY-SA 4.0`) | 총 `69,696`항목 (`#LEMMAS` `35,845`, `#OBLIQUE` `783`, `#FORMS` `33,068`) | `1,028,167` | `279,181` |
| `resources/ko_words.zlib` | `ko` | `Open Korean Text` 코어 33개 평문 사전 전량(`wikipedia_title_nouns.txt` 제외) + `entity-freq.txt.gz` 전량 (`Apache-2.0`) | 총 `118,344`항목 (코어 33종 `56,701`행 + `entity-freq` 고유 `61,643`개) | `1,408,527` | `510,602` |
| `resources/ja_words.zlib` | `ja` | `JUMAN 7.0` 코어 14종·`Auto.dic`·`Rendaku.dic`·`Rengo` (`BSD-3-Clause`, `Wikipedia.dic` 제외) + `Sudachi` `char.def`·`unk.def`·`rewrite.def` (`Apache-2.0`) | 고유 어간 `108,215`그룹(`114,647`포스팅) + 연어 `975`조합 + `250×213` 연접행렬 | `1,156,514` | `408,650` |

2. **아키타입 엔진 게이트**: `archetype-a`~`archetype-d`(`default` -> `all-languages`를 통해 기본 활성화)는 `src/engines/` 하위 각 아키타입 전용 모듈을 조건부 컴파일합니다.
3. **언어별 및 통합 게이트·패키징 경계**: 60개 `lang-<iso>` 피처는 각각 대응하는 `archetype-*` 피처를 활성화하며, 말레이어 피처 `lang-ms`는 엔진·어근 사전 공유를 위해 `["archetype-b", "lang-id"]`를 함께 활성화합니다. `all-languages`는 `"bundled-dicts"`와 60개 언어 피처 전량을 활성화하여 `default = ["all-languages"]` 및 `[package.metadata.docs.rs]`의 기본 피처로 지정되어 있으며, 경량 빌드가 필요한 호출자는 `default-features = false`와 개별 `lang-*` 피처를 조합합니다 (`DQ-82`, `DQ-87`). 루트 `Cargo.toml`의 `include` 화이트리스트(`["/src/**", "/resources/**", "/examples/**", "/Cargo.toml", "/LICENSE", "/NOTICE", "/README.md", "/CHANGELOG.md"]`)와 `cargo xtask release-check` 5단계 배포 게이트가 패키징 허용 경로, 공개 문서 위생, 드라이런 컴파일 및 `.crate` 아카이브 `10 MiB` 미만 용량을 자동 검증합니다 (`DQ-82`, `DQ-85`).

## 5. Known Limitations and Deferred Scope

현재 코드베이스에는 아키타입 A 32개 활성 언어 규칙 팩(기존 25개 + `6-1` 인도아리아어 7종 `as`, `gu`, `hi`, `mr`, `ne`, `or`, `pa`), 아키타입 B 9개 활성 언어군 / 10개 활성 ISO 코드(`ar`, `fa`, `fi`, `he`, `hu`, `id`, `ms`, `tl`, `tr`, `ur`), 아키타입 C 3개 언어(`th`, `zh`, `vi`), 그리고 아키타입 D 2개 언어(`ko`, `ja`) 형태소 격자 분절기(총 **46개 활성 언어군 · 47개 활성 ISO 코드, 내장 사전 14종**)가 구현되어 오프라인 골든 JSONL Parity 하네스로 전수 검증됩니다 (`DQ-26`, `DQ-30`, `DQ-32`~`DQ-79`, `DQ-87`~`DQ-93`). 선행 이연 항목(`O-1`~`O-4`)은 전량 `닫힘` (`소비`) 상태를 유지하며, 인도 헌법 제8부칙 잔여 13개 지정어(`brx`, `doi`, `gom`, `kn`, `ks`, `mai`, `ml`, `mni`, `sa`, `sat`, `sd`, `ta`, `te`)는 이연 항목 `O-5`(`발화`) 아래 명시적으로 추적됩니다.

| 이연 ID | 상태 | 대상 아키타입 | 이연 언어 범위 및 처분 현황 | 현재 동작 계약 |
| --- | --- | --- | --- | --- |
| `O-1` | `닫힘` (`소비`) | `ArchetypeA` | 초기 아키타입 A 25개 공백·정규식·예외 규칙 언어 전수 구현 완료 | 피처 활성 시 네이티브 `LanguageSpec` / `blank` 정상 동작, 비활성 시 `E048` |
| `O-2` | `닫힘` (`소비`) | `ArchetypeC` | 공통 `TrieDagEngine` 3종 솔버, 평탄 아레나 `ScrdrTree` 엔진 및 아키타입 C 3개 언어(`th`, `zh`, `vi`) 전수 구현 완료 | 피처 활성 시 `SegmenterDocTokenizer` 정상 동작(무사전 빌드 미주입 시 `SpacyError::Config`), 비활성 시 `E048` |
| `O-3` | `닫힘` (`소비`) | `ArchetypeB` | 아키타입 B 공통 파이프라인, 서브엔진 B1~B3, 순수 Rust `.hfstol` `FstRuntime` 및 초기 9개 언어군(10개 ISO 코드: `ar`, `fa`, `fi`, `he`, `hu`, `id`, `ms`, `tl`, `tr`, `ur`) 전수 구현 완료 | 피처 활성 시 `SegmenterDocTokenizer` 정상 동작(무사전 미주입 시 `SpacyError::Config`), 비활성 시 `E048` |
| `O-4` | `닫힘` (`소비`) | `ArchetypeD` | L3 `MorphLatticeEngine`(유계 격자·듀얼 `i64` 스코어러·경로 재작성·`JapaneseSplitMode`) 및 아키타입 D 2개 언어(`ko`, `ja`) 전수 구현 완료 | 피처 활성 시 `SegmenterDocTokenizer` 정상 동작(무사전 미주입 시 `SpacyError::Config`), 비활성 시 `E048` |
| `O-5` | `발화` | `ArchetypeA`, `ArchetypeB` | 인도 신규 20개 지정어 중 `6-1` 인도아리아어 7종(`as`, `gu`, `hi`, `mr`, `ne`, `or`, `pa`) 활성화 완료; 잔여 13종(아키타입 B 5종 `sa`, `ta`, `ml`, `te`, `kn` + 아키타입 A 8종 `sd`, `ks`, `gom`, `mai`, `doi`, `brx`, `sat`, `mni`) 후속 `6-2`~`6-4` 구현 예정 | 활성화된 7종은 네이티브 `LanguageSpec` / `blank` 정상 동작; 미구현 13종은 피처 활성 시 `SpacyError::Unimplemented { deferred_id: "O-5" }`, 비활성 시 `E048` 반환 |
