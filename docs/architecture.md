# spacy-resf-segmenters 아키텍처 정본

> **Scope:** `spacy-resf-segmenters` 워크스페이스의 설계 불변식, 내부 6계층(`L0`~`L5`) 모듈 경계, 5단계 비파괴 분절 파이프라인, 외부 의존성 격리 규칙 및 이연 범위를 기록합니다.
> **Audience:** 메인테이너 및 설계·실행 에이전트 (`Internal (Korean)`)

## 1. System Scope and Design Invariants

`spacy-resf-segmenters`(라이브러리 식별자 `spacy_segmenters`)는 `spacy-resf` v1.x 파이프라인 생태계를 위해 39개 언어군(40개 ISO 언어 코드)의 비신경망 규칙·사전·격자 기반 단어 및 형태소 분절기를 제공하는 독립 새틀라이트 크레이트입니다. 본 크레이트는 다음 네 가지 전역 설계 불변식을 모든 모듈과 빌드 타깃에 강제합니다.

1. **Apache-2.0 라이선스 경계 및 카피레프트·비상업 자산 격리 (`F-1`, `DQ-1`, `DQ-4`)**: 배포 라이선스는 `Apache-2.0` 단독 라이선스이며, 순수 `MIT` 라이선스인 `spacy-resf` 코어 크레이트를 단방향으로만 참조합니다. 저장소 코드와 기본 내장 사전(`bundled-dicts`)에는 `Apache-2.0`, `MIT`, `BSD`, `CC0-1.0`으로 검증된 자산만 수록하며, 카피레프트(`AGPL-3.0`, `GPL-3.0`, `LGPL`) 또는 비상업·동일조건변경허락(`CC BY-NC-SA`, `CC BY-SA`) 자산은 절대로 번들링하지 않고 순수 Rust 클린룸 알고리즘과 런타임 외부 리소스 로더(`BoundedResourceLoader`)로 격리합니다.
2. **비-ML 규칙 기반 실행 및 결정론적 정수 점수 산출 (`F-2`, `DQ-6`, `DQ-7`)**: 신경망 가중치 추론, 런타임 학습기(`L-BFGS` 등), 확률 샘플링을 영구히 배제합니다. 모든 분절 경로 평가는 정적 규칙, 사전 조회, 고정소수점 `i64` 정수 가산 테이블만을 사용하여 운영체제와 스레드 수에 무관하게 동일한 입력에 대해 바이트 단위로 동일한 출력을 보장합니다.
3. **비파괴 원문 오프셋 보존 (`F-3`, `DQ-10`)**: 발음부호 제거, 반복 자모 축약, `ZWNJ`(`\u{200C}`) 치환, 전각·반각 치환 등 정규화 변형이 개입하더라도 모든 방출 토큰은 원문 UTF-8 문자 경계로 역투영되며, 빈 토큰 에러(`E031`) 없이 `Doc::text() == input` 불변식을 항상 충족합니다.
4. **순수 안전 Rust, 무잠금 동시성 및 경계 입출력 (`F-4`, `DQ-11`)**: 모든 크레이트에 `#![deny(unsafe_code)]`와 `edition = "2024"`(`rust-version = "1.95"`) 안정 도구 체인을 강제합니다. 공유 사전과 FST 전이 테이블은 불변 `Arc` 슬라이스로 적재하여 무잠금 `Send + Sync` 동시 추론을 보장하고, 해시 순회 비결정성을 막기 위해 `BTreeMap`·`BTreeSet`을 사용하며, 모든 입력과 외부 리소스·압축 해제 경로에 `SegmenterLimits` 상한을 적용합니다.

### 명시적 영구 제외 대상 (`rejected`)

- 크레이트 배포 라이선스로 `LGPL` 또는 `GPL`을 채택하는 방안 (`rej:copyleft-crate-license`)
- 카피레프트(`HebMorph`, `PyArabic`, `emMorph`, `Omorfi`) 및 비상업·동일조건변경허락(`VLSP 2013`, `CC BY-SA` 사전·코퍼스) 자산의 직접 번들링 (`rej:copyleft-noncommercial-bundling`)
- 신경망 토크나이저, 동적 기계 학습 모델 및 `C++` `lbfgs` 학습기 편입 (`rej:neural-and-dynamic-ml`)
- `unsafe` 메모리 매핑(`mmap`) 기반 사전·FST 파일 로더 (`rej:unsafe-mmap-loader`)

## 2. Workspace and Layer Hierarchy

저장소 루트는 배포 대상 라이브러리 크레이트(`spacy-resf-segmenters`)와 비배포 자동화 크레이트(`crates/xtask`)를 함께 포함하는 Cargo 워크스페이스(`resolver = "3"`)로 구성됩니다 (`DQ-2`, `DQ-16`).

```text
Workspace Root (Cargo.toml, resolver = "3")
├── spacy-resf-segmenters (src/lib.rs, publishable library: spacy_segmenters)
│     └── L5: bridge (doc_builder, tokenizer, extensions, registry)
│           └── L4: langs (40 ISO catalog, active 25 Archetype A packs in src/langs/a/*, & explicit error router)
│                 └── L3: engines (RawSegmenter, pipeline driver, rule_pack, affix_fst, trie_dag, morph_lattice)
│                       └── L2: lexicon (SafeDoubleArrayTrie, FstRuntime, BoundedResourceLoader)
│                             └── L1: span, norm, chunk (RawMorphemeSpan, NormalizedView, ScriptChunker)
│                                   └── L0: limits, diag (SegmenterLimits, ExplainStep)
└── crates/xtask (crates/xtask/src/main.rs, publish = false)
      └── Pure-Rust RFC 8259 ledger validator (check-ledger) & 6-stage CI runner (ci)
```

내부 `src/` 모듈은 하위 계층에서 상위 계층으로의 역참조가 없는 6계층(`L0`~`L5`) 단방향 비순환 구조를 따르며, `L0`부터 `L3`까지의 코어 알고리즘 계층은 `spacy_language::Language` 오케스트레이터에 의존하지 않도록 격리됩니다 (`DQ-9`).

| 계층 | 모듈 경로 | 단일 책임 | 허용 의존성 경계 |
| --- | --- | --- | --- |
| `L0` | `src/limits.rs`, `src/diag.rs` | 입력·리소스·사전 항목·격자 간선 상한(`SegmenterLimits`) 검증 및 `explain()` 진단 레코드(`ExplainStep`) 포맷팅 | `std`, `spacy_infra::error` |
| `L1` | `src/span.rs`, `src/norm.rs`, `src/chunk.rs` | 원문 바이트 스팬(`RawMorphemeSpan`) 단조성 검증, 구간별 단조 정규화 뷰(`NormalizedView`) 역투영, 선형 시간 문단·스크립트 청킹(`ScriptChunker`) | `L0`, `spacy_infra`, `spacy_core::Pos` |
| `L2` | `src/lexicon/{mod,trie,fst,loader}.rs` | 불변 `Arc` 기반 `SafeDoubleArrayTrie`, 순수 Rust `FstRuntime`, 스트리밍 상한 강제 `BoundedResourceLoader` | `L0`~`L1`, `spacy_infra` |
| `L3` | `src/engines/{mod,rule_pack,affix_fst,trie_dag,morph_lattice}.rs` | `RawSegmenter` 트레이트, `SegmentationGranularity`, Stage 0~3 파이프라인 드라이버, `RulePackSpec`(`BasePunctuationPreset`·예외 필터·어휘 속성)·`RulePackLanguageSpec` 컴파일러, `MorphParadigmAnalyzer` 계약 및 4대 아키타입 엔진 인터페이스 | `L0`~`L2`, `spacy_infra`, `spacy_core`, `spacy_language::{defaults, tokenizer::SpecialCaseToken}` (`Language` 의존 금지) |
| `L4` | `src/langs/mod.rs`, `src/langs/a/{mod,bg,bn,ca,cs,da,de,el,en,es,fr,hr,it,la,lt,mk,nb,nl,pl,pt,ro,ru,sk,sl,sv,uk}.rs` | 39개 언어군(40개 ISO 코드) 정적 카탈로그(`LANGUAGE_CATALOG`), 아키타입 A 25개 언어 전수 스펙(`en` 위임, 24개 정적 규칙 팩, `la`·`bn` 비파괴 보조 확장), `LANG_ALIASES` 해석, 이연(`Unimplemented`: `O-2`~`O-4`) 및 비활성·미등록(`E048`) 라우팅 | `L0`~`L3`, `spacy_infra`, `spacy_core::lex_attrs`, `spacy_language::defaults`, `spacy_rules::{builtin_language_spec, resolve_lang_alias}` |
| `L5` | `src/bridge/{mod,doc_builder,tokenizer,extensions,registry}.rs`, `src/lib.rs` | Stage 4 `build_lossless_doc`, `SegmenterDocTokenizer`(`DocTokenizer`), `Token._.morphemes` 확장 및 `annotate_doc_with_paradigm_analyzer` 투영, 아키타입 A 25개 언어 `LanguageSpec` 직접 등록 및 `blank` 파사드 | `L0`~`L4`, `spacy_infra`, `spacy_core`, `spacy_language`, `spacy_rules` |

## 3. Core Data Model, Pipeline Flow, and Error Model

### 3.1 아키타입 A 규칙 컴파일 경계 및 5단계 비파괴 분절 파이프라인 (`DQ-10`, `DQ-20`~`DQ-23`, `DQ-26`~`DQ-29`)

본 크레이트는 언어군 특성에 따라 두 가지 실행 경계를 제공합니다.

1. **아키타입 A 정적 규칙 컴파일 및 기본 `Tokenizer` 연동 (`DQ-20`~`DQ-23`, `DQ-26`~`DQ-29`)**:
   - 공백·접사 정규식·특수 예외 기반 25개 언어는 `RulePackSpec::into_defaults(&self) -> Result<LanguageDefaults>`를 통해 언어 중립 기본값(`LanguageDefaults::base()`) 위에 기본 구두점 프리셋(`BasePunctuationPreset::Standard` 또는 키릴 강세·악센트 결합 부호를 보존하는 `BasePunctuationPreset::CombiningDiacritics`), 기본 예외 제외 술어(`exclude_base_exception`), 접두·접미·중접 정규식, 정적 예외 테이블(`StaticExceptionRule`), 불용어, 정규화 예외(`StaticNormEntry`), `LIKE_NUM` 술어(`LikeNumFn`) 및 `IS_CURRENCY` 술어(`IsCurrencyFn`)를 결정론적으로 조립합니다.
   - `RulePackLanguageSpec::try_new`는 인스턴스 생성 시점에 모든 정규식 컴파일과 특수 예외 무결성(`E997`, `E031`, `E1005`)을 선행 검증하여 실패를 `SpacyError`로 전파하므로, 검증을 통과한 `LanguageSpec::defaults(&self)`는 런타임 패닉 없이 동작합니다.
   - 기준선 영어(`en`)는 규칙 테이블을 중복 내장하지 않고 `spacy_rules::builtin_language_spec("en")`에 직접 위임합니다 (`DQ-22`). 프랑스어(`fr`)의 `TOKEN_MATCH` 패턴은 `regex-automata` NFA 크기 상한을 준수하면서도 수용 정규언어가 완전히 동치인 5군 분배법칙 인수분해 형태(`23,341` 유니코드 스칼라 · `24,180` UTF-8 바이트)로 수록합니다 (`DQ-21`).
   - 러시아어(`ru`)와 우크라이나어(`uk`)는 외부 `CC-BY-SA` 형태소 사전을 번들링하지 않고 토크나이저를 단독으로 완결하며, 외부 패러다임 분석기를 무잠금으로 주입할 수 있도록 `MorphParadigmAnalyzer: Send + Sync` 트레이트, `BlankOptions::with_paradigm_analyzer` 슬롯 및 `annotate_doc_with_paradigm_analyzer` 투영 함수를 제공합니다 (`DQ-28`).
   - 라틴어(`la`)와 벵골어(`bn`)는 기본 `LanguageSpec`에서 원본 `spaCy`와의 100% Parity를 유지하면서, 별도의 선택적 비파괴 확장 API로 고전 라틴어 후접어(`-que`, `-ne`, `-ve`) 분리기(`LatinEncliticOptions`, `split_latin_enclitic`, `segment_latin_enclitic_spans`)와 벵골어 단조 `NormalizedView` 정규화 헬퍼(`BengaliNormalizeOptions`, `bn_normalize_view`, `bn_normalize_view_with_options`)를 제공하여 `F-3`(`Doc::text() == input`)을 보존합니다 (`DQ-29`).
2. **아키타입 B~D 및 커스텀 `RawSegmenter` 5단계 비파괴 분절 파이프라인 (`DQ-10`)**:
   - 교착어·비공백·형태소 격자 분절기와 사용자 정의 `RawSegmenter`는 `run_segmentation_pipeline`과 `build_lossless_doc`을 거쳐 아래 5단계로 실행됩니다.

```text
Input (&str)
  │
  ▼  Stage 0: InputGuard & ScriptChunker
  │    - SegmenterLimits::validate_input_len (default <= 16 MiB)
  │    - Linear O(N) partition at newline breaks and script transitions (combining marks & ZWNJ stay attached)
  ▼  Stage 1: NormalizedView<'a>
  │    - Unmodified chunks take zero-allocation Cow::Borrowed(&str) fast path
  │    - Modified chunks store contiguous monotonic EditSegment byte mappings
  ▼  Stage 2: RawSegmenter::segment_normalized
  │    - Matches tokens/lattice paths on normalized text and projects spans via project_to_original()
  │    - Enforces SegmenterLimits::max_lattice_edges_per_chunk (default <= 65,536)
  ▼  Stage 3: SegmentationGranularity Projection & Monotonic Validation
  │    - Applies WordWithMorph / CliticSplit / MorphemeSplit policy
  │    - Validates non-empty, non-overlapping UTF-8 char boundaries in document-global coordinates
  ▼  Stage 4: LosslessDocBuilder (build_lossless_doc)
       - Absorbs single inter-token ASCII ' ' (0x20) into preceding token's spaces = true
       - Emits leading, consecutive, and non-ASCII whitespace (\t, \r\n, \u{3000}) as Pos::Space tokens
       - Populates POS, LEMMA, NORM, Morphology, and optional Token._.morphemes while asserting Doc::text() == input
```

### 3.2 핵심 자료구조와 무잠금 동시성 모델 (`DQ-8`, `DQ-11`, `DQ-14`)

- **`NormalizedView<'a>`**: 원문 참조(`&'a str`), 정규화 문자열(`Cow<'a, str>`), 단조 `Vec<EditSegment>` 파티션을 보유합니다. 삭제 세그먼트(예: 아랍어 발음부호 제거)는 직전 기본 문자 경계에 결합하여 인접 스팬 간 중첩과 간극 유실을 방지합니다.
- **`SafeDoubleArrayTrie` 및 `FstRuntime`**: 상태·전이·페이로드 배열을 모두 `Arc<[T]>` 불변 슬라이스로 보유합니다. 생성 이후 내부 가변 잠금(`Mutex`, `RwLock`)이 전혀 없으므로 다중 OS 스레드에서 경합 없이 공유됩니다.
- **`SegmentationGranularity` 및 `MorphemeRecord`**: 아키타입 B의 기본 입도는 `CliticSplit`, 아키타입 D의 기본 입도는 `MorphemeSplit`, 아키타입 A·C의 기본 입도는 `WordWithMorph`로 고정됩니다. 세부 형태소 분석 목록은 `ExtValue::Map`으로 직렬화되는 `MorphemeRecord` 배열을 통해 `Token._.morphemes` 확장에 저장됩니다.
- **`SegmenterDocTokenizer`**: `Arc<Vocab>`과 `Arc<dyn RawSegmenter>`를 감싸 `spacy_language::tokenizer::DocTokenizer`를 구현하며 컴파일 타임 `Send + Sync` 정적 단언을 포함합니다. 인메모리·내장 사전 모드에서는 `is_serializable() == true`로 MessagePack 상태 직렬화를 지원하고, 외부 대용량 리소스 파일 참조 모드에서는 `is_serializable() == false`를 반환합니다.

### 3.3 통합 에러 모델 (`DQ-13`, `DQ-14`)

외부 에러 타입을 공개 시그니처에 노출하지 않고 `spacy_infra::error::SpacyError` 하나로 전파합니다. 사용자에게 출력되는 `Display` 문자열에는 내부 원장 표지(`DD:`)를 포함하지 않습니다.

| 오류 상황 | 반환 변형 (`SpacyError`) | 비고 |
| --- | --- | --- |
| 입력 바이트·리소스 크기·사전 항목 수·격자 간선 상한 초과, 비정렬 스팬 | `SpacyError::InvalidInput` | `SegmenterLimits` 및 `validate_monotonic_spans` 강제 |
| 파일 열기 및 스트림 읽기 실패 | `SpacyError::Io` | `BoundedResourceLoader` 스트리밍 I/O |
| `zlib` 압축 폭탄 한도 초과 또는 비직렬화 모드 `to_bytes` 호출 | `SpacyError::Serialization` | `zlib_decompress_with_limit` 및 `SegmenterDocTokenizer` |
| 미등록 ISO 언어 코드 또는 비활성화된 `lang-*` 피처 호출 | `SpacyError::Domain { code: "E048", .. }` | 무음 공백 분절 폴백 금지 |
| `Token._.morphemes` 중복 등록 (`force == false`) | `SpacyError::Domain { code: "E090", .. }` | `force == true`일 때만 덮어쓰기 허용 |
| 피처는 활성화되었으나 후속 아크로 이연된 언어 팩 호출 | `SpacyError::Unimplemented { deferred_id }` | `"O-2"` ~ `"O-4"` 이연 식별자 명시 (`"O-1"`은 25개 언어 전수 구현으로 소비 종료) |

## 4. External Dependencies and Isolation Boundaries

### 4.1 승인된 외부 크레이트 목록 (`DQ-3`)

모든 외부 의존성은 루트 `Cargo.toml`의 `[workspace.dependencies]` 한 곳에만 `version = "1", default-features = false`로 선언하며, `crates/xtask`는 외부 의존성 0개의 순수 표준 라이브러리로 동작합니다.

| 크레이트명 (`lib` 식별자) | 라이선스 | 도입 사유 | 소비 및 격리 위치 |
| --- | --- | --- | --- |
| `spacy-resf-infra` (`spacy_infra`) | `MIT` | 통합 `SpacyError`, `Config`, `RegistryHub`, 경계 `zlib`·JSONL·MessagePack 직렬화 | `L0`~`L5` 에러 전파, `L2` `BoundedResourceLoader`, `L5` 레지스트리·직렬화 |
| `spacy-resf-core` (`spacy_core`) | `MIT` | `Vocab`, `Doc`, `Token`, `Pos`, `Morphology`, `ExtValue` / `Underscore` | `L1`·`L3` `Pos` 태그, `L5` `doc_builder`·`extensions`·`tokenizer` |
| `spacy-resf-language` (`spacy_language`) | `MIT` | `DocTokenizer`, `DocTokenizerFactory`, `LanguageDefaults`, `LanguageSpec`, `SpecialCaseToken`, `LanguageRegistry`, `Language` | `L3`·`L4`는 `defaults` 및 `SpecialCaseToken`만 소비하며, `Language` 오케스트레이터는 `L5` (`src/bridge/*`) 전용으로 격리 |
| `spacy-resf-rules` (`spacy_rules`) | `MIT` | `LANG_ALIASES` 별칭 해석(`resolve_lang_alias`), 영어 기준선 스펙(`builtin_language_spec("en")`) 및 내장 규칙 파이프 팩토리(`builtin_factory_registry`) | `L4` (`src/langs/mod.rs` 별칭 해석, `src/langs/a/en.rs` 영어 위임) 및 `L5` (`src/bridge/registry.rs` 파이프라인 조립) |

### 4.2 3단 Cargo Feature Flag 매트릭스 (`DQ-5`, `DQ-12`)

1. **사전 번들링 게이트**: `bundled-dicts`(기본 활성화)는 허용 라이선스이면서 언어당 비압축 크기 `2 MiB`(`MAX_BUNDLED_DICT_BYTES`) 이하인 핵심 사전만 허용합니다.
2. **아키타입 엔진 게이트**: `archetype-a`(기본 활성화), `archetype-b`, `archetype-c`, `archetype-d`는 `src/engines/` 하위 각 아키타입 전용 모듈을 조건부 컴파일합니다.
3. **언어별 및 통합 게이트**: 40개 `lang-<iso>` 피처는 각각 대응하는 `archetype-*` 피처를 활성화하며, 말레이어 피처 `lang-ms`는 엔진 공유를 위해 `["archetype-b", "lang-id"]`를 함께 활성화합니다. `all-languages`는 40개 언어 피처 전량을 활성화하며 `[package.metadata.docs.rs]`의 기본 문서화 피처로 지정되어 있습니다.

## 5. Known Limitations and Deferred Scope

현재 코드베이스에는 6계층 코어 아키텍처, 5단계 비파괴 오프셋 파이프라인, 안전 자료구조(`SafeDoubleArrayTrie`, `FstRuntime`, `BoundedResourceLoader`), 4대 아키타입 엔진 계약, 아키타입 A 규칙 컴파일러(`RulePackSpec` · `RulePackLanguageSpec` · `MorphParadigmAnalyzer`) 및 아키타입 A 25개 언어 전수 규칙 팩(`bg`, `bn`, `ca`, `cs`, `da`, `de`, `el`, `en`, `es`, `fr`, `hr`, `it`, `la`, `lt`, `mk`, `nb`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk`)이 구현되어 오프라인 골든 JSONL Parity 하네스로 검증됩니다 (`DQ-19`, `DQ-24`, `DQ-26`~`DQ-30`). 이에 따라 이연 항목 `O-1`은 소비 종료(`닫힘`)되었으며, 잔여 14개 언어군(15개 ISO 코드)의 언어별 규칙 테이블과 사전 통합은 아래 3개의 활성 이연 항목(`O-2`~`O-4`)으로 관리되고 구현 전 호출 시 무음 폴백 없이 `SpacyError::Unimplemented`를 반환합니다.

| 이연 ID | 상태 | 대상 아키타입 | 이연 언어 범위 및 처분 현황 | 현재 동작 계약 |
| --- | --- | --- | --- | --- |
| `O-1` | `닫힘` (`소비`) | `ArchetypeA` | 아키타입 A 25개 공백·정규식·예외 규칙 언어 전수 구현 완료 (`bg`, `bn`, `ca`, `cs`, `da`, `de`, `el`, `en`, `es`, `fr`, `hr`, `it`, `la`, `lt`, `mk`, `nb`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk`) | 피처 활성 시 네이티브 `LanguageSpec` / `blank` 정상 동작, 비활성 시 `E048` (`O-1` 미구현 에러 분기 제거 완료) |
| `O-2` | `살아 있음` | `ArchetypeC` | 3개 비공백·음절 결합 그래프 언어 (`th`, `zh`, `vi`) | 피처 활성 시 `Unimplemented { deferred_id: "O-2" }`, 비활성 시 `E048` |
| `O-3` | `살아 있음` | `ArchetypeB` | 9개 교착어·접사/접어·FST 언어군 / 10개 ISO 코드 (`id`/`ms`, `tl`, `fa`, `ur`, `he`, `ar`, `tr`, `fi`, `hu`) | 피처 활성 시 `Unimplemented { deferred_id: "O-3" }`, 비활성 시 `E048` |
| `O-4` | `살아 있음` | `ArchetypeD` | 2개 형태소 격자 언어 (`ko`, `ja`) | 피처 활성 시 `Unimplemented { deferred_id: "O-4" }`, 비활성 시 `E048` |
