# spacy-resf-segmenters 아키텍처 정본

> **Scope:** `spacy-resf-segmenters` 워크스페이스의 설계 불변식, 내부 6계층(`L0`~`L5`) 모듈 경계, 5단계 비파괴 분절 파이프라인, 외부 의존성 격리 규칙 및 이연 범위를 기록합니다.
> **Audience:** 메인테이너 및 설계·실행 에이전트 (`Internal (Korean)`)

## 1. System Scope and Design Invariants

`spacy-resf-segmenters`(라이브러리 식별자 `spacy_segmenters`)는 `spacy-resf` v1.x 파이프라인 생태계를 위해 39개 언어군(40개 ISO 언어 코드)의 비신경망 규칙·사전·격자 기반 단어 및 형태소 분절기를 제공하는 독립 새틀라이트 크레이트입니다. 본 크레이트는 다음 네 가지 전역 설계 불변식을 모든 모듈과 빌드 타깃에 강제합니다.

1. **소스 코드 Apache-2.0 경계, 내장 사전 분리 귀속 및 GPL·비상업 자산 격리 (`F-1`, `DQ-1`, `DQ-4`, `DQ-5`, `DQ-37`)**: 모든 Rust 소스 코드는 `Apache-2.0` 라이선스를 따르며, 순수 `MIT` 라이선스인 `spacy-resf` 코어 크레이트를 단방향으로만 참조합니다. 기본 내장 사전(`bundled-dicts`)에는 언어당 비압축 크기 `2 MiB` 이하이면서 출처가 투명한 `Apache-2.0`, `MIT`, `BSD`, `CC0-1.0`, `CC BY-SA 4.0` 독립 어휘 데이터만 허용하며, 이에 맞추어 패키지 SPDX 라이선스 식을 `Apache-2.0 AND CC-BY-SA-4.0`으로 표기하고 `LICENSE`·`NOTICE`·`README.md`에 코드와 사전 데이터의 라이선스를 분리 고지합니다. `AGPL-3.0`, `GPL-3.0`, `LGPL` 계열 코드나 사전, 그리고 `CC BY-NC-SA` 또는 `VLSP 2013` 파생 자산처럼 비상업·독점 제약이 걸린 데이터는 절대로 내장하지 않고 순수 Rust 클린룸 알고리즘과 런타임 외부 리소스 로더(`BoundedResourceLoader`)로 격리합니다.
2. **비-ML 규칙 기반 실행 및 결정론적 정수 점수 산출 (`F-2`, `DQ-6`, `DQ-7`, `DQ-34`, `DQ-36`)**: 신경망 가중치 추론, 런타임 학습기(`L-BFGS` 등), 통계 은닉 마르코프 모델(`finalseg` HMM), 확률 샘플링을 영구히 배제합니다. 모든 분절 경로 평가는 정적 규칙, 사전 조회, 이진 비트 정규화와 순수 정수 홀수차 급수로 계산한 `Q40`(`1_i64 << 40`) 고정소수점 자연로그 점수 등 순수 정수 연산만을 사용하여 운영체제와 스레드 수에 무관하게 동일한 입력에 대해 바이트 단위로 동일한 출력을 보장합니다.
3. **비파괴 원문 오프셋 보존 (`F-3`, `DQ-10`, `DQ-33`)**: 발음부호 제거, 반복 자모 축약, `ZWNJ`(`\u{200C}`) 치환, 전각·반각 치환이나 비공백 연속 표기 언어의 개행 청킹이 개입하더라도 모든 방출 토큰은 원문 UTF-8 문자 경계로 역투영되며, 빈 토큰 에러(`E031`) 없이 `Doc::text() == input` 불변식을 항상 충족합니다.
4. **순수 안전 Rust, 무잠금 동시성 및 경계 입출력 (`F-4`, `DQ-11`, `DQ-34`)**: 모든 크레이트에 `#![deny(unsafe_code)]`와 `edition = "2024"`(`rust-version = "1.95"`) 안정 도구 체인을 강제합니다. 공유 사전과 FST 전이 테이블은 `OnceLock` 및 불변 `Arc` 슬라이스로 적재하여 무잠금 `Send + Sync` 동시 추론을 보장하고, 해시 순회 비결정성을 막기 위해 `BTreeMap`·`BTreeSet`을 사용하며, 모든 입력과 외부 리소스·압축 해제 경로에 `SegmenterLimits` 상한을 적용합니다.

### 명시적 영구 제외 대상 (`rejected`)

- 크레이트 배포 라이선스로 `LGPL` 또는 `GPL`을 채택하는 방안 (`rej:copyleft-crate-license`)
- GPL 계열 카피레프트(`HebMorph`, `PyArabic`, `emMorph`, `Omorfi`, `VnCoreNLP`) 및 비상업·독점 파생(`CC BY-NC-SA`, `VLSP 2013` 파생 `Model.RDR`·`VnVocab`) 자산과 `2 MiB` 초과 대형 코퍼스의 직접 번들링 (`rej:copyleft-noncommercial-bundling`)
- 신경망 토크나이저, 동적 기계 학습 모델 및 `C++` `lbfgs` 학습기 편입 (`rej:neural-and-dynamic-ml`)
- `unsafe` 메모리 매핑(`mmap`) 기반 사전·FST 파일 로더 (`rej:unsafe-mmap-loader`)

## 2. Workspace and Layer Hierarchy

저장소 루트는 배포 대상 라이브러리 크레이트(`spacy-resf-segmenters`, 내장 압축 사전 `resources/*.zlib` 포함)와 비배포 자동화 크레이트(`crates/xtask`)를 함께 포함하는 Cargo 워크스페이스(`resolver = "3"`)로 구성됩니다 (`DQ-2`, `DQ-16`).

```text
Workspace Root (Cargo.toml, resolver = "3")
├── spacy-resf-segmenters (src/lib.rs, resources/{th_words,zh_dict_small,vi_words}.zlib)
│     └── L5: bridge (doc_builder, tokenizer, extensions, registry)
│           └── L4: langs (40 ISO catalog, active 25 Archetype A packs + active 3 Archetype C th/zh/vi, error router)
│                 └── L3: engines (RawSegmenter::chunk_ranges, rule_pack, affix_fst, trie_dag, morph_lattice)
│                       └── L2: lexicon (SafeDoubleArrayTrie, PrefixMatchIter, FstRuntime, BoundedResourceLoader)
│                             └── L1: span, norm, chunk (RawSubMorpheme, RawMorphemeSpan, NormalizedView, ScriptChunker)
│                                   └── L0: limits, diag (SegmenterLimits, ExplainStep)
└── crates/xtask (crates/xtask/src/main.rs, publish = false)
      └── Pure-Rust RFC 8259 ledger validator (check-ledger) & 6-stage CI runner (ci)
```

내부 `src/` 모듈은 하위 계층에서 상위 계층으로의 역참조가 없는 6계층(`L0`~`L5`) 단방향 비순환 구조를 따르며, `L0`부터 `L3`까지의 코어 알고리즘 계층은 `spacy_language::Language` 오케스트레이터에 의존하지 않도록 격리됩니다 (`DQ-9`).

| 계층 | 모듈 경로 | 단일 책임 | 허용 의존성 경계 |
| --- | --- | --- | --- |
| `L0` | `src/limits.rs`, `src/diag.rs` | 입력·리소스·사전 항목·격자 간선 상한(`SegmenterLimits`) 검증 및 `explain()` 진단 레코드(`ExplainStep`) 포맷팅 | `std`, `spacy_infra::error` |
| `L1` | `src/span.rs`, `src/norm.rs`, `src/chunk.rs` | 원문 바이트 스팬(`RawMorphemeSpan`) 및 하위 형태소(`RawSubMorpheme`) 단조성 검증, 구간별 단조 정규화 뷰(`NormalizedView`) 역투영, 선형 시간 문단·스크립트 청킹(`ScriptChunker`) | `L0`, `spacy_infra`, `spacy_core::Pos` |
| `L2` | `src/lexicon/{mod,trie,fst,loader}.rs` | 불변 `Arc` 기반 `SafeDoubleArrayTrie`와 무할당 전방 접두사 반복자(`PrefixMatchIter`), 순수 Rust `FstRuntime`, 스트리밍 상한 강제 `BoundedResourceLoader` | `L0`~`L1`, `spacy_infra` |
| `L3` | `src/engines/{mod,rule_pack,affix_fst,trie_dag,morph_lattice}.rs` | `RawSegmenter`(`chunk_ranges` 상위 청킹 훅 포함), `SegmentationGranularity`, Stage 0~3 드라이버(청크 `base_offset`의 `sub_morphemes` 가산 포함), `RulePackSpec`·`MorphParadigmAnalyzer`, `TrieDagEngine` 3종 솔버, 평탄 아레나 비재귀 `ScrdrTree` 파서·실행기 및 `MorphLatticeEngine` 계약 | `L0`~`L2`, `spacy_infra`, `spacy_core`, `spacy_language::{defaults, tokenizer::SpecialCaseToken}` (`Language` 의존 금지) |
| `L4` | `src/langs/mod.rs`, `src/langs/a/*.rs`, `src/langs/c/{mod,th,th_lex,zh,zh_lex,vi,vi_lex}.rs` | 39개 언어군(40개 ISO 코드) 정적 카탈로그(`LANGUAGE_CATALOG`), 활성 28개 언어(아키타입 A 25개 + 아키타입 C `th`·`zh`·`vi` 3개 전수), `LANG_ALIASES` 해석, 이연(`Unimplemented`: `O-3`~`O-4`)·무사전(`Config`)·비활성(`E048`) 라우팅 | `L0`~`L3`, `spacy_infra`, `spacy_core::{attrs, lex_attrs}`, `spacy_language::defaults`, `spacy_rules::{builtin_language_spec, resolve_lang_alias}` |
| `L5` | `src/bridge/{mod,doc_builder,tokenizer,extensions,registry}.rs`, `src/lib.rs` | Stage 4 `build_lossless_doc`(`sub_morphemes` 다중 `MorphemeRecord` 투영 포함), `SegmenterDocTokenizer`(`DocTokenizer`), `Token._.morphemes` 확장 투영, `SegmenterLanguageSpec` 어휘 속성 바인딩, `BlankOptions`(`thai_options`, `chinese_options`, `vietnamese_options` 직접 장착 포함) 및 `blank` 파사드 | `L0`~`L4`, `spacy_infra`, `spacy_core`, `spacy_language`, `spacy_rules` |

## 3. Core Data Model, Pipeline Flow, and Error Model

### 3.1 아키타입 A 규칙 컴파일 경계 및 아키타입 B~D 5단계 비파괴 분절 파이프라인 (`DQ-10`, `DQ-20`~`DQ-44`)

본 크레이트는 언어군 특성에 따라 두 가지 실행 경계를 제공합니다.

1. **아키타입 A 정적 규칙 컴파일 및 기본 `Tokenizer` 연동 (`DQ-20`~`DQ-23`, `DQ-26`~`DQ-29`)**:
   - 공백·접사 정규식·특수 예외 기반 25개 언어는 `RulePackSpec::into_defaults(&self) -> Result<LanguageDefaults>`를 통해 언어 중립 기본값 위에 구두점 프리셋(`BasePunctuationPreset`), 기본 예외 제외 술어(`exclude_base_exception`), 접두·접미·중접 정규식, 정적 예외 테이블, 불용어, 정규화 예외, `LIKE_NUM` 및 `IS_CURRENCY` 술어를 결정론적으로 조립하며, 영어(`en`)는 `spacy_rules::builtin_language_spec("en")`에 직접 위임합니다.
   - 러시아어(`ru`)·우크라이나어(`uk`)용 외부 패러다임 분석기 훅(`MorphParadigmAnalyzer`)과 라틴어(`LatinEncliticOptions`)·벵골어(`bn_normalize_view`) 비파괴 보조 확장 API를 함께 제공합니다.
2. **아키타입 B~D 및 커스텀 `RawSegmenter` 5단계 비파괴 분절 파이프라인 (`DQ-10`, `DQ-33`~`DQ-44`)**:
   - 비공백·교착어·형태소 격자 분절기와 사용자 정의 `RawSegmenter`는 `run_segmentation_pipeline`과 `build_lossless_doc`을 거쳐 아래 5단계로 실행됩니다.
   - 아키타입 C 3개 언어 분절기(`ThaiNewmmSegmenter`, `ChineseJiebaSegmenter`, `VietnameseSegmenter`)는 Stage 0에서 `RawSegmenter::chunk_ranges`를 `line_chunk_ranges`(`\r\n` 및 `\n` 개행 경계 전용 청킹)로 오버라이드하여 줄 내부의 한·영 혼합 어휘(`"B超"`, `"100%"`, `"node.js"`), 태국어·비태국어 전이 문맥(`"Helloๆ"`), 베트남어 URL·약어·음절 연쇄가 사전 탐색 전에 절단되지 않도록 보존합니다 (`DQ-33`, `DQ-43`).
   - 태국어(`th`)는 백트래킹 정규식 없이 29개 `tcc_p` 음절 클러스터 규칙을 순수 Rust `char` 슬라이스 매처로 평가하고, `_MAX_GRAPH_SIZE = 50` 간선 절단·단절점(`pos_list.len() == 1`) `visited` BFS 최단 홉 확정·`_PAT_NONTHAI` 및 1~2자음 제외 OOV 복구·유니코드 `char` 인덱스 `100..140` 윈도 `safe_mode`로 동작합니다 (`DQ-35`).
   - 중국어(`zh`)는 `re_han_default` 혼합 블록 위에서 `Q40` 순수 정수 자연로그 가중치 역방향 DP(동점 시 전방 최장 끝점 우선)와 `re_eng` 단일 ASCII 영숫자 연속 버퍼링을 수행하는 `DagDp` 모드와 단일 트라이 `BiMm` 모드, 그리고 순수 정수 `add_word`·`del_word`·`suggest_freq` 어휘 조정을 지원합니다 (`DQ-36`).
   - 베트남어(`vi`)는 백트래킹 정규식 없는 순수 Rust 스캐너로 URL·이메일·날짜/시간·숫자/통화·약어·단위·유니코드 구두점 및 음절을 분리한 뒤, 정확히 단일 ASCII 공백(`" "`, 1바이트)으로 인접한 글자 음절 연쇄에 대해서만 16쌍 구식·신식 성조 비파괴 정칙화 키로 단일 트라이 `BiMm` 모드(기본값) 또는 4음절 `FMM`·고유명사 초기 태깅(문두·구두점 직후 `STOP_WORDS` 가드 포함) 후 평탄 아레나 `ScrdrTree` 비-제자리 문맥 교정을 수행하는 `Rdr` 모드로 복합어를 결합합니다. 결합된 복합어는 원문 바이트 범위(`"Đại học"`)를 그대로 `orig_span`으로 방출하고 밑줄 결합형(`"Đại_học"`)을 `norm_form`에 기록하며, 구성 음절 오프셋을 `RawMorphemeSpan::sub_morphemes`로 전달하여 `Token._.morphemes`에 다중 `MorphemeRecord`로 투영합니다 (`DQ-41`~`DQ-43`).

```text
Input (&str)
  │
  ▼  Stage 0: InputGuard & RawSegmenter::chunk_ranges
  │    - SegmenterLimits::validate_input_len (default <= 16 MiB)
  │    - Default: ScriptChunker (paragraph breaks + script transitions)
  │    - Archetype C override: line_chunk_ranges (\r\n and \n boundaries only, preserving inline mixed scripts)
  ▼  Stage 1: NormalizedView<'a>
  │    - Unmodified chunks take zero-allocation Cow::Borrowed(&str) fast path
  │    - Modified chunks store contiguous monotonic EditSegment byte mappings
  ▼  Stage 2: RawSegmenter::segment_normalized
  │    - Searches PrefixMatchIter / Trie-DAG solvers and projects non-whitespace spans via project_to_original()
  │    - Enforces SegmenterLimits::max_lattice_edges_per_chunk (default <= 65,536)
  ▼  Stage 3: SegmentationGranularity Projection & Monotonic Validation
  │    - Applies WordWithMorph / CliticSplit / MorphemeSplit policy
  │    - Validates non-empty, non-overlapping UTF-8 char boundaries in document-global coordinates
  ▼  Stage 4: LosslessDocBuilder (build_lossless_doc)
       - Absorbs single inter-token ASCII ' ' (0x20) into preceding token's spaces = true
       - Emits leading, consecutive, and non-ASCII whitespace (\t, \r\n, \u{3000}) as Pos::Space tokens
       - Populates POS, LEMMA, NORM, Morphology, and optional Token._.morphemes while asserting Doc::text() == input
```

### 3.2 핵심 자료구조와 무잠금 동시성 모델 (`DQ-8`, `DQ-11`, `DQ-14`, `DQ-34`, `DQ-41`~`DQ-44`)

- **`SafeDoubleArrayTrie` 및 `PrefixMatchIter<'a>`**: 상태·전이·페이로드 배열을 불변 `Arc<[T]>` 슬라이스로 보유하며, `PrefixMatchIter`는 힙 `Vec` 할당 없이 입력 슬라이스에서 일치하는 모든 접두사(`TrieMatch`)를 바이트 길이 오름차순으로 방출합니다. 내장 압축 사전은 `OnceLock<Arc<_>>`를 통해 프로세스당 최초 1회만 해제·구축된 뒤 모든 스레드에서 무잠금으로 공유됩니다.
- **`TrieDagEngine` 3종 솔버 (`DagShortestPathSolver`, `DagWeightedDpSolver`, `BiMmSolver`) 및 평탄 아레나 `ScrdrTree`**: `DagShortestPathSolver`는 경계 마스크와 `visited` 정점 추적으로 `O(V + E)` 최소 홉 경로를 탐색하고, `DagWeightedDpSolver`는 부동소수점 없이 `Q40` 고정소수점 `i64` 역방향 DP를 수행하며, `BiMmSolver`는 역방향 트라이 중복 적재 없이 단일 정방향 트라이 1회 스캔으로 `FMM`과 `BMM`을 동시에 추출하여 총 토큰 수 최소, 단일 유닛 수 최소, `BiMmTieBreak`(기본 `PreferBmm`) 순서로 동점을 해소합니다. `ScrdrTree`는 재귀 포인터 없이 불변 `Arc<[ScrdrNode]>`(`except_child`, `else_sibling` `u32` 인덱스), 사전 컴파일된 원자 조건절 슬라이스(`Arc<[ScrdrPredicate]>`), 중복 제거 심벌 풀(`Arc<str>`)을 보유하며, 최대 들여쓰기 깊이(`MAX_SCRDR_DEPTH = 64`)와 노드 방문 상한(`SegmenterLimits::max_lattice_edges_per_chunk`) 아래 5-음절 슬라이딩 윈도(`ScrdrContext`)를 무할당 비재귀 루프와 비-제자리 시퀀스 평가기(`evaluate_sequence`)로 실행합니다.
- **`SegmenterDocTokenizer` 및 `BlankOptions` 직접 장착 경로**: 인메모리·내장 사전 및 인메모리 `.RDR` 규칙 모드에서는 `is_serializable() == true`를, 외부 파일(`BoundedResourceLoader::read_file_bytes` 기반 `'#'` 시작 어휘 비손실 로더 및 외부 `.RDR` 로더) 참조 모드에서는 `is_serializable() == false`를 반환합니다. `BlankOptions`에 `ThaiNewmmOptions`, `ChineseJiebaOptions`, 또는 `VietnameseOptions`가 지정되면 무인자 기본 팩토리를 우회하여 전달된 옵션으로 생성한 분절기와 직렬화 플래그를 `Language`에 직접 장착하고 `th`(`STOP_WORDS` 1,006개, `LIKE_NUM`)·`zh`(`STOP_WORDS` 1,892개, `LIKE_NUM`)·`vi`(`STOP_WORDS` 3,513개 [원본 유효 1,942개 + 공백 보존 복합어 대응 1,571개], `LIKE_NUM`) 어휘 속성을 바인딩합니다.

### 3.3 통합 에러 모델 (`DQ-13`, `DQ-14`, `DQ-38`, `DQ-40`, `DQ-41`)

외부 에러 타입을 공개 시그니처에 노출하지 않고 `spacy_infra::error::SpacyError` 하나로 전파합니다. 사용자에게 출력되는 `Display` 문자열에는 내부 원장 표지(`DD:`)를 포함하지 않습니다.

| 오류 상황 | 반환 변형 (`SpacyError`) | 비고 |
| --- | --- | --- |
| 입력 바이트·리소스 크기·사전 항목 수·격자 간선/트리 방문 상한 초과, `.RDR` 구문·깊이(`> 64`) 오류, 비정렬 스팬·청크 | `SpacyError::InvalidInput` | `SegmenterLimits`, `ScrdrTree` 경계 파서 및 UTF-8 경계 검증기 강제 |
| `bundled-dicts` 비활성화 빌드에서 외부·인메모리 사전 없이 아키타입 C 초기화, 또는 규칙 트리 없는 `VietnameseSegmentMode::Rdr` 선택 | `SpacyError::Config` | 빈 사전 단자어/단음절 무음 폴백 전면 금지 (`DQ-38`, `DQ-43`) |
| 파일 열기 및 스트림 읽기 실패 | `SpacyError::Io` | `BoundedResourceLoader` 스트리밍 I/O |
| `zlib` 압축 폭탄 한도 초과 또는 비직렬화 모드 `to_bytes` 호출 | `SpacyError::Serialization` | `zlib_decompress_with_limit` 및 `SegmenterDocTokenizer` |
| 미등록 ISO 언어 코드 또는 비활성화된 `lang-*` 피처 호출 | `SpacyError::Domain { code: "E048", .. }` | 무음 공백 분절 폴백 금지 |
| `Token._.morphemes` 중복 등록 (`force == false`) | `SpacyError::Domain { code: "E090", .. }` | `force == true`일 때만 덮어쓰기 허용 |
| 피처는 활성화되었으나 아직 구현이 이연된 언어 팩 호출 | `SpacyError::Unimplemented { deferred_id }` | `"O-3"`(아키타입 B), `"O-4"`(아키타입 D) 이연 식별자 명시 |

## 4. External Dependencies and Isolation Boundaries

### 4.1 승인된 외부 크레이트 목록 (`DQ-3`)

모든 외부 의존성은 루트 `Cargo.toml`의 `[workspace.dependencies]` 한 곳에만 `version = "1", default-features = false`로 선언하며, `crates/xtask`는 외부 의존성 0개의 순수 표준 라이브러리로 동작합니다.

| 크레이트명 (`lib` 식별자) | 라이선스 | 도입 사유 | 소비 및 격리 위치 |
| --- | --- | --- | --- |
| `spacy-resf-infra` (`spacy_infra`) | `MIT` | 통합 `SpacyError`, `Config`, `RegistryHub`, 경계 `zlib`·JSONL·MessagePack 직렬화 | `L0`~`L5` 에러 전파, `L2` `BoundedResourceLoader`, `L5` 레지스트리·직렬화 |
| `spacy-resf-core` (`spacy_core`) | `MIT` | `Vocab`, `Doc`, `Token`, `Pos`, `AttrId`, `lex_attrs`, `Morphology`, `ExtValue` | `L1`·`L3` `Pos`, `L4` 어휘 속성(`LIKE_NUM`, `IS_CURRENCY`), `L5` `doc_builder`·`extensions` |
| `spacy-resf-language` (`spacy_language`) | `MIT` | `DocTokenizer`, `DocTokenizerFactory`, `LanguageDefaults`, `LanguageSpec`, `SpecialCaseToken`, `LanguageRegistry`, `Language` | `L3`·`L4`는 `defaults` 및 `SpecialCaseToken`만 소비하며, `Language` 오케스트레이터는 `L5` (`src/bridge/*`) 전용으로 격리 |
| `spacy-resf-rules` (`spacy_rules`) | `MIT` | `LANG_ALIASES` 별칭 해석(`resolve_lang_alias`), 영어 기준선 스펙(`builtin_language_spec("en")`) 및 내장 규칙 파이프 팩토리(`builtin_factory_registry`) | `L4` (`src/langs/mod.rs` 별칭 해석, `src/langs/a/en.rs` 영어 위임) 및 `L5` (`src/bridge/registry.rs` 파이프라인 조립) |

### 4.2 3단 Cargo Feature Flag 매트릭스 및 내장 압축 사전 (`DQ-5`, `DQ-12`, `DQ-35`~`DQ-37`, `DQ-42`)

1. **사전 번들링 게이트 (`bundled-dicts`, 기본 활성화)**: 허용 라이선스(`Apache-2.0`, `MIT`, `BSD`, `CC0-1.0`, `CC BY-SA 4.0`)를 충족하면서 언어당 비압축 크기 `2 MiB`(`MAX_BUNDLED_DICT_BYTES`) 이하인 핵심 어휘 사전만 `zlib` 압축 바이너리로 내장합니다. 현재 다음 3종이 수록되어 있습니다:
   - `resources/th_words.zlib`: `PyThaiNLP` `words_th.txt`(`CC0-1.0`), 고유 어휘 `62,106`개, 비압축 `1,520,230` 바이트 -> 압축 `301,233` 바이트.
   - `resources/zh_dict_small.zlib`: `Jieba` `extra_dict/dict.txt.small` 품사 열 제거본(`MIT`), 고유 어휘 `109,750`개, 비압축 `1,294,008` 바이트 -> 압축 `584,868` 바이트.
   - `resources/vi_words.zlib`: `Wiktionary` / `kaikki.org` 베트남어 표제어 정제본(`CC BY-SA 4.0`, `2..=5` 음절 순수 베트남어 복합어, 속담·구·관용구 제외 및 16쌍 성조 정칙화), 고유 어휘 `41,723`개, 비압축 `533,470` 바이트 -> 압축 `166,224` 바이트 (`VLSP 2013`·`GPL` 파생 `.RDR` 모델 및 사전은 미포함하며 런타임 `BoundedResourceLoader` 외부 주입으로만 격리).
2. **아키타입 엔진 게이트**: `archetype-a`(기본 활성화), `archetype-b`, `archetype-c`, `archetype-d`는 `src/engines/` 하위 각 아키타입 전용 모듈을 조건부 컴파일합니다.
3. **언어별 및 통합 게이트**: 40개 `lang-<iso>` 피처는 각각 대응하는 `archetype-*` 피처를 활성화하며, 말레이어 피처 `lang-ms`는 엔진 공유를 위해 `["archetype-b", "lang-id"]`를 함께 활성화합니다. `all-languages`는 40개 언어 피처 전량을 활성화하며 `[package.metadata.docs.rs]`의 기본 문서화 피처로 지정되어 있습니다.

## 5. Known Limitations and Deferred Scope

현재 코드베이스에는 아키타입 A 25개 언어 전수 규칙 팩과 아키타입 C 비공백·음절 결합 3개 언어(`th`, `zh`, `vi`) 전수 엔진 및 분절기(총 **28개 활성 언어**)가 구현되어 오프라인 골든 JSONL Parity 하네스로 검증됩니다 (`DQ-26`, `DQ-30`, `DQ-32`~`DQ-44`). 잔여 **11개 언어군(12개 ISO 코드)**의 규칙·사전 통합은 아래 이연 항목(`O-3`, `O-4`)으로 관리되며, 구현 전 호출 시 무음 폴백 없이 `SpacyError::Unimplemented`를 반환합니다.

| 이연 ID | 상태 | 대상 아키타입 | 이연 언어 범위 및 처분 현황 | 현재 동작 계약 |
| --- | --- | --- | --- | --- |
| `O-1` | `닫힘` (`소비`) | `ArchetypeA` | 아키타입 A 25개 공백·정규식·예외 규칙 언어 전수 구현 완료 | 피처 활성 시 네이티브 `LanguageSpec` / `blank` 정상 동작, 비활성 시 `E048` |
| `O-2` | `닫힘` (`소비`) | `ArchetypeC` | 공통 `TrieDagEngine` 3종 솔버, 평탄 아레나 `ScrdrTree` 엔진 및 아키타입 C 3개 언어(`th`, `zh`, `vi`) 전수 구현 완료 | 피처 활성 시 `SegmenterDocTokenizer` 정상 동작(무사전 빌드 미주입 시 `SpacyError::Config`), 비활성 시 `E048` |
| `O-3` | `살아 있음` | `ArchetypeB` | 9개 교착어·접사/접어·FST 언어군 / 10개 ISO 코드 (`id`/`ms`, `tl`, `fa`, `ur`, `he`, `ar`, `tr`, `fi`, `hu`) | 피처 활성 시 `Unimplemented { deferred_id: "O-3" }`, 비활성 시 `E048` |
| `O-4` | `살아 있음` | `ArchetypeD` | 2개 형태소 격자 언어 (`ko`, `ja`) | 피처 활성 시 `Unimplemented { deferred_id: "O-4" }`, 비활성 시 `E048` |
