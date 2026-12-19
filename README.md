# BiHypoRAG

방향성 가상 질의 브리지 그래프(`Q+ -> Q-/body`)와 양방향 국소 연속성(`NEXT`), 그리고 단 1회의 경량 브리지 확장을 결합한 멀티홉 질의응답 RAG 프레임워크입니다. 별도의 교차 인코더 재순위(reranker) 모델이나 임의의 유사도 임계치 없이 단일 파이프라인으로 동작합니다.

---

## 핵심 아키텍처

1. **Stage 1 — 고정 문장 수 청킹, 병렬 `Q-`/`Q+` 매핑 및 오프라인 이중 그래프 구축** (`models/bihypo/chunker.py`, `models/bihypo/indexer.py`)
   - 문서를 최대 `MAX_CHUNK_SENTENCES`(기본 8문장) 단위로 분할하고 동일 문서 내 인접 청크 사이에 양방향 `NEXT` 간선을 연결합니다.
   - 각 청크에 대해 병렬 LLM 호출로 해당 청크만으로 직접 답할 수 있는 내향 질문(`Q-`)과 후속 문서를 추가로 조회해야 하는 외향 질문(`Q+`)을 생성합니다.
   - 원문(`body_embedding`), 내향 질문(`q_minus_embedding`), 외향 질문(`q_plus_embedding`)을 각각 독립된 2560차원 Neo4j 벡터·전문 인덱스에 분리 색인한 뒤, 임계치 없이 `Q+`의 질의 모드 임베딩으로 타 문서의 `Q-`·`body` 인덱스를 조준하는 상위 `HOP_LINK_LIMIT`(기본 5)개의 방향성 `HOP` 간선을 구축합니다.

2. **Stage 2 — 재순위 모델 없는 3채널 병렬 RRF 및 가중치 그래프 탐색** (`models/bihypo/retriever.py`)
   - `Q-`, `body`, `Q+` 세 채널의 벡터·전문 검색을 한 번의 병렬 호출로 조회해 RRF(Reciprocal Rank Fusion)로 통합합니다.
   - 별도 재순위 모델 없이 임베딩 코사인 유사도와 정규화 RRF 점수의 선형 결합(`(1 - α)·cos + α·norm_rrf`, 기본 `α = 0.35`)으로 1차 시드 후보를 정렬합니다.
   - 간선 가중치(`edge_score`) 내림차순으로 1-홉 방향성 `HOP` 간선과 양방향 인접 `NEXT` 간선을 탐색하고 홉 감쇠율(`HOP_DECAY = 0.90`)을 반영합니다.

3. **Stage 3 — 국소 문맥 연속화 및 1회 경량 브리지 확장** (`models/bihypo/retriever.py`, `models/bihypo/graphrag.py`)
   - 1차 탐색 상위 문서에 `NEXT` 인접 창(`±1` 청크, `NEXT_CONTEXT_WINDOW = 1`)을 병합해 청크 경계로 잘린 문맥을 복원합니다.
   - 단 1회의 경량 LLM 호출(`RAG_ENABLE_BRIDGE_EXPANSION=true`)로 누락된 연결 단서를 묻는 후속 브리지 질의(최대 2개)를 생성해 병렬 그래프 재검색을 수행하고, Bridge RRF(`BRIDGE_RRF_K = 20`, `BRIDGE_FOLLOWUP_WEIGHT = 0.85`)로 결합한 뒤 간결한 단답을 생성합니다.

---

## 실험 결과

- **평가 조건**: `MuSiQue` (`n=2,417`, 17,629문서), `2WikiMultiHopQA` (`n=12,576`, 54,957문서), `HotpotQA` (`n=7,405`, 66,581문서) 전체 검증 세트(총 22,398개 질의, 139,167개 문서, 샘플링 없음)에서 동일 생성 LLM(`Gemma-4-31B-IT`, 온도 `0.0`)과 동일 2560차원 임베딩(`Qwen3-Embedding-4B`), 재순위 모델 미사용, 결정론적 QA/IR 지표 기준으로 비교했습니다(QA 정확도 지표 전 비교군 대비 `N=10,000` 쌍별 부트스트랩 본페로니 보정 `p_bonf = 0.0006`).

### 메인 3×4 공정 비교

| Dataset | Model | EM | Token F1 | R@10 | FactR@10 | Latency (s) | Index Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MuSiQue** (`n=2,417`) | **BiHypoRAG** | **0.2946** | **0.3731** | **0.7820** | **0.7283** | 9.56 | 41m 47s |
| | HopRAG | 0.2540 | 0.3220 | 0.7053 | 0.7053 | 128.62 | 1h 49m 55s |
| | MS-GraphRAG | 0.2342 | 0.2926 | 0.5473 | 0.5226 | 22.74 | 6h 01m 27s |
| | Naive RAG | 0.1982 | 0.2535 | 0.5998 | 0.5085 | **4.73** | **6m 55s** |
| **2WikiMultiHopQA** (`n=12,576`) | **BiHypoRAG** | **0.5872** | **0.6589** | **0.9754** | **0.9502** | 5.94 | 2h 01m 14s |
| | HopRAG | 0.3975 | 0.4399 | 0.7817 | 0.7677 | 139.90 | 5h 13m 27s |
| | MS-GraphRAG | 0.2860 | 0.3266 | 0.5891 | 0.5777 | 29.62 | 18h 11m 55s |
| | Naive RAG | 0.1948 | 0.2233 | 0.5777 | 0.5608 | **3.19** | **~27m (est.)** |
| **HotpotQA** (`n=7,405`) | **BiHypoRAG** | **0.5538** | **0.6857** | **0.9111** | **0.9134** | 6.01 | 3h 55m 13s |
| | HopRAG | 0.5310 | 0.6574 | 0.9086 | 0.9113 | 126.77 | 8h 19m 33s |
| | MS-GraphRAG | 0.4591 | 0.5748 | 0.7111 | 0.7151 | 40.19 | 22h 17m 32s |
| | Naive RAG | 0.4319 | 0.5344 | 0.7921 | 0.7949 | **3.59** | **30m 36s** |

> 참고: `MS-GraphRAG`는 공식 `LocalSearch` 산출물·문맥 구성을 유지한 채 단답형 출력 프롬프트 정렬 및 코퍼스당 1회 엔진 적재 캐싱을 적용했습니다. `HopRAG`는 원작 색인 프롬프트 입력 길이를 `32,000`자로 확장해 3개 코퍼스 전체 문서(100%)를 누락 없이 색인·평가한 결과입니다.

### 핵심 Ablation 및 메커니즘 요약 (`EM / FactR@10`)

| Variant | MuSiQue (`n=2,417`) | 2WikiMultiHopQA (`n=12,576`) | HotpotQA (`n=7,405`) |
| :--- | :---: | :---: | :---: |
| Body only (`A1`) | 0.2122 / 0.5493 | 0.3116 / 0.6887 | 0.4774 / 0.8544 |
| Single-pass graph (`A4`) | 0.2251 / 0.5681 | 0.3838 / 0.7693 | 0.4853 / 0.8618 |
| Body + 1-round bridge (`A2`) | 0.2784 / 0.6372 | 0.5674 / 0.9162 | **0.5650 / 0.9361** |
| **Full (Graph + Bridge)** | **0.2946 / 0.7283** | **0.5872 / 0.9502** | 0.5538 / 0.9134 |

- **효율성**: `MS-GraphRAG` 대비 색인 시간을 5.7–9.0배, 질의 지연시간을 2.4–6.7배 단축했으며 `HopRAG` 대비 색인 시간을 2.1–2.6배, 질의 지연시간을 13.5–23.6배 줄였습니다.
- **근거 회수 병목 개선**: 전체 근거 회수율(`R@10 = 1.0`)이 `2WikiMultiHopQA` 94.06%, `HotpotQA` 83.96%, `MuSiQue` 54.41%로 `Naive RAG`(29.17% / 62.61% / 29.38%) 대비 크게 향상되었습니다.
- **이중 그래프 기여 (`MuSiQue`)**: 단일 패스에서 `HOP` 간선 제거(`S1`) 시 `EM -3.31%p` (`p = 0.0002`), 브리지 결합 상태에서 국소 `NEXT ±1` 연속성 제거(`C8`) 시 `FactR@10 -9.82%p` 및 `EM -1.65%p` (`p = 0.0034`)가 감소했습니다.
- **재순위 없는 결합 안정성 (`MuSiQue`)**: `α ∈ [0.0, 1.0]` 전 구간에서 `EM 0.2917–0.2962` (`p = 0.577–1.000`)로 일관된 성능을 유지했습니다.

---

## 디렉토리 구조

```text
core/
  config.py               # 환경변수 단일 진입점 및 전체 실험 파라미터(RAGConfig)
  neo4j_service.py        # Neo4j 비동기 드라이버 관리
  vllm_client.py          # OpenAI 호환 생성·임베딩 비동기 클라이언트
models/
  bihypo/
    chunker.py            # 고정 문장 수 청킹 및 병렬 Q-/Q+ 매핑
    indexer.py            # Neo4j 스키마, 3채널 색인, 방향성 HOP 및 NEXT 간선 생성
    retriever.py          # 병렬 3채널 하이브리드 검색, 점수 결합, HOP/NEXT 탐색, 브리지 확장
    text_utils.py         # 텍스트 정규화, 쿼리 이스케이프, 코사인 유사도, 문맥 조합
    graphrag.py           # 색인·검색·답변 생성 통합 진입 클래스
  naive/                  # 비교군 1: 기본 문장 벡터 검색 RAG
  hoprag/                 # 비교군 2: HopRAG 공식 구현 연동 실행기
  ms_graphrag/            # 비교군 3: MS-GraphRAG 공식 구현 연동 실행기
cli/
  index.py                # 통합 색인 실행기
  benchmark.py            # 통합 벤치마크 실행 및 표준 지표 기록
data/
  prepare_benchmarks.py   # HotpotQA, 2WikiMultiHopQA, MuSiQue 전체 검증 세트 생성기
utils/
  prompts.py              # Q-/Q+ 매핑, 브리지 확장, 답변 생성 프롬프트
  metrics.py              # 결정론적 QA/IR 표준 평가 지표
  abstain.py              # 답변 거부 문구 판별기
  reporting.py            # 요약/상세/추적/오류 분석 JSONL 출력기
scripts/
  check_env.py            # 생성·임베딩·Neo4j 연결 상태 점검
  check_indexes.py        # Neo4j 인덱스 및 노드/간선 통계 조회
  reset_neo4j.py          # Neo4j 데이터베이스 초기화
  kfold_analysis.py       # K-fold 평균·표준편차·신뢰구간 집계
  paired_bootstrap.py     # 비교군 대비 질의 단위 Paired Bootstrap 유의성 검정
  ablation_summary.py     # 3×4 심층 병목·홉 분석 및 Ablation 쌍별 부트스트랩 집계
  lib.sh                  # 실행 스크립트 공통 환경 유틸리티
tests/                    # 단위 테스트 및 실서버 연동 테스트
```

---

## 주요 환경변수 및 Ablation 토글

모든 설정은 [core/config.py](core/config.py)의 `RAGConfig`에서 일괄 관리합니다.

| 환경변수 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `RAG_RERANK_FREE_ALPHA` | `0.35` | 코사인 유사도와 정규화 RRF/간선 점수 결합 가중치 `α` (`0.0`~`1.0`) |
| `RAG_HOP_TARGET` | `q_minus_body` | 오프라인 `HOP` 연결 대상 (`q_minus_body`, `body_knn`, `q_plus`) |
| `RAG_ENABLE_BRIDGE_EXPANSION` | `true` | Stage 3 1회 경량 브리지 후속 질의 확장 활성화 |
| `RAG_USE_HOP_EDGES` | `true` | 교차 문서 `HOP` 간선 탐색 사용 여부 |
| `RAG_USE_NEXT_EDGES` | `true` | 문서 내 양방향 `NEXT` 간선 탐색 사용 여부 |
| `RAG_USE_WEIGHTED_HOP` | `true` | `HOP` 탐색 시 간선 유사도 가중치(`edge_score`) 반영 여부 |
| `RAG_NEXT_CONTEXT_WINDOW` | `1` | 최종/브리지 문맥 구성 시 병합할 인접 `NEXT` 청크 반경 (`±1`) |
| `RAG_GRAPH_HOP_DEPTH` | `1` | 1차 그래프 탐색 깊이 (`0`~`2`) |
| `RAG_ABLATION_Q_MINUS` | `true` | 1차 검색 시 `Q-` 채널 사용 여부 |
| `RAG_ABLATION_Q_PLUS` | `true` | 1차 검색 시 `Q+` 채널 사용 여부 |

---

## 빠른 시작

### 1. 환경 설치 및 설정
```bash
uv venv .venv --python 3.12
VIRTUAL_ENV=.venv uv pip install -e ".[dev]"
# 비교군(MS-GraphRAG, HopRAG)까지 함께 실행할 경우:
# VIRTUAL_ENV=.venv uv pip install -e ".[dev,baselines]"
# VIRTUAL_ENV=.venv uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

`.env.example`을 복사해 `.env`를 만들고 Neo4j, 생성 LLM, 임베딩 서버(2560차원) 접속 정보를 기입합니다. 모든 환경변수와 시스템 설정은 [core/config.py](core/config.py) 한 곳에서만 읽습니다.

```bash
cp .env.example .env
.venv/bin/python scripts/check_env.py
```

### 2. 전체 벤치마크 데이터셋 준비 (샘플링 없음)
HotpotQA, 2WikiMultiHopQA, MuSiQue 전체 검증 세트를 통합 스키마로 변환합니다.

```bash
.venv/bin/python data/prepare_benchmarks.py --dataset all
```

### 3. 색인 및 벤치마크 실행
```bash
# 1) Neo4j 색인 (예: MuSiQue)
./run_index.sh --model bihypo --dataset data/musique/corpus --corpus-tag musique

# 2) 단일 모델 벤치마크 실행 (--output-dir 지정 시 중단 후 체크포인트 자동 이어하기)
./run_benchmark.sh --model bihypo --queries data/musique/queries.json --corpus-tag musique --output-dir data/results/musique_run

# 3) 4종 모델(naive, bihypo, hoprag, ms_graphrag) 일괄 비교 실행
./run_benchmark.sh --all --queries data/musique/queries.json --corpus-tag musique
```

- **이어하기 및 결과 기록**: 색인은 Neo4j에 이미 적재된 문서를 자동 건너뛰고 남은 문서부터 이어서 진행하며, 벤치마크는 완료된 질의마다 `.checkpoint.jsonl`에 즉시 기록하고 결과 JSON의 `config` 항목에 실행 설정 스냅샷을 함께 저장합니다. `MuSiQue`는 `answer_aliases` 목록 전체 중 최댓값으로 정확도를 산출합니다.

### 4. 통계 분석 및 테스트
```bash
# K-fold 집계 및 Paired Bootstrap 검정
.venv/bin/python scripts/kfold_analysis.py --run-dir data/results/<TIMESTAMP>
.venv/bin/python scripts/paired_bootstrap.py \
  --bihypo data/results/<TIMESTAMP>/bihypo/musique/bihypo_musique.json \
  --baselines data/results/<TIMESTAMP>/{naive,hoprag,ms_graphrag}/musique/*.json \
  --out-dir data/results/<TIMESTAMP>

# 3×4 심층 병목·홉 분석 및 Ablation 쌍별 부트스트랩 집계
.venv/bin/python scripts/ablation_summary.py \
  --exp-dir data/results/exp_3x4 \
  --deep-dive \
  --ablation-dir data/results/exp_ablation

# 단위 테스트 (외부 서버 불필요)
.venv/bin/pytest -v -m "not integration"

# 실서버 연동 테스트 (.env 및 Neo4j 필요)
.venv/bin/pytest -v -m integration
```

---

## 관련 문서
- 개발·설계 원칙: [AGENTS.md](AGENTS.md)
