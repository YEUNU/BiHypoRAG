# BiHypoRAG

방향성 가상 질의 브리지 그래프(Bidirectional Hypothetical-Query Bridge Graph) 기반 멀티홉 질의응답 RAG 프레임워크입니다. 한국정보처리학회논문지(KTSDE) 초청 확장판 연구·실험을 위해 설계되었으며, 별도 재순위(reranker) 모델이나 임의의 임계치 규칙 없이 **단일 파이프라인**으로 동작합니다.

---

## 핵심 아키텍처

1. **고정 문장 수 청킹 및 병렬 매핑** (`models/bihypo/chunker.py`)
   - 문서를 최대 `MAX_CHUNK_SENTENCES`(기본 8문장) 단위로 분할하고, 각 청크에 대해 병렬로 두 방향의 가상 질문을 생성합니다.
   - `Q-` (내향 질문): 해당 청크만으로 직접 답할 수 있는 사실 질문
   - `Q+` (외향 브리지 질문): 해당 청크의 개체·사건을 근거로 다른 문서의 추가 정보를 요구하는 연결 질문
2. **채널 분리 색인 및 오프라인 방향성 HOP 그래프** (`models/bihypo/indexer.py`)
   - 본문(`body_embedding`), 내향 질문(`q_minus_embedding`), 외향 질문(`q_plus_embedding`)을 각각 분리된 Neo4j 벡터·전문 인덱스로 색인합니다.
   - 색인 종료 후 `Q+`의 질의 모드 임베딩으로 다른 문서의 `Q-` 및 본문 인덱스를 조회해, 점수 임계치 없이 상위 `HOP_LINK_LIMIT`개의 방향성 `HOP` 간선을 구축합니다.
3. **단일 패스 병렬 다중 채널 검색 및 가중치 그래프 탐색** (`models/bihypo/retriever.py`, `models/bihypo/graphrag.py`)
   - 질의 재작성 변형과 `Q-`/`body`/`Q+` 3개 채널을 한 번의 병렬 호출로 조회해 RRF(Reciprocal Rank Fusion)로 결합합니다.
   - 별도 재순위 모델 없이 임베딩 코사인 유사도와 정규화 RRF 점수의 가중 합(`(1 - α)·cos + α·norm_rrf`)으로 순위를 매깁니다.
   - 간선 가중치(`edge_score`) 내림차순으로 `HOP` 간선과 양방향 인접 문맥(`NEXT`)을 탐색하고 홉 감쇠율(`HOP_DECAY`)을 반영해 최종 문맥을 구성하고 답변을 생성합니다.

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
    indexer.py            # Neo4j 스키마, 청크 적재, 방향성 HOP 간선 생성
    retriever.py          # 병렬 3채널 하이브리드 검색, 점수 결합, HOP/NEXT 탐색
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
  prompts.py              # Q-/Q+ 매핑, 질의 재작성, 답변 생성 프롬프트
  metrics.py              # 결정론적 QA/IR 표준 평가 지표
  abstain.py              # 답변 거부 문구 판별기
  reporting.py            # 요약/상세/추적/오류 분석 JSONL 출력기
scripts/
  check_env.py            # 생성·임베딩·Neo4j 연결 상태 점검
  check_indexes.py        # Neo4j 인덱스 및 노드/간선 통계 조회
  reset_neo4j.py          # Neo4j 데이터베이스 초기화
  kfold_analysis.py       # K-fold 평균·표준편차·신뢰구간 집계
  paired_bootstrap.py     # 비교군 대비 질의 단위 Paired Bootstrap 유의성 검정
tests/                    # 단위 테스트 및 실서버 연동 테스트
```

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

# 단위 테스트 (외부 서버 불필요)
.venv/bin/pytest -v -m "not integration"

# 실서버 연동 테스트 (.env 및 Neo4j 필요)
.venv/bin/pytest -v -m integration
```

---

## 관련 문서
- 개발·설계 원칙: [AGENTS.md](AGENTS.md)
