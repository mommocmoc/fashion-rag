# 📋 FashionRAG 프로젝트 개발 & 고도화 백로그 (Backlog)

> **프로젝트 목적**: AI 에이전트 엔지니어 포트폴리오를 위한 **Agentic Multimodal Fashion RAG** 구축  
> **최종 수정일**: 2026-08-10

---

## 🎯 현재 상태 및 점검 요약 (Current Status)

- [x] **기본 RAG 파이프라인**: Gemini Embedding 2 + Qdrant Named Vectors (`text_vector`, `image_vector`) 구축 완료
- [x] **LangGraph 워크플로우**: Router ➔ Search ➔ Evaluator (Self-Correction Loop) ➔ Generator 구현 완료
- [x] **API & UI**: FastAPI 기반 멀티모달 챗봇 API 및 Web UI 구성 완료
- [x] **기본 Eval Harness**: `Category Precision@1`, `Average Latency` 측정 모듈 동작 확인

---

## 📌 우선순위별 구현 백로그 (Priority Backlog)

### 🔥 [P0] LLM Reranker 노드 설계 및 도입 (완료)
> **목적**: 코사인 유사도 검색 결과의 한계를 보완하고, 패션 의도/스타일 매칭 정밀도 대폭 향상

- [x] **LangGraph `reranker_node` 개발** ([workflow.py](file:///Users/deute1615/fashion-rag/src/agent/workflow.py))
  - [x] Search 노드 후단, Evaluator 노드 전단에 `reranker_node` 삽입
  - [x] Top-10 검색 결과에 대해 Gemini 3.5 Flash-Lite 기반 Structured Reranking Prompt 작성
  - [x] 쿼리의 문맥적 의도(계절감, 스타일, TPO)와 Candidate 아이템 메타데이터 간 점수(0~1.0) 및 추천 이유 산출
- [x] **Reranker 점수 기반 Top-K 재정렬 및 Evaluator 연동**
  - [x] Reranked Score 기준 재정렬 후 Top 4~5 추출
  - [x] Reranker 추천 이유(`reasoning`)를 final response 생성 노드에 전달하도록 State 확장

---

### ⚡ [P1] RAG 파이프라인 & Vector DB 검색 고도화 (완료)

- [x] **Joint Multimodal Vector (`image_text_multi_vector`) 구축 및 인덱싱**
  - [x] Gemini Embedding 2 `embed_image_text` 결합 임베딩 함수 개발 ([gemini.py](file:///Users/deute1615/fashion-rag/src/embeddings/gemini.py))
  - [x] Qdrant 3 Named Vectors 스키마 확장 (`text_vector`, `image_vector`, `image_text_multi_vector`) ([qdrant.py](file:///Users/deute1615/fashion-rag/src/vectorstore/qdrant.py))
  - [x] LangGraph Router & Search 노드에서 멀티모달 쿼리 시 결합 벡터 검색 (`search_by_image_text`) 자동 분기 ([workflow.py](file:///Users/deute1615/fashion-rag/src/agent/workflow.py))
- [x] **Qdrant Cloud 연동 및 마이그레이션 모듈 개발**
  - [x] `QDRANT_URL` 및 `QDRANT_API_KEY` 연동 지원 (Cloud -> Docker -> Local Disk 자동 Fallback) ([qdrant.py](file:///Users/deute1615/fashion-rag/src/vectorstore/qdrant.py))
  - [x] 로컬 벡터 데이터를 Qdrant Cloud로 자동 마이그레이션하는 스크립트 작성 ([migrate_to_cloud.py](file:///Users/deute1615/fashion-rag/src/vectorstore/migrate_to_cloud.py))

---

### 📊 [P1] 정량적 평가 (Eval Harness) 확장 (완료)

- [x] **Benchmark Test Set 확장** ([queries.jsonl](file:///Users/deute1615/fashion-rag/eval/queries.jsonl))
  - [x] 90개 다국어 & 동적 품목 연동 멀티모달 쿼리로 전면 개편 (Text KR: 15, Text EN: 15, Image-Only: 30, Multimodal: 30)
- [x] **노드별(Node-wise Granular Evaluation) 독립 정량 지표 산출** ([run_eval.py](file:///Users/deute1615/fashion-rag/eval/run_eval.py))
  - [x] **Node 1 (Intent Parsing)**: Category Extraction Accuracy **98.9%** | Color Extraction Accuracy **80.0%**
  - [x] **Node 2 (Retrieval & Filter)**: Candidate Pool Hit-Rate@10 **98.9%** | Fallback Count **0건**
  - [x] **Node 3 (LLM Reranker)**: Reranked Precision@1 **98.9%** | MRR@5 **0.989** | NDCG@5 **0.989**
  - [x] `Overall Latency P50 / P95`: **5,066ms / 6,911ms**
  - [x] 평가 종합 리포트 [results.json](file:///Users/deute1615/fashion-rag/eval/results.json)에 구조화 자동 보존

---

### 🛠️ [P2] DX, 가시성 (UI/UX) 및 예외 처리 (완료)

- [x] **Agent Reasoning Trace UI 시각화** ([app.js](file:///Users/deute1615/fashion-rag/src/api/static/app.js), [index.html](file:///Users/deute1615/fashion-rag/src/api/static/index.html), [styles.css](file:///Users/deute1615/fashion-rag/src/api/static/styles.css))
  - [x] 에이전트의 판단 과정(`reasoning_logs`), Intent Parsing 결과, Reranker 점수/이유를 웹 UI 스텝 카드 및 추천 상품 태그로 시각화
  - [x] Eval Harness 대시보드에 MRR@5, NDCG@5 및 P50/P95 Latency 통합 시각화
- [x] **에러 핸들링 & Logging 강화**
  - [x] Gemini API 및 Intent Parser 예외 처리 강화
  - [x] Qdrant Local Disk 락 및 싱글톤 세션 예외 핸들링 모듈 구성

---

### 🚀 [P3] CI/CD 및 배포 인프라

- [ ] **GitHub Actions CI Pipeline 구축** ([.github/workflows/eval.yml](file:///Users/deute1615/fashion-rag/.github/workflows/eval.yml))
  - [ ] PR 생성 시마다 `eval/run_eval.py` 자동 실행 및 결과를 PR 댓글/Artifact로 리포팅
- [ ] **Cloud Run & Docker 서빙 최적화**
  - [ ] [docker-compose.yml](file:///Users/deute1615/fashion-rag/docker-compose.yml) 내 FastAPI 백엔드 + Qdrant 컨테이너 프로덕션 환경 검증
