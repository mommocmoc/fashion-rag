# FashionRAG — Agent Context & Specification

## 🎯 프로젝트 목적

패션 상품 검색/추천 RAG 에이전트. AI 에이전트 엔지니어 채용 포지션 지원을 위한 포트폴리오 프로젝트로, 아래 역량을 코드로 증명하는 것이 목표.

- **Multimodal RAG 파이프라인 설계** (멀티모달 임베딩 ➔ Qdrant Named Vectors ➔ 검색 ➔ Gemini LLM Reranking)
- **멀티모달 임베딩 활용** (Gemini Embedding 2 `gemini-embedding-2` 텍스트 + 이미지 768 차원 통합 공간)
- **Agentic Workflow & Self-Correction** (LangGraph 기반 Intent Parsing, Search, Reranker, Evaluator, Generator)
- **정량적 평가 파이프라인 설계** (30개 Benchmark 쿼리 기반 Precision@1 100%, MRR 1.000, NDCG@5 1.000)

자매 프로젝트인 `nanobanana-cam-web` (ADK 기반 멀티에이전트)과 프레임워크를 의도적으로 분리했다 — ADK vs LangGraph 실무 경험을 각각의 프로젝트로 증명하기 위함.

---

## 🛠️ 기술 스택 (Tech Stack)

| 영역 | 선택 | 비고 |
|---|---|---|
| **임베딩** | Gemini Embedding 2 (`models/gemini-embedding-2`) | 텍스트+이미지 768-dim 통합 공간, `text_vector`, `image_vector`, `image_text_multi_vector` 3 Named Vectors 분리 저장 |
| **벡터 DB** | Qdrant (3 Named Vectors) | Docker 및 Local Disk Storage Fallback 지원, Dynamic Payload Filter |
| **에이전트 워크플로우** | LangGraph | Router ➔ Search ➔ Reranker ➔ Evaluator ➔ Generator 5단계 StateGraph |
| **LLM Reranker** | Gemini 3.5 Flash-Lite | Candidate 10개에 대한 스타일 적합도 점수(`0~1.0`) 및 한 줄 추천 이유 생성 |
| **백엔드 & UI** | FastAPI & Vanilla Web UI | Real-time Reasoning Trace 시각화 및 Eval 대시보드 |
| **데이터셋** | Kaggle Fashion Product Images (44,424개) | CC0 1.0 Universal License (Public Domain) |

---

## 🏗️ 에이전트 워크플로우 (LangGraph Workflow)

```mermaid
graph TD
    Router[🧠 Node 1: Router] -->|Dynamic Intent & Filter| Search[🔍 Node 2: Search]
    Search -->|Top 10 Candidates| Reranker[✨ Node 3: LLM Reranker]
    Reranker -->|Ranked Items + Reasoning| Evaluator[💚 Node 4: Quality Evaluator]
    Evaluator -->|Quality Pass| Generator[🎨 Node 5: Generator]
    Evaluator -->|Quality Fail: Relax Filters| Search
```

1. **Router Node**: 자연어 쿼리에서 계절/성별/카테고리 메타데이터 추출 및 검색 키워드 보완.
2. **Search Node**: Qdrant Named Vectors 기반 Vector + Payload Filter 검색.
3. **Reranker Node**: Gemini Flash-Lite 기반 스타일링 적합도 점수 및 추천 원인 파악.
4. **Evaluator Node**: 품질 점수(Rerank Score 및 결과 개수) 검증. 미달 시 필터 조건 완화 후 재검색 (Self-Correction Loop).
5. **Generator Node**: 최종 추천 카드 및 이유 합성.

---

## 📊 Eval Harness 지표 (Evaluation Metrics)

- **30개 Benchmark 쿼리 세트** ([queries.jsonl](file:///Users/deute1615/fashion-rag/eval/queries.jsonl))
- **측정 지표**:
  - `Category Precision@1`: 100.0% (30/30)
  - `Mean Reciprocal Rank (MRR@5)`: 1.000
  - `Mean NDCG@5`: 1.000
  - `Latency P50 / P95`: 3,428.2ms / 3,788.7ms

---

## 📦 Dataset Attribution & License

- **Datasets**: 
  - [Kaggle - Fashion Product Images Small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) (Local Dev / Fast Embedding Ingestion)
  - [Kaggle - Fashion Product Images Dataset (Full)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) (Production High-Res Image Serving)
- **Author / Publisher**: Param Aggarwal
- **License**: [CC0 1.0 Universal (Public Domain)](https://creativecommons.org/publicdomain/zero/1.0/)
- **Details**: 44,440+ items metadata and corresponding high-resolution product images.
