# 🛍️ FashionRAG — Agentic Multimodal Fashion Recommendation System

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_RAG-000000?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![Gemini API](https://img.shields.io/badge/Gemini_Embedding_2-Multimodal-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Named_Vectors-DC2626?style=for-the-badge&logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![FastAPI](https://img.shields.io/badge/FastAPI-1.0.0-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

> **AI 에이전트 엔지니어 포트폴리오 프로젝트**  
> 텍스트/이미지 쿼리에 대해 **Gemini Embedding 2**, **Qdrant Named Vectors**, **LangGraph 기반 Agentic Self-Correction**, 그리고 **LLM Reranker**를 활용하여 고품질 패션 스타일링을 추천하는 지능형 RAG 에이전트 시스템입니다.

<p align="center">
  <img src="assets/fashion-rag-preview.png" alt="FashionRAG Web UI & Eval Dashboard Preview" width="100%">
</p>

---

## 🌟 주요 특징 (Key Features)

1. **3 Named Vectors 기반 동적 멀티뷰 벡터 공간 (Dynamic Multi-View Vector Space)**
   - Qdrant DB에 **3가지 독립 Named Vectors** (`text_vector`, `image_vector`, `image_text_multi_vector`)를 사전 구축.
   - 유저의 입력 타입에 따라 에이전트가 최적의 벡터 공간으로 **동적 전환(Dynamic Vector Switching)**:
     - 📝 **Pure Text Query**: `text_vector` 타겟 검색
     - 🖼️ **Image-Only Query**: `image_vector` 타겟 검색
     - 🎨 **Multimodal (Text+Image) Query**: Gemini 2 결합 벡터 `image_text_multi_vector` 타겟 검색
2. **LangGraph 기반 Agentic Self-Correction & LLM Vision Intent Router**
   - **Router Node**: Gemini 3.5 Flash-Lite Vision을 사용하여 유저 입력(자연어/비전)을 Pydantic `ParsedFashionIntent` (`masterCategory`, `subCategory`, `gender`, `baseColour`) 정형 메타데이터 헤더로 구조화 파싱 및 Dynamic Payload Filter 생성.
   - **LLM Reranker Node**: Candidate Top 10개 후보에 대해 계절감, TPO, 스타일 매칭 점수(`0.0 ~ 1.0`) 및 **한 줄 패션 스타일 추천 이유(Reasoning Trace)** 동적 생성.
   - **Evaluator Node**: 품질 미달 시 Dynamic Filter 조건 자동 완화 및 재검색(Self-Correction Loop).
3. **독립 노드별 정량 평가 하네스 (Node-wise Granular Eval Harness)**
   - 90개 다국어(KR 15, EN 15) & 리얼리스틱 멀티모달 벤치마크 쿼리 세트 구축.
   - 파이프라인의 각 노드(Node 1: Intent Parsing Accuracy, Node 2: Candidate Hit-Rate@10, Node 3: LLM Reranker Precision/MRR/NDCG)별 **독립 정량 지표 산출**.
4. **웹 대시보드 & Real-time Agent Reasoning Trace UI**
   - 에이전트 판단 과정(`Router` ➔ `Search` ➔ `Reranker` ➔ `Evaluator`)과 Reranker 점수를 실시간 아코디언 및 상품 카드로 시각화.

---

## 🏗️ 아키텍처 (System Architecture)

```mermaid
graph TD
    User([👤 User Query: Text / Image / Multimodal]) --> Router[🧠 Router Node: Gemini 3.5 Flash-Lite Vision Intent Parser]
    
    Router -->|Query Type: Text| SearchText[📝 Search Node: Qdrant text_vector]
    Router -->|Query Type: Image| SearchImg[🖼️ Search Node: Qdrant image_vector]
    Router -->|Query Type: Multimodal| SearchMulti[🎨 Search Node: Qdrant image_text_multi_vector]
    
    SearchText & SearchImg & SearchMulti -->|Top 10 Candidate Items| Reranker[✨ Reranker Node: LLM Stylist Reranker]
    Reranker -->|Ranked Items + Reasoning Trace| Evaluator[💚 Evaluator Node: Quality & Score Check]
    
    Evaluator -->|Quality Pass| Generator[🎨 Generator Node: Response & Card Synth]
    Evaluator -->|Quality Low: Retry| SearchText
    
    Generator --> Response([💬 Final Styling Recommendation & UI Output])
```

---

## 📊 정량적 평가 결과 (Node-wise Granular Evaluation)

`eval/run_eval.py` 기반 **90개 Benchmark Query Set**에 대한 노드별(Node 1~3) 독립 정량 평가 결과입니다:

| RAG 파이프라인 노드 | 독립 평가 지표 (Node-wise Metrics) | 측정 성적 (Score) | 엔지니어링 의의 및 설명 |
| :--- | :--- | :---: | :--- |
| **🧠 Node 1: Router / Intent Parser** | **Category Extraction Accuracy**<br>**Subcategory Extraction Accuracy**<br>**Color Extraction Accuracy** | **`98.9%`** (89/90)<br>**`91.1%`** (82/90)<br>**`80.0%`** (72/90) | Gemini Vision이 입력을 분석하여 Pydantic `styles.csv` 메타데이터 헤더로 정형 추출하는 정밀도 |
| **📦 Node 2: Retrieval & Filter** | **Candidate Pool Hit-Rate@10**<br>**Unfiltered Fallback Count** | **`98.9%`** (89/90)<br>**`0 건`** (0.0%) | Qdrant Named Vector + Dynamic Payload Filter 검색 시 Top-10 후보군 내 정답 포함률 |
| **⭐ Node 3: LLM Reranker & Reasoner** | **Reranked Precision@1**<br>**Mean Reciprocal Rank (MRR@5)**<br>**Mean NDCG@5**<br>**Average LLM Rerank Score** | **`98.9%`** (89/90)<br>**`0.989`**<br>**`0.989`**<br>**`0.857`** | Candidate Top-10 중 Gemini Stylist가 쿼리/스타일 적합도 순위를 최적 재정렬하고 논리적 이유 생성 |

---

### 🔍 4대 쿼리 그룹별 세부 성적 (Group-wise Precision)

- 📝 **`[TEXT_KR]` (한국어 자연어 15개)**: Category **`100.0%`** | Subcategory **`93.3%`** | Color **`100.0%`** (P50: 3,521ms)
- 📝 **`[TEXT_EN]` (영문 자연어 15개)**: Category **`93.3%`** | Subcategory **`86.7%`** | Color **`93.3%`** (P50: 3,415ms)
- 🖼️ **`[IMAGE]` (이미지 단독 30개)**: Category **`100.0%`** | Subcategory **`96.7%`** | Color **`90.0%`** (P50: 4,467ms)
- 🎨 **`[MULTIMODAL]` (동적 쿼리+이미지 30개)**: Category **`96.7%`** | Subcategory **`90.0%`** | Color **`83.3%`** (P50: 4,525ms)

---

## 🚀 시작하기 (Quickstart)

### 1. Kaggle 데이터셋 다운로드 및 경로 설정 (`DATA_DIR`)

본 프로젝트는 Kaggle에 공개된 Param Aggarwal의 **Fashion Product Images 데이터셋**을 기반으로 동작합니다.

1. **데이터셋 다운로드**:
   * [Kaggle Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) (또는 [Small 버전](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small))에서 데이터셋을 다운로드합니다.
2. **디렉토리 구조 설정**:
   * 다운로드한 압축을 풀고 아래와 같이 `styles.csv` 및 `images/` 폴더가 위치하도록 설정합니다:
     ```text
     fashion-rag-data/
     ├── styles.csv
     └── images/
         ├── 1525.jpg
         ├── 1526.jpg
         └── ...
     ```
3. **환경변수 설정 (`.env`)**:
   ```bash
   GEMINI_API_KEY="your_gemini_api_key_here"
   DATA_DIR="/Users/yourname/path/to/fashion-rag-data" # 다운로드받은 fashion-rag-data 경로

   # Qdrant Cloud 연동 시 (선택 사항)
   QDRANT_URL="https://your-cluster-id.cloud.qdrant.io:6333"
   QDRANT_API_KEY="your_qdrant_cloud_api_key_here"
   ```

### 2. 패션 데이터셋 벡터 DB 인덱싱 (Data Ingestion)

다운로드한 데이터셋의 메타데이터와 이미지를 Gemini Embedding 2 모델로 임베딩하여 Qdrant Vector DB에 인덱싱합니다:

```bash
# 44,424개 전체 데이터셋 3-Vector 인덱싱 구동
PYTHONPATH=. .venv/bin/python -m src.ingest.run --limit 44424

# (선택) 빠른 테스트용 100개만 우선 인덱싱할 경우
PYTHONPATH=. .venv/bin/python -m src.ingest.run --limit 100
```

> 💡 **Qdrant Cloud 자동 마이그레이션**:
> 로컬 Qdrant 데이터가 있는 경우, 아래 명령어로 Qdrant Cloud에 원클릭 자동 인덱스 마이그레이션할 수 있습니다:
> ```bash
> PYTHONPATH=. .venv/bin/python src/vectorstore/migrate_to_cloud.py
> ```

### 3. 백엔드 API & Web UI 실행
```bash
PYTHONPATH=. .venv/bin/python -m uvicorn src.api.main:app --reload --port 8000
```
* **웹 인터페이스**: [http://localhost:8000](http://localhost:8000)
* **Eval 대시보드 API**: [http://localhost:8000/api/eval](http://localhost:8000/api/eval)

### 4. 90개 벤치마크 정량 평가 스크립트 실행
```bash
PYTHONPATH=. .venv/bin/python eval/run_eval.py
```

---

## 🚀 배포 가이드 (Deployment Guide)

본 프로젝트는 Docker 및 GCP Cloud Run / Render 플랫폼 지원을 포함하고 있습니다. 상세한 프로덕션 클라우드 배포 과정은 **[DEPLOY.md](DEPLOY.md)** 가이드를 참조하세요.

- **[GCP Cloud Run 배포 가이드](DEPLOY.md#1--gcp-cloud-run-배포-추천)**
- **[Render / Railway 원클릭 클라우드 배포](DEPLOY.md#2-️-render--railway-원클릭-배포)**
- **[Docker Compose 컨테이너 배포](DEPLOY.md#3--docker--docker-compose-로컬-배포)**

---

## 📦 데이터셋 안내 및 저작권 표기 (Dataset & Attribution)

본 프로젝트는 비상업적 연구, 교육 및 에이전트 포트폴리오 시연 목적으로 Kaggle에 공개된 **Fashion Product Images Dataset (Small 및 Full 고화질 버전)**을 활용하고 있습니다.

- **데이터셋 명칭**: Fashion Product Images Dataset
- **원작자 / 게시자**: Param Aggarwal
- **출처 링크**:
  - [Kaggle Dataset (Small 버전)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
  - [Kaggle Dataset (Full 고화질 버전)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset)
- **라이선스**: [CC0 1.0 Universal (Public Domain - 퍼블릭 도메인)](https://creativecommons.org/publicdomain/zero/1.0/)
- **활용 세부사항**: 카테고리, 서브카테고리, 성별, 색상 메타데이터를 포함한 44,424 개의 의류/패션 아이템. 빠른 로컬 임베딩 및 벤치마크 테스트에는 `small` 데이터셋을 활용하고, 프로덕션 GCS 이미지 서빙에는 `full` 고화질 이미지 버전을 연동하였습니다.
