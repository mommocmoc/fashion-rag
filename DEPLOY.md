# 🚀 FashionRAG 배포 가이드 (Deployment Guide)

FashionRAG 애플리케이션은 **FastAPI 백엔드 + Vanilla JS 웹 UI + Qdrant Cloud + Gemini API**로 구성되어 있어, Docker 컨테이너 및 클라우드 플랫폼(GCP Cloud Run, Render, Railway, Fly.io 등)에 손쉽게 배포할 수 있습니다.

---

## 1. ☁️ GCP Cloud Run 배포 (추천)

GCP(Google Cloud Platform)의 서버리스 컨테이너 서비스인 **Cloud Run**을 이용하면 트래픽에 따라 자동 스케일링되며 최저 비용으로 프로덕션 배포가 가능합니다.

### Prerequisites
- Google Cloud SDK (`gcloud` CLI) 설치 및 로그인
- GCP 프로젝트 생성 및 API 활성화 (`Artifact Registry`, `Cloud Run`)

```bash
# 1. GCP 인증 및 프로젝트 설정
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID

# 2. Artifact Registry 저장소 생성
gcloud artifacts repositories create fashion-rag-repo \
    --repository-format=docker \
    --location=asia-northeast3

# 3. Docker 이미지 빌드 및 Cloud Build 전송
gcloud builds submit --tag asia-northeast3-docker.pkg.dev/YOUR_GCP_PROJECT_ID/fashion-rag-repo/app:latest .

# 4. Cloud Run 배포 (GCP Secret Manager 연동)

Secret Manager에 등록된 `GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, `GCS_BUCKET_NAME`, `GCS_BASE_URL` 비밀을 Cloud Run 서비스에 환경변수로 자동 매핑합니다:

```bash
# A. Cloud Run 기본 서비스 계정에 Secret Manager Accessor 권한 부여 (1회 필수)
PROJECT_NUMBER=$(gcloud projects describe fashionrag --format='value(projectNumber)')

gcloud projects add-iam-policy-binding fashionrag \
    --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
    --role="roles/secretmanager.secretAccessor"

# B. Secret Manager 보안 비밀을 환경변수로 자동 연동하여 배포
gcloud run deploy fashion-rag \
    --image=asia-northeast3-docker.pkg.dev/fashionrag/fashion-rag-repo/app:latest \
    --region=asia-northeast3 \
    --platform=managed \
    --port=8080 \
    --timeout=300s \
    --allow-unauthenticated \
    --set-secrets="GEMINI_API_KEY=GEMINI_API_KEY:latest,QDRANT_URL=QDRANT_URL:latest,QDRANT_API_KEY=QDRANT_API_KEY:latest,GCS_BUCKET_NAME=GCS_BUCKET_NAME:latest,GCS_BASE_URL=GCS_BASE_URL:latest"
```
```

---

## 2. 🎛️ Render / Railway 원클릭 배포

가장 손쉽게 배포하고 싶은 경우 **Render**나 **Railway**를 활용할 수 있습니다.

### Render 배포 단계:
1. [Render.com](https://render.com) 접속 후 **Web Service** 신규 생성
2. 본 GitHub 저장소 (`https://github.com/mommocmoc/fashion-rag`) 연동
3. **Environment**: `Docker` 선택 (Dockerfile 자동 감지)
4. **Environment Variables** 추가:
   * `GEMINI_API_KEY`: Google Gemini API Key
   * `QDRANT_URL`: Qdrant Cloud Cluster URL
   * `QDRANT_API_KEY`: Qdrant Cloud API Key
5. **Create Web Service** 클릭 ➔ 약 2분 후 무료 라이브 URL 발급!

---

## 3. 🐳 Docker & docker-compose 로컬 배포

로컬 또는 자체 VM(Ubuntu/EC2)에서 샌드박스로 구동하려면 Docker Compose를 사용합니다.

```bash
# 1. 환경변수 준비 (.env)
cp .env.example .env

# 2. Docker Compose 빌드 및 서버 구동
docker-compose up --build -d

# 3. 서비스 접속
# Web App & API: http://localhost:8000
```
