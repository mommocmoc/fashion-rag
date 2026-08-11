import os
import json
import shutil
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from src.agent.workflow import FashionRAGAgent
from src.vectorstore.qdrant import QdrantFashionStore
from eval.run_eval import run_evaluation

load_dotenv()

app = FastAPI(
    title="FashionRAG API",
    description="Multimodal Fashion Recommendation Agent with LangGraph & Gemini Embedding 2",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Agent & Vector Store instances
agent_instance = None
vector_store_instance = None

def get_agent():
    global agent_instance
    if agent_instance is None:
        store = get_vector_store()
        agent_instance = FashionRAGAgent(vector_store=store)
    return agent_instance


def get_vector_store():
    global vector_store_instance
    if vector_store_instance is None:
        vector_store_instance = QdrantFashionStore()
    return vector_store_instance

# Setup Static files & Uploads directory
TEMP_UPLOADS_DIR = Path("./data/uploads").resolve()
TEMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

STATIC_DIR = Path("./src/api/static").resolve()
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Serve Images from external drive if available
EXTERNAL_DATA_DIR = Path(os.getenv("DATA_DIR", "/Volumes/Studio Cowcowwow Ext/fashion-rag-data")).resolve()
found_img_dir = None
for root, dirs, files in os.walk(EXTERNAL_DATA_DIR):
    if "images" in dirs:
        found_img_dir = Path(root) / "images"
        break

if found_img_dir and found_img_dir.exists():
    print(f"🖼 Mounting image static directory: {found_img_dir}")
    app.mount("/dataset-images", StaticFiles(directory=str(found_img_dir)), name="dataset_images")
elif (EXTERNAL_DATA_DIR / "images").exists():
    app.mount("/dataset-images", StaticFiles(directory=str(EXTERNAL_DATA_DIR / "images")), name="dataset_images")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>FashionRAG Backend API Server is running. UI building...</h1>")

@app.get("/api/status")
async def get_status():
    store = get_vector_store()
    info = store.get_info()
    gcs_bucket = os.getenv("GCS_BUCKET_NAME", "fashion-rag-images-bucket")
    return {
        "status": "online",
        "qdrant": info,
        "gcs_bucket": gcs_bucket,
        "gcs_base_url": f"https://storage.googleapis.com/{gcs_bucket}/images",
        "api_key_configured": bool(os.getenv("GEMINI_API_KEY"))
    }

@app.post("/api/chat")
async def chat_endpoint(
    query: str = Form("가을에 어울리는 추천 코디 보여줘"),
    image: Optional[UploadFile] = File(None)
):
    saved_image_path = None
    if image:
        upload_path = TEMP_UPLOADS_DIR / image.filename
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        saved_image_path = str(upload_path)
        
    try:
        agent = get_agent()
        result = agent.run(query=query, image_path=saved_image_path)
        
        gcs_bucket = os.getenv("GCS_BUCKET_NAME", "fashion-rag-images-bucket")
        gcs_base_url = f"https://storage.googleapis.com/{gcs_bucket}/images"
        
        # Inject production GCS image URL into items
        for item in result.get("items", []):
            item_id = item.get("id")
            if item_id:
                item["image_url"] = f"{gcs_base_url}/{item_id}.jpg"
                
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/eval")
async def eval_endpoint(run_fresh: bool = False):
    try:
        results_path = Path("eval/results.json")
        if not run_fresh and results_path.exists():
            with open(results_path, "r", encoding="utf-8") as f:
                cached_data = json.load(f)
            return JSONResponse(content=cached_data)
            
        agent = get_agent()
        summary = run_evaluation(agent=agent)
        return JSONResponse(content=summary)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ingest")
async def ingest_endpoint(limit: int = 100):
    try:
        from src.ingest.run import run_ingestion
        store = get_vector_store()
        run_ingestion(limit=limit, vector_store=store)
        info = store.get_info()
        return JSONResponse(content={"status": "success", "indexed_limit": limit, "qdrant_info": info})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=port, reload=True)
