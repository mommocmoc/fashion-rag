import os
from typing import List, Dict, Any, Optional
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

class QdrantFashionStore:
    """
    Qdrant Vector Store wrapper with Named Vectors (text_vector & image_vector).
    Auto-detects running Qdrant Docker or falls back to local disk storage.
    """
    def __init__(self, collection_name: str = "fashion_products", vector_size: int = 768):
        self.collection_name = collection_name
        self.vector_size = vector_size
        
        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        host = os.getenv("QDRANT_HOST", "localhost")
        port = int(os.getenv("QDRANT_PORT", 6333))
        
        # 1. Try Qdrant Cloud if QDRANT_URL is provided
        if url:
            try:
                self.client = QdrantClient(url=url, api_key=api_key, timeout=10.0)
                self.client.get_collections()
                print(f"☁️ Connected to Qdrant Cloud at: {url}")
            except Exception as e:
                print(f"⚠️ Failed to connect to Qdrant Cloud ({url}): {e}")
                print(f"🔄 Falling back to local connections...")
                self._connect_local(host, port)
        else:
            self._connect_local(host, port)
            
        self._ensure_collection()

    def _connect_local(self, host: str, port: int):
        """Try Docker connection first, fallback to local disk."""
        try:
            client = QdrantClient(host=host, port=port, timeout=2.0)
            client.get_collections()
            self.client = client
            print(f"🔌 Connected to Qdrant server at http://{host}:{port}")
        except Exception:
            db_path = Path("./data/qdrant_db").resolve()
            db_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(db_path))
            print(f"📁 Qdrant running in Local Disk mode at: {db_path}")

    def reset_collection(self):
        """Delete and recreate collection to flush old mock data."""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in collections:
            print(f"🧹 Deleting existing collection '{self.collection_name}'...")
            self.client.delete_collection(self.collection_name)
        self._ensure_collection()

    def _ensure_collection(self):
        """Create Qdrant collection with Named Vectors and Payload Indexes if it doesn't exist."""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            print(f"🛠 Creating collection '{self.collection_name}' with Named Vectors (text_vector, image_vector, image_text_multi_vector)...")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "text_vector": VectorParams(size=self.vector_size, distance=Distance.COSINE),
                    "image_vector": VectorParams(size=self.vector_size, distance=Distance.COSINE),
                    "image_text_multi_vector": VectorParams(size=self.vector_size, distance=Distance.COSINE),
                }
            )
            print(f"✅ Collection '{self.collection_name}' created!")

        # Create Payload Indexes for fast & error-free filtering
        for field in ["category", "subcategory", "gender", "color"]:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema="keyword"
                )
            except Exception:
                pass

    def _build_filter(self, filter_dict: Optional[Dict[str, Any]]) -> Optional[Filter]:
        """Convert key-value filter dict to Qdrant Filter struct."""
        if not filter_dict:
            return None
        conditions = []
        for key, val in filter_dict.items():
            if val is not None and str(val).strip() != "":
                conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=str(val))
                    )
                )
        return Filter(must=conditions) if conditions else None

    def search_by_text(self, vector: List[float], top_k: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search products using text vector."""
        q_filter = self._build_filter(filters)
        try:
            if hasattr(self.client, "query_points"):
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=vector,
                    using="text_vector",
                    query_filter=q_filter,
                    limit=top_k
                )
                points = res.points
            else:
                points = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=("text_vector", vector),
                    query_filter=q_filter,
                    limit=top_k
                )
        except Exception as e:
            # Fallback to unfiltered search if payload index is not ready
            print(f"⚠️ Filtered query fallback: {e}")
            if hasattr(self.client, "query_points"):
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=vector,
                    using="text_vector",
                    limit=top_k
                )
                points = res.points
            else:
                points = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=("text_vector", vector),
                    limit=top_k
                )
            
        return [
            {"id": pt.id, "score": float(pt.score), **pt.payload}
            for pt in points
        ]

    def search_by_image(self, vector: List[float], top_k: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search products using image vector."""
        q_filter = self._build_filter(filters)
        try:
            if hasattr(self.client, "query_points"):
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=vector,
                    using="image_vector",
                    query_filter=q_filter,
                    limit=top_k
                )
                points = res.points
            else:
                points = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=("image_vector", vector),
                    query_filter=q_filter,
                    limit=top_k
                )
        except Exception as e:
            print(f"⚠️ Image Filtered query fallback: {e}")
            if hasattr(self.client, "query_points"):
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=vector,
                    using="image_vector",
                    limit=top_k
                )
                points = res.points
            else:
                points = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=("image_vector", vector),
                    limit=top_k
                )
            
        return [
            {"id": pt.id, "score": float(pt.score), **pt.payload}
            for pt in points
        ]

    def search_by_image_text(self, vector: List[float], top_k: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search products using joint image_text_multi_vector."""
        q_filter = self._build_filter(filters)
        try:
            if hasattr(self.client, "query_points"):
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=vector,
                    using="image_text_multi_vector",
                    query_filter=q_filter,
                    limit=top_k
                )
                points = res.points
            else:
                points = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=("image_text_multi_vector", vector),
                    query_filter=q_filter,
                    limit=top_k
                )
        except Exception as e:
            print(f"⚠️ Multimodal Filtered query fallback: {e}")
            if hasattr(self.client, "query_points"):
                res = self.client.query_points(
                    collection_name=self.collection_name,
                    query=vector,
                    using="image_text_multi_vector",
                    limit=top_k
                )
                points = res.points
            else:
                points = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=("image_text_multi_vector", vector),
                    limit=top_k
                )
            
        return [
            {"id": pt.id, "score": float(pt.score), **pt.payload}
            for pt in points
        ]

    def get_info(self) -> Dict[str, Any]:
        """Return collection info."""
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "points_count": info.points_count,
            "vectors_count": info.indexed_vectors_count
        }
