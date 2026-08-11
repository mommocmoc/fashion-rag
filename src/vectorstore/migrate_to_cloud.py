import os
import sys
import argparse
from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import VectorParams, Distance, PointStruct

load_dotenv()

def migrate_local_to_cloud(
    collection_name: str = "fashion_products",
    vector_size: int = 768,
    batch_size: int = 100,
    source_db_path: str = "./data/qdrant_db",
    source_url: str = None,
    cloud_url: str = None,
    cloud_api_key: str = None
):
    """
    Migrates points (vectors + payload) from local Qdrant (Disk/Docker) to Qdrant Cloud.
    """
    cloud_url = cloud_url or os.getenv("QDRANT_URL")
    cloud_api_key = cloud_api_key or os.getenv("QDRANT_API_KEY")

    if not cloud_url or not cloud_api_key:
        print("❌ Error: QDRANT_URL and QDRANT_API_KEY must be set in environment or arguments.")
        sys.exit(1)

    # 1. Connect to Source
    if source_url:
        print(f"🔌 Connecting to Source Qdrant Server at: {source_url}")
        source_client = QdrantClient(url=source_url, timeout=10.0)
    else:
        db_path = Path(source_db_path).resolve()
        if not db_path.exists():
            print(f"❌ Error: Local source database directory {db_path} does not exist.")
            sys.exit(1)
        print(f"📁 Connecting to Local Disk Source at: {db_path}")
        source_client = QdrantClient(path=str(db_path))

    # 2. Connect to Target (Qdrant Cloud)
    print(f"☁️ Connecting to Target Qdrant Cloud at: {cloud_url}")
    cloud_client = QdrantClient(url=cloud_url, api_key=cloud_api_key, timeout=30.0)

    # Check source collection
    source_collections = [c.name for c in source_client.get_collections().collections]
    if collection_name not in source_collections:
        print(f"❌ Error: Source collection '{collection_name}' not found.")
        sys.exit(1)

    # 3. Ensure Target Collection exists
    target_collections = [c.name for c in cloud_client.get_collections().collections]
    if collection_name not in target_collections:
        print(f"🛠 Creating collection '{collection_name}' on Qdrant Cloud...")
        cloud_client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "text_vector": VectorParams(size=vector_size, distance=Distance.COSINE),
                "image_vector": VectorParams(size=vector_size, distance=Distance.COSINE),
                "image_text_multi_vector": VectorParams(size=vector_size, distance=Distance.COSINE),
            }
        )
        print(f"✅ Collection '{collection_name}' created on Qdrant Cloud.")
    else:
        print(f"ℹ️ Collection '{collection_name}' already exists on Qdrant Cloud.")

    # 4. Scroll & Migrate Points
    print("🚀 Starting migration...")
    offset = None
    total_migrated = 0

    while True:
        records, next_offset = source_client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=True
        )

        if not records:
            break

        points_to_upsert = []
        for rec in records:
            points_to_upsert.append(
                PointStruct(
                    id=rec.id,
                    vector=rec.vector,
                    payload=rec.payload
                )
            )

        cloud_client.upsert(
            collection_name=collection_name,
            points=points_to_upsert
        )

        total_migrated += len(points_to_upsert)
        print(f"📦 Migrated {total_migrated} points to Qdrant Cloud...")

        offset = next_offset
        if offset is None:
            break

    print(f"\n🎉 Migration Complete! Total {total_migrated} points migrated to Qdrant Cloud.")
    info = cloud_client.get_collection(collection_name)
    print(f"📈 Qdrant Cloud Collection Status: points_count={info.points_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Migrate Local Qdrant Vectors to Qdrant Cloud")
    parser.add_argument("--collection", type=str, default="fashion_products", help="Collection name")
    parser.add_argument("--source-db", type=str, default="./data/qdrant_db", help="Path to local Qdrant disk DB")
    parser.add_argument("--source-url", type=str, default=None, help="Source Qdrant Server URL (e.g. http://localhost:6333)")
    parser.add_argument("--cloud-url", type=str, default=None, help="Qdrant Cloud Cluster URL")
    parser.add_argument("--cloud-api-key", type=str, default=None, help="Qdrant Cloud API Key")
    parser.add_argument("--batch-size", type=int, default=100, help="Batch size for scroll & upsert")

    args = parser.parse_args()
    migrate_local_to_cloud(
        collection_name=args.collection,
        source_db_path=args.source_db,
        source_url=args.source_url,
        cloud_url=args.cloud_url,
        cloud_api_key=args.cloud_api_key,
        batch_size=args.batch_size
    )
