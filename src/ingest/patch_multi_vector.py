import os
import sys
import argparse
from pathlib import Path
from dotenv import load_dotenv

from src.embeddings.gemini import GeminiEmbedder
from src.vectorstore.qdrant import QdrantFashionStore
from qdrant_client.http.models import PointVectors

load_dotenv()

def patch_multi_vector(limit: int = 44424, batch_size: int = 100):
    """
    Patches existing Qdrant points by adding ONLY the new 'image_text_multi_vector'
    without overwriting existing 'text_vector' or 'image_vector'.
    """
    print("🚀 Starting Smart Vector Patching for 'image_text_multi_vector'...")
    embedder = GeminiEmbedder()
    store = QdrantFashionStore()
    
    info = store.get_info()
    print(f"📊 Current Collection Status: {info}")
    
    offset = None
    total_patched = 0
    
    while True:
        records, next_offset = store.client.scroll(
            collection_name=store.collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )
        
        if not records:
            break
            
        points_to_update = []
        for rec in records:
            payload = rec.payload or {}
            point_id = rec.id
            
            name = payload.get("name", "")
            category = payload.get("category", "")
            subcategory = payload.get("subcategory", "")
            color = payload.get("color", "")
            gender = payload.get("gender", "")
            desc = payload.get("description", "")
            image_path = payload.get("image_path", "")
            
            text_input = f"{name} {category} {subcategory} {color} {gender} {desc}"
            
            # Generate ONLY image_text_multi_vector
            if image_path and os.path.exists(image_path):
                multi_vec = embedder.embed_image_text(text_input, image_path)
            else:
                multi_vec = embedder.embed_text(text_input)
                
            points_to_update.append(
                PointVectors(
                    id=point_id,
                    vector={"image_text_multi_vector": multi_vec}
                )
            )
            
        if points_to_update:
            store.client.update_vectors(
                collection_name=store.collection_name,
                points=points_to_update
            )
            total_patched += len(points_to_update)
            print(f"✨ Patched image_text_multi_vector for {total_patched} points...")
            
        offset = next_offset
        if not offset or (limit and total_patched >= limit):
            break
            
    print(f"\n🎉 Smart Vector Patching Complete! Patched {total_patched} points in collection '{store.collection_name}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Patch ONLY image_text_multi_vector in Qdrant")
    parser.add_argument("--limit", type=int, default=44424, help="Max points to patch")
    args = parser.parse_args()
    
    patch_multi_vector(limit=args.limit)
