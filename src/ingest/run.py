import os
import sys
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from dotenv import load_dotenv

from src.embeddings.gemini import GeminiEmbedder
from src.vectorstore.qdrant import QdrantFashionStore

load_dotenv()

def process_single_item(item_data):
    """
    Worker function to generate embeddings for a single item.
    """
    idx, row, images_dir, embedder = item_data
    item_id = str(row.get("id", idx + 1))
    name = str(row.get("productDisplayName", f"Fashion Product #{item_id}"))
    category = str(row.get("masterCategory", "Apparel"))
    subcategory = str(row.get("subCategory", "Topwear"))
    article_type = str(row.get("articleType", "Casual"))
    color = str(row.get("baseColour", "Multi"))
    gender = str(row.get("gender", "Unisex"))
    season = str(row.get("season", "All Season"))

    description = f"{gender} {color} {article_type} {name} suitable for {season}"
    image_path = str(images_dir / f"{item_id}.jpg")
    text_input = f"{name} {category} {subcategory} {color} {description}"

    # Rate Limit Safe Embedding Generation with Retry
    retries = 0
    text_vec = None
    image_vec = None
    image_text_multi_vec = None

    while retries < 3:
        try:
            text_vec = embedder.embed_text(text_input)
            if Path(image_path).exists():
                image_vec = embedder.embed_image(image_path)
                image_text_multi_vec = embedder.embed_image_text(text_input, image_path)
            else:
                image_vec = embedder.embed_text(f"Image of {name}")
                image_text_multi_vec = text_vec
            break
        except Exception as e:
            retries += 1
            wait_s = retries * 3
            time.sleep(wait_s)

    if text_vec is None:
        return None

    payload = {
        "id": item_id,
        "name": name,
        "category": category,
        "subcategory": subcategory,
        "article_type": article_type,
        "color": color,
        "gender": gender,
        "season": season,
        "description": description,
        "image_path": image_path if Path(image_path).exists() else ""
    }

    return {
        "id": item_id,
        "text_vector": text_vec,
        "image_vector": image_vec,
        "image_text_multi_vector": image_text_multi_vec,
        "payload": payload
    }


def run_ingestion(limit: int = 44424, data_dir: str = None, vector_store = None, reset: bool = False, max_workers: int = 16):
    """
    High-Performance Multi-Threaded Fashion Data Ingestion Pipeline into Qdrant Vector DB.
    """
    if not data_dir:
        base_data_dir = os.getenv("DATA_DIR", "/Volumes/Studio Cowcowwow Ext/fashion-rag-data")
        found_csv = None
        for root, dirs, files in os.walk(base_data_dir):
            if "styles.csv" in files:
                found_csv = Path(root)
                break
        if found_csv:
            data_dir = str(found_csv)
        else:
            data_dir = base_data_dir

    print(f"🚀 Starting High-Performance Multi-Threaded Ingestion Pipeline...", flush=True)
    print(f"📂 Source Data Directory: {data_dir}", flush=True)
    print(f"🔢 Target Item Limit: {limit}", flush=True)
    print(f"⚡ Parallel Worker Threads: {max_workers}", flush=True)

    embedder = GeminiEmbedder()
    store = vector_store or QdrantFashionStore()

    if reset and hasattr(store, "reset_collection"):
        store.reset_collection()

    csv_path = Path(data_dir) / "styles.csv"
    images_dir = Path(data_dir) / "images"

    if not csv_path.exists():
        print(f"❌ Error: styles.csv not found at {csv_path}", flush=True)
        return

    print(f"📊 Reading CSV metadata from {csv_path}...", flush=True)
    df = pd.read_csv(csv_path, on_bad_lines="skip")
    if limit and limit > 0:
        df = df.head(limit)

    total_rows = len(df)
    print(f"📦 Total target items to index: {total_rows}", flush=True)

    items_to_process = [(idx, row, images_dir, embedder) for idx, row in df.iterrows()]

    total_upserted = 0
    batch_size = 100
    current_batch = []
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_item, item): item[0] for item in items_to_process}

        for future in as_completed(futures):
            res = future.result()
            if res:
                current_batch.append(res)

            if len(current_batch) >= batch_size:
                count = store.upsert_items(current_batch)
                total_upserted += count
                current_batch = []
                elapsed = time.time() - start_time
                percent = (total_upserted / total_rows) * 100
                speed = total_upserted / elapsed if elapsed > 0 else 0
                eta_sec = (total_rows - total_upserted) / speed if speed > 0 else 0
                print(f"⚡ [Progress] {total_upserted} / {total_rows} items ({percent:.1f}%) - Speed: {speed:.1f} items/sec - ETA: {eta_sec/60:.1f} min - Elapsed: {elapsed/60:.1f} min", flush=True)

    if current_batch:
        count = store.upsert_items(current_batch)
        total_upserted += count
        elapsed = time.time() - start_time
        print(f"⚡ [Progress] Final Batch Upserted: Total {total_upserted} / {total_rows} items ({total_upserted/total_rows*100:.1f}%) in {elapsed/60:.1f} min", flush=True)

    print(f"\n🎉 Ingestion Complete! Successfully indexed {total_upserted} products into Qdrant Cloud!", flush=True)
    info = store.get_info()
    print(f"📈 Qdrant Collection Status: {info}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Multi-Threaded Fashion Data Ingestion into Qdrant")
    parser.add_argument("--limit", type=int, default=44424, help="Max number of items to index")
    parser.add_argument("--data-dir", type=str, default=None, help="Custom data directory")
    parser.add_argument("--reset", action="store_true", help="Reset collection before ingestion")
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel worker threads")
    args = parser.parse_args()

    run_ingestion(limit=args.limit, data_dir=args.data_dir, reset=args.reset, max_workers=args.workers)
