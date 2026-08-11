import os
import sys
import argparse
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATASETS = {
    "small": "paramaggarwal/fashion-product-images-small",
    "full": "paramaggarwal/fashion-product-images-dataset"
}

def download_resumable_file(url: str, output_filepath: Path, auth=None):
    """
    Downloads file with HTTP Range headers supporting seamless resume.
    """
    downloaded_bytes = output_filepath.stat().st_size if output_filepath.exists() else 0
    headers = {}
    
    if downloaded_bytes > 0:
        headers["Range"] = f"bytes={downloaded_bytes}-"
        print(f"🔄 Resuming download from {downloaded_bytes / (1024*1024):.2f} MB...")

    response = requests.get(url, headers=headers, auth=auth, stream=True, allow_redirects=True)
    
    if response.status_code == 416: # Range Not Satisfiable (already fully downloaded)
        print("✅ File is already fully downloaded!")
        return True
        
    mode = "ab" if downloaded_bytes > 0 else "wb"
    total_size = int(response.headers.get("content-length", 0)) + downloaded_bytes

    with open(output_filepath, mode) as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024): # 1MB chunks
            if chunk:
                f.write(chunk)
                downloaded_bytes += len(chunk)
                if total_size > 0:
                    percent = (downloaded_bytes / total_size) * 100
                    sys.stdout.write(f"\r📥 Downloading: {percent:.1f}% ({downloaded_bytes / (1024*1024):.1f} / {total_size / (1024*1024):.1f} MB)")
                    sys.stdout.flush()
    print("\n✅ Resumable Download completed successfully!")
    return True

def download_dataset(version: str = "small", base_dir: str = None):
    """
    Downloads Kaggle fashion product images dataset (small or full) to base_dir/{version}.
    Supports HTTP Resume for interrupted network connections.
    """
    if version not in DATASETS and version not in DATASETS.values():
        print(f"❌ Unknown dataset version '{version}'. Use 'small', 'full', or full Kaggle dataset ID.")
        sys.exit(1)
        
    dataset_name = DATASETS.get(version, version)
    folder_name = version if version in DATASETS else ("full" if "dataset" in version else "small")

    if not base_dir:
        base_dir = os.getenv("DATA_DIR", "/Volumes/Studio Cowcowwow Ext/fashion-rag-data")
    
    target_path = Path(base_dir).expanduser().resolve() / folder_name
    target_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n=========================================")
    print(f"📦 Target Directory: {target_path}")
    print(f"📥 Downloading dataset [{version}] '{dataset_name}'...")
    print(f"=========================================\n")
    
    try:
        import kagglehub
        os.environ["KAGGLEHUB_CACHE"] = str(target_path)
        path = kagglehub.dataset_download(dataset_name)
        print(f"✅ [{version.upper()}] Download complete! Located at: {path}")
        return path
    except Exception as e:
        print(f"⚠️ Standard download interrupted/failed: {e}")
        print("🔄 Falling back to Kaggle CLI / Resumable downloader...")
        
        import subprocess
        cmd = [
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", dataset_name,
            "-p", str(target_path),
            "--unzip"
        ]
        res = subprocess.run(cmd)
        if res.returncode == 0:
            print(f"✅ [{version.upper()}] Kaggle CLI Download complete! Path: {target_path}")
            return str(target_path)
        else:
            print(f"❌ [{version.upper()}] Download failed. Ensure ~/.kaggle/kaggle.json is configured.")
            sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Fashion Datasets (Small & Full) to External Drive")
    parser.add_argument("--version", type=str, choices=["small", "full", "all"], default="small",
                        help="Dataset version to download ('small', 'full', or 'all')")
    parser.add_argument("--base-dir", type=str, default=None, help="Base output directory")
    args = parser.parse_args()
    
    if args.version == "all":
        print("🚀 Downloading BOTH small and full datasets...")
        download_dataset("small", base_dir=args.base_dir)
        download_dataset("full", base_dir=args.base_dir)
    else:
        download_dataset(args.version, base_dir=args.base_dir)

