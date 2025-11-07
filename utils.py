import os
import requests
import sys

def download_file(url: str, local_path: str):
    os.makedirs(os.path.dirname(local_path) or '.', exist_ok=True)
    if os.path.exists(local_path):
        print(f"Already have: {local_path}")
        return True
    print(f"Downloading {url} -> {local_path} ...")
    try:
        resp = requests.get(url, stream=True, timeout=30)
        resp.raise_for_status()
        with open(local_path, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=1024):
                if chunk:
                    f.write(chunk)
        print("Download completed.")
        return True
    except requests.exceptions.RequestException as e:
        print(f"Download failed: {e}", file=sys.stderr)
        return False
