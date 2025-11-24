import requests
import os

def download_file(url, save_dir, progress_callback=None):
    os.makedirs(save_dir, exist_ok=True)
    local_file = os.path.join(save_dir, os.path.basename(url))

    r = requests.get(url, stream=True)
    r.raise_for_status()

    total_size = int(r.headers.get("content-length", 0))
    downloaded = 0

    with open(local_file, "wb") as f:
        for chunk in r.iter_content(1024*1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size and progress_callback:
                    percent = int(downloaded / total_size * 50)  # 下载阶段占50%
                    progress_callback(percent)

    return local_file