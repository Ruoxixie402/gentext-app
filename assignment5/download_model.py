"""Download the trained release checkpoint for Docker."""
import sys
import urllib.request
import tempfile
import zipfile
from pathlib import Path
MODEL_URL = "https://github.com/Ruoxixie402/gentext-app/releases/download/assignment5-model/rl_model.zip"
if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "model.zip"
        urllib.request.urlretrieve(MODEL_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
    if not (folder / "config.json").is_file():
        raise SystemExit("config.json is missing from rl_model.zip")
    print("Model saved to", folder)
