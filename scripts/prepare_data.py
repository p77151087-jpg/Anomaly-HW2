"""Download and inspect the exact DAGM Class8 archive linked by the assignment."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/records/8086136/files/Class8.zip?download=1"
EXPECTED_MD5 = "d02a892a8b6180893c8ea018848606cb"


def main() -> None:
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    archive = data / "Class8.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        request = urllib.request.Request(URL, headers={"User-Agent": "AD-HW2-dataset-download/1.0"})
        started = last_report = time.monotonic()
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if time.monotonic() - last_report >= 10:
                    print(f"Downloaded {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB", flush=True)
                    last_report = time.monotonic()
        partial.replace(archive)
        print(f"Download finished in {time.monotonic() - started:.1f}s", flush=True)
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "md5").hexdigest()
    if digest != EXPECTED_MD5:
        raise RuntimeError(f"Archive checksum mismatch: {digest}")
    print(f"Verified published MD5: {digest}", flush=True)
    with zipfile.ZipFile(archive) as source:
        root = data.resolve()
        for entry in source.infolist():
            destination = (data / entry.filename).resolve()
            if not destination.is_relative_to(root):
                raise RuntimeError(f"Unsafe archive path: {entry.filename}")
        source.extractall(data)
    inventory = {}
    for split in ("Train", "Test"):
        folder = data / "Class8" / split
        images = sorted(folder.glob("*.PNG"))
        labels = sorted((folder / "Label").glob("*.PNG"))
        inventory[split] = {"images": len(images), "defect_masks": len(labels)}
        for metadata in (folder / "Label").glob("*.txt"):
            print(f"{split}/{metadata.name}:\n{metadata.read_text()[:1200]}", flush=True)
    provenance = {"url": URL, "md5": digest, "inventory": inventory}
    (data / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2), flush=True)
    reference = ROOT / "reference"
    reference.mkdir(exist_ok=True)
    original_sample = ROOT.parent / "AI 異常偵測作業" / "AD_HW2_Sample.zip"
    if original_sample.exists():
        with zipfile.ZipFile(original_sample) as source:
            for name in ("AITCM_Loss.ipynb", "AITCM_F1score_Accuracy.ipynb"):
                (reference / name).write_bytes(source.read(name))


if __name__ == "__main__":
    main()
