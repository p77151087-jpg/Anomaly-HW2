"""Read-only split and duplicate audit for the third experiment round."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hw2

splits = json.loads((ROOT / "results/splits.json").read_text(encoding="utf-8"))
groups = {"training": splits["train_normal"],
          "validation": splits["validation_normal"] + splits["validation_defective"], "test": splits["test"]}
entries = [(group, record["image"]) for group, records in groups.items() for record in records]


def digest(entry):
    group, path = entry
    return group, path, hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


seen, duplicates = {}, []
with ThreadPoolExecutor(max_workers=8) as pool:
    for group, path, hash_value in pool.map(digest, entries):
        if hash_value in seen and seen[hash_value][0] != group:
            duplicates.append({"first": seen[hash_value], "second": [group, path]})
        seen[hash_value] = [group, path]
assert not duplicates, duplicates
assert all(not record["defective"] for record in groups["training"])
audit = {"image_counts": {name: len(records) for name, records in groups.items()},
         "exact_file_duplicates_between_groups": duplicates,
         "normal_only_autoencoder_training": True,
         "note": "Test images were read only to compare exact file hashes; no new Test predictions or parameter search performed. Exact-file audit does not rule out near duplicates."}
hw2.write_json(ROOT / "results/round3_data_audit.json", audit)
print(json.dumps(audit, indent=2))
