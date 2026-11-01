"""Recheck local HWDB2.1 files against the group's frozen manifests.

Usage:
  python audit_data.py --repo /path/to/repo --data /path/to/data
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(repo, data):
    manifest_dir = repo / "segmentation/training/project/manifests"
    sys.path.insert(0, str(repo / "segmentation/training/project"))
    from dgrl import read_page

    sources = json.loads((manifest_dir / "source_files.json").read_text(encoding="utf-8"))
    rows = {split: load_jsonl(manifest_dir / f"{split}.jsonl") for split in ("train", "val", "test")}
    result = {"sources": len(sources), "source_sha256_mismatches": [], "line_mismatches": [], "splits": {}}
    source_info = {item["source"]: item for item in sources}
    all_sources = {row["source"] for split_rows in rows.values() for row in split_rows}
    if all_sources != source_info.keys():
        raise ValueError("Manifest sources and source_files.json differ")
    pages = {}
    for source, item in source_info.items():
        path = data / source
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            result["source_sha256_mismatches"].append(source)
            continue
        pages[source] = read_page(path)
        if len(pages[source]["lines"]) != item["lines"]:
            result["line_mismatches"].append([source, "line_count"])

    writer_sets = {}
    id_sets = {}
    train_valid = [row for row in rows["train"] if row["text"] and not row["invalid_label_indices"]]
    vocabulary = set("".join(row["text"] for row in train_valid))
    baseline_vocabulary = set(json.loads((repo / "segmentation/runtime/classes.json").read_text(encoding="utf-8"))["characters"])
    result["train_vocabulary_characters"] = len(vocabulary)
    result["baseline_vocabulary_characters"] = len(baseline_vocabulary)
    for split, split_rows in rows.items():
        by_source = defaultdict(list)
        for row in split_rows:
            by_source[row["source"]].append(row)
            if row["source"] not in pages:
                continue
            line = pages[row["source"]]["lines"][row["line_index"]]
            for key, actual in (("text", line.text), ("height", line.height), ("width", line.width),
                                ("top", line.top), ("left", line.left),
                                ("invalid_label_indices", line.invalid_indices)):
                if row[key] != actual:
                    result["line_mismatches"].append([row["id"], key])
        writer_sets[split] = {row["writer"] for row in split_rows}
        id_sets[split] = {row["id"] for row in split_rows}
        valid = [row for row in split_rows if row["text"] and not row["invalid_label_indices"]]
        result["splits"][split] = {
            "writers": len(writer_sets[split]), "pages": len(by_source), "all_lines": len(split_rows),
            "valid_lines": len(valid), "valid_reference_characters": sum(len(row["text"]) for row in valid),
            "train_vocabulary_oov_characters": sum(char not in vocabulary for row in valid for char in row["text"]),
            "baseline_vocabulary_usable_train_lines": sum(all(char in baseline_vocabulary for char in row["text"]) for row in valid)
            if split == "train" else None,
        }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if writer_sets[a] & writer_sets[b] or id_sets[a] & id_sets[b]:
            raise ValueError(f"Overlapping writers or IDs: {a}/{b}")
    if result["source_sha256_mismatches"] or result["line_mismatches"]:
        raise ValueError(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.repo, args.data), ensure_ascii=False, indent=2))
