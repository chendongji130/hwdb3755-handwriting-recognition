"""Build page manifests and audit the existing writer split; no page images yet."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import random


ROOT = Path(__file__).resolve().parent
NAMESPACE = "casia-hwdb2.1"
SPLITS = ("train", "val", "test")


def canonical_source(value):
    """Use a portable relative path and reject ambiguous/traversing paths."""
    value = value.replace("\\", "/")
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or ":" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"Invalid relative source: {value!r}")
    return path.as_posix()


def page_identity(source):
    source = canonical_source(source)
    key = f"{NAMESPACE}/{source}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", PurePosixPath(source).stem)
    # A full identity is also saved, and collisions of this compact ID are fatal.
    return f"{NAMESPACE}--{stem}--{digest[:16]}", key, digest


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def group_rows(rows, split, allowed_writers):
    pages = defaultdict(list)
    ids = set()
    for row in rows:
        source = canonical_source(row["source"])
        require(row["split"] == split, f"Split field mismatch: {row['id']}")
        require(row["writer"] in allowed_writers, f"Wrong writer split: {row['id']}")
        require(row["id"] not in ids, f"Duplicate line ID: {row['id']}")
        ids.add(row["id"])
        pages[source].append(row)
    for source, lines in pages.items():
        indices = [row["line_index"] for row in lines]
        require(sorted(indices) == list(range(len(lines))),
                f"Duplicate or noncontiguous line indices: {source}")
        require(len({row["writer"] for row in lines}) == 1,
                f"Multiple writers on page: {source}")
        pages[source] = sorted(lines, key=lambda row: row["line_index"])
    return pages


def validate_page(page, rows, source):
    require(len(page["lines"]) == len(rows), f"DGRL line count mismatch: {source}")
    for line, row in zip(page["lines"], rows):
        fields = {"line_index": line.index, "top": line.top, "left": line.left,
                  "height": line.height, "width": line.width, "text": line.text,
                  "invalid_label_indices": line.invalid_indices,
                  "characters": len(line.tokens)}
        for field, value in fields.items():
            require(row[field] == value, f"DGRL mismatch: {source}:{line.index}:{field}")
        require(0 <= line.left < line.left + line.width <= page["width"]
                and 0 <= line.top < line.top + line.height <= page["height"],
                f"Line out of page bounds: {source}:{line.index}")


def build(gp_root, output_root):
    gp_root = gp_root.resolve()
    output_root = output_root.resolve()
    manifest_root = gp_root / "Segmentation + CNN" / "manifests"
    inputs = {f"{split}.jsonl": manifest_root / f"{split}.jsonl" for split in SPLITS}
    inputs.update({name: manifest_root / name
                   for name in ("writer_split.json", "source_files.json")})
    writer_split = json.loads(inputs["writer_split.json"].read_text(encoding="utf-8"))
    writer_sets = {split: set(writer_split[split]) for split in SPLITS}
    for i, split in enumerate(SPLITS):
        require(len(writer_sets[split]) == len(writer_split[split]), "Duplicate writer")
        for other in SPLITS[i + 1:]:
            require(not writer_sets[split] & writer_sets[other], "Writer split overlap")
    source_records = json.loads(inputs["source_files.json"].read_text(encoding="utf-8"))
    source_index = {}
    for row in source_records:
        source = canonical_source(row["source"])
        require(source not in source_index, f"Duplicate source metadata: {source}")
        source_index[source] = row

    reader_path = gp_root / "Segmentation + CNN" / "dgrl.py"
    # Register before execution: dataclass resolution requires the module binding.
    import sys
    spec = importlib.util.spec_from_file_location("page_manifest_dgrl", reader_path)
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)

    grouped = {split: group_rows(read_jsonl(inputs[f"{split}.jsonl"]), split,
                                 writer_sets[split]) for split in SPLITS}
    seen_sources, seen_casefold, seen_ids, seen_lines = {}, {}, {}, set()
    basename_sources, content_sources = defaultdict(list), defaultdict(list)
    manifests, annotations, stats = {}, {}, {}
    for split in SPLITS:
        pages = []
        counts = Counter()
        for source, rows in sorted(grouped[split].items()):
            require(source not in seen_sources, f"Page crosses splits: {source}")
            require(source.casefold() not in seen_casefold,
                    f"Case-insensitive path collision: {source}")
            seen_sources[source] = split
            seen_casefold[source.casefold()] = source
            for row in rows:
                require(row["id"] not in seen_lines, f"Global duplicate line ID: {row['id']}")
                seen_lines.add(row["id"])
            page_id, identity, identity_sha = page_identity(source)
            require(page_id not in seen_ids, f"Page ID collision: {page_id}")
            seen_ids[page_id] = identity
            basename_sources[PurePosixPath(source).name.casefold()].append(source)
            path = (gp_root / source).resolve()
            require(path.is_relative_to(gp_root), f"Source outside GP: {source}")
            require(path.is_file(), f"Missing DGRL: {source}")
            expected = source_index.get(source)
            require(expected is not None, f"Missing source metadata: {source}")
            require(expected["split"] == split and expected["writer"] == rows[0]["writer"]
                    and expected["lines"] == len(rows), f"Source metadata mismatch: {source}")
            require(path.stat().st_size == expected["bytes"], f"File size mismatch: {source}")
            actual_hash = sha256(path)
            require(actual_hash == expected["sha256"], f"SHA-256 mismatch: {source}")
            content_sources[actual_hash].append(source)
            page = reader.read_page(path)
            validate_page(page, rows, source)
            gt_lines = []
            for line, row in zip(page["lines"], rows):
                valid = bool(line.text) and not line.invalid_indices
                counts["all_lines"] += 1
                counts["valid_text_lines"] += int(valid)
                counts["valid_reference_characters"] += len(line.text) if valid else 0
                gt_lines.append({"line_id": row["id"], "line_index": line.index,
                                 "order_gt": line.index,
                                 "bbox_xyxy": [line.left, line.top, line.left + line.width,
                                               line.top + line.height],
                                 "text": line.text, "valid_for_text_scoring": valid,
                                 "invalid_label_indices": line.invalid_indices,
                                 "raw_codes": line.raw_codes})
            all_valid = all(line["valid_for_text_scoring"] for line in gt_lines)
            counts["complete_valid_pages"] += int(all_valid)
            gt_path = f"annotations/{split}/{page_id}.json"
            annotations[gt_path] = {"schema_version": 1, "page_id": page_id,
                                    "source": source, "coordinate_system": "original_page_xyxy_half_open",
                                    "width": page["width"], "height": page["height"],
                                    "order_policy": "DGRL original line_index; GT only",
                                    "valid_for_page_cer": all_valid, "lines": gt_lines}
            pages.append({"schema_version": 1, "page_id": page_id,
                          "source_namespace": NAMESPACE, "source": source,
                          "identity_key": identity, "identity_sha256": identity_sha,
                          "source_sha256": actual_hash, "source_bytes": expected["bytes"],
                          "writer": rows[0]["writer"], "split": split,
                          "width": page["width"], "height": page["height"],
                          "annotation_path": gt_path,
                          "image_path": f"pages/{split}/{page_id}.png",
                          "image_status": "not_generated"})
        manifests[split] = pages
        stats[split] = {"writers": len({r["writer"] for r in pages}), "pages": len(pages),
                        **dict(counts)}
        print(f"Audited {split}: {len(pages)} pages", flush=True)

    require(set(seen_sources) == set(source_index), "Source metadata inventory mismatch")
    inventory = {p.relative_to(gp_root).as_posix()
                 for folder in ("HWDB2.1Train", "HWDB2.1Test")
                 for p in (gp_root / folder).rglob("*") if p.suffix.lower() == ".dgrl"}
    require(inventory == set(seen_sources), "On-disk DGRL inventory mismatch")
    duplicate_contents = {h: paths for h, paths in content_sources.items() if len(paths) > 1}
    for paths in duplicate_contents.values():
        require(len({seen_sources[p] for p in paths}) == 1,
                f"Identical DGRL content across splits: {paths}")
    # Write only after all source data and metadata have passed validation.
    input_hashes = {name: sha256(path) for name, path in inputs.items()}
    input_hashes["dgrl.py"] = sha256(reader_path)
    rng = random.Random(2026)
    train_by_writer = defaultdict(list)
    for page in manifests["train"]:
        train_by_writer[page["writer"]].append(page)
    development_pages = [rng.choice(train_by_writer[writer])
                         for writer in sorted(rng.sample(sorted(train_by_writer), 8))]
    report = {"schema_version": 1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "PASS", "scope": "Page manifests and full DGRL audit; no image generation or model inference",
              "splits": stats, "input_sha256": input_hashes,
              "id_policy": "namespace + stem + first 16 hex of SHA256(namespace/canonical relative path); global collision check required",
              "unique_page_ids": len(seen_ids),
              "builder_sha256": sha256(Path(__file__)),
              "development_subset": {"seed": 2026, "split": "train", "pages": 8,
                                     "policy": "one page from each of 8 sampled training writers; visual diversity to inspect in step 2",
                                     "page_ids": [p["page_id"] for p in development_pages]},
              "duplicate_basenames": {k: v for k, v in basename_sources.items() if len(v) > 1},
              "identical_content_groups": duplicate_contents,
              "checks": ["writer split disjointness", "page and line ID uniqueness",
                         "case-insensitive path collisions", "source inventory equality",
                         "all source byte sizes and SHA256", "all DGRL line counts",
                         "all line geometry, text and invalid label indices", "all line bounds",
                         "no identical source contents across splits"],
              "segmentation_acceptance": "Line counts are diagnostic only; later B0 requires matching, crop inspection, missed/merged/split/order error checks."}
    for relative, payload in sorted(annotations.items()):
        path = output_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split, pages in manifests.items():
        path = output_root / "manifests" / f"{split}_pages.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(page, ensure_ascii=False) + "\n" for page in pages), encoding="utf-8")
    (output_root / "manifests" / "train_development_pages.jsonl").write_text(
        "".join(json.dumps(page, ensure_ascii=False) + "\n" for page in development_pages),
        encoding="utf-8")
    report_path = output_root.parent / "reports" / "step1_data_audit.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gp-root", type=Path, default=ROOT.parent)
    parser.add_argument("--output-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    report = build(args.gp_root, args.output_root)
    print(json.dumps(report["splits"], indent=2))
    print("PASS: page manifests and separate annotations written.")


if __name__ == "__main__":
    main()
