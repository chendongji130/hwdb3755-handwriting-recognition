from release_data import font
"""Restore clean grayscale pages from audited DGRL; GT previews are separate."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare_page_manifest import ROOT, canonical_source, page_identity, read_jsonl, require, sha256


def restore_page(page):
    """Combine every grayscale foreground by minimum; do not threshold strokes."""
    height, width = page["height"], page["width"]
    require(height > 0 and width > 0, "Invalid page dimensions")
    canvas = np.full((height, width), 255, dtype=np.uint8)
    coverage = np.zeros((height, width), dtype=np.uint16)
    for line in page["lines"]:
        x, y, w, h = line.left, line.top, line.width, line.height
        require(0 <= x < x + w <= width and 0 <= y < y + h <= height,
                f"Line out of bounds: {line.index}")
        pixels = np.asarray(line.image())
        require(pixels.dtype == np.uint8 and pixels.shape == (h, w), "Invalid line pixels")
        roi = canvas[y:y+h, x:x+w]
        np.minimum(roi, pixels, out=roi)
        coverage[y:y+h, x:x+w] += pixels < 255
    require(np.array_equal(canvas < 255, coverage > 0), "Foreground union mismatch")
    # Every source ink value must survive, or be replaced by darker overlapping ink.
    for line in page["lines"]:
        roi = canvas[line.top:line.top+line.height, line.left:line.left+line.width]
        require(np.all(roi <= np.asarray(line.image())), "Source foreground erased")
    sizes = [line.width for line in page["lines"]]
    ordered = sorted(page["lines"], key=lambda line: (line.top, line.left))
    return canvas, {
        "foreground_pixels": int(np.count_nonzero(canvas < 255)),
        "multi_line_foreground_pixels": int(np.count_nonzero(coverage > 1)),
        "adjacent_vertical_bbox_overlaps": sum(
            a.top + a.height > b.top for a, b in zip(ordered, ordered[1:])),
        "minimum_line_width": min(sizes, default=0),
        "maximum_line_width": max(sizes, default=0),
        "minimum_line_height": min((line.height for line in ordered), default=0),
        "maximum_line_height": max((line.height for line in ordered), default=0),
        "line_count_gt": len(ordered),
    }


def verified_png(path, array):
    """Reuse only byte-exact decoded pixels; reject unexpected existing contents."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".png.tmp")
        Image.fromarray(array).save(temporary, format="PNG")
        with Image.open(temporary) as image:
            require(image.mode == "L" and np.array_equal(np.asarray(image), array),
                    f"PNG round-trip failed: {path}")
        temporary.replace(path)
        return "created"
    with Image.open(path) as image:
        require(image.mode == "L" and np.array_equal(np.asarray(image), array),
                f"Existing PNG differs; inspect before replacing: {path}")
    return "verified_existing"


def json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def jsonl_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def preview_image(array, gt, label, output):
    image = Image.fromarray(array).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = font(30)
    for line in gt["lines"]:
        x0, y0, x1, y1 = line["bbox_xyxy"]
        draw.rectangle((x0, y0, x1-1, y1-1), outline=(220, 30, 30), width=3)
        draw.text((max(0, x0-65), y0), str(line["order_gt"]+1), font=font, fill=(20, 40, 210))
    image.thumbnail((850, 1150))
    result = Image.new("RGB", (image.width, image.height + 50), "white")
    result.paste(image, (0, 50))
    draw = ImageDraw.Draw(result)
    draw.text((10, 5), f"GT ONLY | {label}", fill="black", font=font(20))
    draw.text((10, 28), "Boxes/order are annotations, not automatic detections.", fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


def contact_sheet(paths, output):
    sheet = Image.new("RGB", (4*430, 2*630), (230, 230, 230))
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            image.thumbnail((420, 620))
            sheet.paste(image, ((i % 4)*430+5, (i // 4)*630+5))
    sheet.save(output)


def build(gp_root, data_root, splits):
    started = time.perf_counter()
    gp_root, data_root = gp_root.resolve(), data_root.resolve()
    report_root = data_root.parent / "reports"
    report_root.mkdir(parents=True, exist_ok=True)
    # Invalidate a prior success marker before starting a new run.
    report_path = report_root / "step2_page_restoration.json"
    json_file(report_path, {"status": "RUNNING", "requested_splits": splits,
                            "started_at_utc": datetime.now(timezone.utc).isoformat()})
    spec = importlib.util.spec_from_file_location("restore_dgrl", gp_root / "Segmentation + CNN/dgrl.py")
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)
    all_rows = {}
    seen = set()
    for split in ("train", "val", "test"):
        rows = read_jsonl(data_root / "manifests" / f"{split}_pages.jsonl")
        for row in rows:
            require(row["page_id"] not in seen, "Global page ID collision")
            seen.add(row["page_id"])
            require(row["split"] == split, "Split mismatch")
            require(page_identity(row["source"])[0] == row["page_id"], "Page ID mismatch")
        all_rows[split] = rows
    dev = read_jsonl(data_root / "manifests/train_development_pages.jsonl")
    train_ids = {row["page_id"] for row in all_rows["train"]}
    require(len(dev) == 8 and len({row["page_id"] for row in dev}) == 8
            and all(row["page_id"] in train_ids and row["split"] == "train" for row in dev),
            "Invalid development subset")
    dev_ids = {row["page_id"] for row in dev}
    pages_report, split_stats, input_hashes, previews = [], {}, {}, {}
    for split in splits:
        ready, inference = [], []
        counts = Counter()
        input_hashes[split] = sha256(data_root / "manifests" / f"{split}_pages.jsonl")
        for i, row in enumerate(all_rows[split], 1):
            source = (gp_root / canonical_source(row["source"])).resolve()
            require(source.is_relative_to(gp_root), "Source escapes GP root")
            require(sha256(source) == row["source_sha256"], f"Changed source: {source}")
            page = reader.read_page(source)
            require((page["width"], page["height"]) == (row["width"], row["height"]), "Dimension mismatch")
            gt_path = data_root / canonical_source(row["annotation_path"])
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            require(gt["page_id"] == row["page_id"] and gt["source"] == row["source"]
                    and gt["width"] == page["width"] and gt["height"] == page["height"]
                    and len(gt["lines"]) == len(page["lines"]), "GT identity mismatch")
            for line, annotation in zip(page["lines"], gt["lines"]):
                require(annotation["bbox_xyxy"] == [line.left, line.top, line.left+line.width, line.top+line.height]
                        and annotation["line_index"] == line.index
                        and annotation["order_gt"] == line.index and annotation["text"] == line.text,
                        "GT differs from source")
            array, diagnostics = restore_page(page)
            image_path = data_root / canonical_source(row["image_path"])
            action = verified_png(image_path, array)
            file_hash = sha256(image_path)
            size = image_path.stat().st_size
            ready.append({**row, "image_status": "verified", "image_sha256": file_hash,
                          "image_bytes": size, "image_origin": "DGRL foreground-composited, background removed"})
            inference.append({"page_id": row["page_id"], "image_path": row["image_path"],
                              "image_sha256": file_hash, "width": row["width"], "height": row["height"]})
            pages_report.append({"page_id": row["page_id"], "split": split,
                                 "image_sha256": file_hash, "image_bytes": size,
                                 "pixel_sha256": __import__("hashlib").sha256(array.tobytes()).hexdigest(),
                                 "annotation_sha256": sha256(gt_path), **diagnostics})
            counts[action] += 1
            counts["pages"] += 1
            counts["image_bytes"] += size
            counts["foreground_pixels"] += diagnostics["foreground_pixels"]
            counts["multi_line_foreground_pixels"] += diagnostics["multi_line_foreground_pixels"]
            if row["page_id"] in dev_ids:
                output = report_root / "step2_gt_previews" / (row["page_id"] + "_GT.png")
                preview_image(array, gt, Path(row["source"]).stem, output)
                previews[row["page_id"]] = output
            if i % 100 == 0 or i == len(all_rows[split]):
                print(f"{split}: {i}/{len(all_rows[split])} PNG verified", flush=True)
        jsonl_file(data_root / "manifests" / f"{split}_pages_ready.jsonl", ready)
        jsonl_file(data_root / "manifests" / f"{split}_images.jsonl", inference)
        split_stats[split] = dict(counts)
    if "train" in splits:
        contact_sheet([previews[row["page_id"]] for row in dev], report_root / "step2_gt_previews/contact_sheet_GT.png")
        ready_index = {r["page_id"]: r for r in read_jsonl(data_root / "manifests/train_pages_ready.jsonl")}
        jsonl_file(data_root / "manifests/train_development_pages_ready.jsonl",
                   [ready_index[r["page_id"]] for r in dev])
        jsonl_file(data_root / "manifests/train_development_images.jsonl",
                   [{k: ready_index[r["page_id"]][k] for k in ("page_id", "image_path", "image_sha256", "width", "height")} for r in dev])
    report = {"status": "PASS", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Image restoration only, not automatic line segmentation or OCR",
              "splits": split_stats, "unprocessed_splits_this_run": sorted(set(all_rows)-set(splits)),
              "input_manifest_sha256": input_hashes, "builder_sha256": sha256(Path(__file__)),
              "reader_sha256": sha256(gp_root / "Segmentation + CNN/dgrl.py"),
              "development_manifest_sha256": sha256(data_root / "manifests/train_development_pages.jsonl"),
              "composition": "uint8 grayscale, white 255, pixelwise minimum, no threshold or resizing",
              "checks": ["source SHA256", "GT identity and geometry", "strict bounds",
                         "foreground union", "source ink not erased", "every PNG lossless decoded-pixel equality"],
              "elapsed_seconds": round(time.perf_counter()-started, 2),
              "visual_review": "pending; GT previews only for eight fixed training pages",
              "pages": pages_report}
    json_file(report_path, report)
    print(json.dumps({"status": report["status"], "splits": split_stats,
                      "elapsed_seconds": report["elapsed_seconds"]}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gp-root", type=Path, default=ROOT.parent)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split", choices=("train", "val", "test"), nargs="+", default=["train", "val"])
    args = parser.parse_args()
    require(len(set(args.split)) == len(args.split), "Duplicate split arguments")
    build(args.gp_root, args.data_root, args.split)


if __name__ == "__main__":
    main()
