from release_data import font
"""Run B0 on images only; never load GT annotations here."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from page_segmentation import DEFAULT_CONFIG, grayscale, load_config, segment_page
from prepare_page_manifest import ROOT, canonical_source, read_jsonl, require, sha256
from prepare_pages import json_file, jsonl_file


def overlay(image, lines, title):
    preview = Image.fromarray(grayscale(image)).convert("RGB")
    draw = ImageDraw.Draw(preview)
    font = font(30)
    for line in lines:
        x0, y0, x1, y1 = line["bbox_xyxy"]
        draw.rectangle((x0, y0, x1-1, y1-1), outline=(0, 145, 40), width=4)
        draw.text((max(0, x0-70), y0), str(line["order"]+1), fill=(0, 40, 220), font=font)
    preview.thumbnail((850, 1150))
    result = Image.new("RGB", (preview.width, preview.height+45), "white")
    result.paste(preview, (0, 45))
    draw = ImageDraw.Draw(result)
    draw.text((8, 8), title, fill="black", font=font(20))
    return result


def run(manifest, data_root, config_path, output, make_previews=True):
    config = load_config(config_path)
    rows = read_jsonl(manifest)
    require(rows, "Empty image manifest")
    ids = set()
    for row in rows:
        require(set(row) <= {"page_id", "image_path", "image_sha256", "width", "height"},
                "Use a GT-free *_images.jsonl manifest, not a ready/annotation manifest")
        require(row["page_id"] not in ids, "Duplicate page ID")
        require(Path(row["page_id"]).name == row["page_id"] and ":" not in row["page_id"], "Unsafe ID")
        ids.add(row["page_id"])
    # Avoid stale crops from an earlier config masquerading as current output.
    require(not output.exists() or not any(output.iterdir()), "Output must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    json_file(output / "run.json", {"status": "RUNNING", "config": config})
    json_file(output / "config.json", config)
    results = []
    for row in rows:
        source = (data_root / canonical_source(row["image_path"])).resolve()
        require(source.is_relative_to(data_root.resolve()), "Image outside data root")
        require(sha256(source) == row["image_sha256"], "Input image hash mismatch")
        started = time.perf_counter()
        result = segment_page(source, config)
        elapsed = time.perf_counter()-started
        lines = []
        folder = output / "lines" / row["page_id"]
        folder.mkdir(parents=True, exist_ok=True)
        for line in result.lines:
            line_id = f"{row['page_id']}-pred-{line.order:03d}"
            path = folder / f"{line_id}.png"
            line.image.save(path)
            lines.append({"line_id": line_id, "order": line.order, "bbox_xyxy": line.bbox,
                          "crop_path": path.relative_to(output).as_posix(),
                          "crop_sha256": sha256(path), "peak_y": line.peak_y})
        payload = {"page_id": row["page_id"], "status": result.status,
                   "input_image_path": row["image_path"], "input_sha256": row["image_sha256"],
                   "coordinate_system": "original_page_xyxy_half_open", "transform": result.transform,
                   "elapsed_seconds": elapsed, "lines": lines, "diagnostics": result.diagnostics}
        results.append(payload)
        json_file(output / "predictions" / f"{row['page_id']}.json", payload)
        if make_previews:
            preview = output / "previews" / f"{row['page_id']}_PRED.png"
            preview.parent.mkdir(parents=True, exist_ok=True)
            overlay(source, lines, f"PRED B0 | {row['page_id'].split('--')[1]}").save(preview)
        projection_path = output / "projections" / f"{row['page_id']}.npz"
        projection_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(projection_path, raw=result.projection, smooth=result.smooth_projection)
        print(f"{row['page_id'].split('--')[1]}: {result.status}, {len(lines)} predicted lines", flush=True)
    jsonl_file(output / "page_predictions.jsonl", results)
    json_file(output / "run.json", {"status": "PASS", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                   "scope": "B0 image-only detection; PASS means execution, not accuracy acceptance",
                                   "pages": len(results), "predicted_lines": sum(len(r["lines"]) for r in results),
                                   "input_manifest_sha256": sha256(manifest), "config": config,
                                   "source_sha256": {name: sha256(ROOT / name) for name in
                                                     ("page_segmentation.py", "segment_pages.py")},
                                   "photo_dev": "pending: user has no independent photo available"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/train_development_images.jsonl")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-previews", action="store_true", help="Save disk on larger batches")
    args = parser.parse_args()
    run(args.manifest, args.data_root, args.config, args.output, not args.no_previews)


if __name__ == "__main__":
    main()
