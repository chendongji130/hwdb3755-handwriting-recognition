"""Run the frozen teammate recognizer on the shared HWDB2.1 validation split."""

import argparse
import json
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; refusing to overwrite predictions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo / "segmentation/training/project"))
    sys.path.insert(0, str(args.repo / "segmentation/runtime"))
    from dgrl import read_page
    from segmentation_api import SegmentationRecognizer

    rows = [json.loads(line) for line in (args.repo / "segmentation/training/project/manifests/val.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [row for row in rows if row["text"] and not row["invalid_label_indices"]]
    if args.limit:
        rows = rows[:args.limit]
    recognizer = SegmentationRecognizer(device=args.device)
    current_source = None
    page = None
    started = time.monotonic()
    with args.output.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows, 1):
            if row["source"] != current_source:
                current_source = row["source"]
                page = read_page(args.data / current_source)
            image = page["lines"][row["line_index"]].image()
            result = recognizer.recognize_line(image, line_id=row["id"])
            record = {"id": row["id"], "writer": row["writer"], "reference": row["text"],
                      "prediction": result["text"], "characters": result["characters"],
                      "cost": result["cost"], "boxes": result["boxes"]}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            if index % 50 == 0 or index == len(rows):
                stream.flush()
                print(json.dumps({"lines": index, "total": len(rows),
                                  "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
