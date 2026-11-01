"""One fixed-test evaluation of a frozen CRNN-CTC checkpoint.

Scores the same valid HWDB2.1 line IDs as the group's segmentation route.
This script never selects weights or changes inference parameters.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import LineDataset, collate_inference, read_manifest
from model import CRNN, greedy_decode


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty; fixed test already has artifacts")
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo / "segmentation/training"))
    from final_evaluation import (aggregate, compare_paired, group_metrics,
                                  per_writer_metrics, score_prediction)

    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if saved["epoch"] != 20:
        raise ValueError("Only the frozen user-selected epoch-20 model may be tested")
    characters = saved["characters"]
    model = CRNN(len(characters) + 1)
    model.load_state_dict(saved["model"])
    model = model.to(args.device).eval()
    manifest_dir = args.repo / "segmentation/training/project/manifests"
    train_rows = read_manifest(manifest_dir / "train.jsonl")
    test_rows = read_manifest(manifest_dir / "test.jsonl")
    training_texts = {row["text"] for row in train_rows if row["text"] and not row["invalid_label_indices"]}
    valid_rows = [row for row in test_rows if row["text"] and not row["invalid_label_indices"]]
    lookup = {row["id"]: row for row in valid_rows}
    dataset = LineDataset(test_rows, args.data, args.repo)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_inference)
    scores = []
    started = time.monotonic()
    with torch.inference_mode():
        for index, (images, lengths, _, ids) in enumerate(loader):
            logits = model(images.to(args.device))
            predicted = greedy_decode(logits, characters, lengths)
            scores.extend(score_prediction(lookup[id_], text, training_texts)
                          for id_, text in zip(ids, predicted))
            if (index + 1) % 25 == 0:
                print(json.dumps({"batches": index + 1, "lines": len(scores)}), flush=True)
    if {score["id"] for score in scores} != set(lookup):
        raise AssertionError("Predictions do not cover every valid test ID")

    old_path = args.repo / "segmentation/results/final/line_predictions.jsonl"
    old = read_manifest(old_path)
    historical = aggregate(old)
    paired, changes = compare_paired(old, scores)
    summary = {
        "checkpoint_epoch": saved["epoch"], "checkpoint_sha256": checkpoint_hash,
        "scope": "same fixed, previously viewed HWDB2.1 test inventory; known true line regions",
        "test_lines_total": len(test_rows), "test_lines_scored": len(scores),
        "excluded_invalid_or_empty_lines": len(test_rows) - len(scores),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "crnn_ctc_primary": aggregate(scores),
        "historical_segmentation_primary": historical,
        "paired_crnn_minus_segmentation": paired,
        "character_groups": group_metrics(scores),
        "per_writer": per_writer_metrics(scores),
        "test_used_for_model_selection": False,
    }
    with (args.output / "line_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for score in scores:
            stream.write(json.dumps(score, ensure_ascii=False) + "\n")
    with (args.output / "paired_line_changes.jsonl").open("w", encoding="utf-8") as stream:
        for change in changes:
            stream.write(json.dumps(change, ensure_ascii=False) + "\n")
    write_json(args.output / "summary.json", summary)
    print(json.dumps({"crnn": summary["crnn_ctc_primary"],
                      "historical_segmentation": historical,
                      "paired": paired}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
