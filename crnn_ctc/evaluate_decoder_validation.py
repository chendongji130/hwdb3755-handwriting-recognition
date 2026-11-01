"""Compare frozen epoch-20 CTC greedy, prefix beam, and train-only trigram decoding."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ctc_beam import CharacterTrigram, prefix_beam_search
from data import LineDataset, collate_inference, read_manifest, valid_rows
from model import CRNN, greedy_decode

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--weights", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists")
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(args.repo / "segmentation/training"))
    from final_evaluation import aggregate, score_prediction

    manifests = args.repo / "segmentation/training/project/manifests"
    train_rows = valid_rows(read_manifest(manifests / "train.jsonl"))
    val_rows = valid_rows(read_manifest(manifests / f"{args.split}.jsonl"))
    if args.limit:
        val_rows = val_rows[:args.limit]
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if saved["epoch"] != 20:
        raise ValueError("Expected frozen epoch-20 checkpoint")
    chars = saved["characters"]
    model = CRNN(len(chars) + 1)
    model.load_state_dict(saved["model"])
    model = model.to(args.device).eval()
    lm = CharacterTrigram([row["text"] for row in train_rows], chars)
    loader = DataLoader(LineDataset(val_rows, args.data, args.repo), batch_size=args.batch_size,
                        shuffle=False, num_workers=0, collate_fn=collate_inference)
    lookup = {row["id"]: row for row in val_rows}
    candidates = {"greedy": [], "beam_no_lm": []}
    for weight in args.weights:
        candidates[f"lm_{weight:.1f}"] = []
    started = time.monotonic()
    with torch.inference_mode():
        for batch_index, (images, lengths, _, ids) in enumerate(loader):
            logits = model(images.to(args.device))
            greedy = greedy_decode(logits, chars, lengths)
            log_probs = logits.log_softmax(-1).cpu().numpy()
            for k, id_ in enumerate(ids):
                candidates["greedy"].append(score_prediction(lookup[id_], greedy[k], set()))
                frame = log_probs[k, :int(lengths[k])]
                for name in candidates:
                    if name == "greedy":
                        continue
                    weight = 0.0 if name == "beam_no_lm" else float(name.split("_")[1])
                    text = prefix_beam_search(frame, chars, beam_width=args.beam_width,
                                              top_k=args.top_k, lm=lm, lm_weight=weight,
                                              length_bonus=weight * math.log(len(chars)))
                    candidates[name].append(score_prediction(lookup[id_], text, set()))
            if (batch_index + 1) % 10 == 0 or len(candidates["greedy"]) == len(val_rows):
                print(json.dumps({"lines": len(candidates["greedy"]), "total": len(val_rows),
                                  "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)
    # Saved greedy predictions are independent evidence of the same frozen model.
    if not args.limit and args.batch_size == 16:
        prior_path = (args.checkpoint.parent / "best_validation_predictions.jsonl" if args.split == "val"
                      else ROOT / "crnn_ctc/test_epoch20/line_predictions.jsonl")
        prior = {row["id"]: row["prediction"] for row in read_manifest(prior_path)}
        if any(row["prediction"] != prior[row["id"]] for row in candidates["greedy"]):
            raise AssertionError("Greedy predictions differ from the frozen checkpoint's saved validation output")
    for name, rows in candidates.items():
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    scope = ("validation: decoder weight selection" if args.split == "val" else
             "fixed, previously viewed test: exploratory evaluation of validation-selected decoder")
    summary = {"scope": scope, "checkpoint_epoch": saved["epoch"],
               "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               "language_model_source": "valid training transcriptions only",
               "training_text_lines": len(train_rows), "beam_width": args.beam_width,
               "batch_size": args.batch_size,
               "top_k_nonblank_per_frame": args.top_k,
               "length_bonus": "lm_weight * log(vocabulary_size)",
               "elapsed_seconds": round(time.monotonic() - started, 1),
               "results": {name: aggregate(rows) for name, rows in candidates.items()}}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
