"""Train CRNN-CTC on fixed HWDB2.1 writers and select by validation CER.

Use --smoke to check one optimizer step and one validation batch. Smoke results
are never checkpoints or reported as experiment metrics.
"""

import argparse
import json
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import LineDataset, collate, collate_inference, read_manifest, training_vocabulary
from model import CRNN, greedy_decode


def evaluate(model, loader, rows, characters, repo, device, smoke=False):
    sys.path.insert(0, str(repo / "segmentation/training"))
    from final_evaluation import aggregate, score_prediction
    lookup = {row["id"]: row for row in rows}
    scores = []
    model.eval()
    with torch.inference_mode():
        for batch_index, (images, lengths, _, ids) in enumerate(loader):
            logits = model(images.to(device))
            predictions = greedy_decode(logits, characters, lengths)
            scores.extend(score_prediction(lookup[id_], text, set()) for id_, text in zip(ids, predictions))
            if smoke and batch_index == 0:
                break
    return aggregate(scores), scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_dir = args.repo / "segmentation/training/project/manifests"
    train_rows = read_manifest(manifest_dir / "train.jsonl")
    val_rows = read_manifest(manifest_dir / "val.jsonl")
    characters = training_vocabulary(train_rows)
    mapping = {char: i + 1 for i, char in enumerate(characters)}
    train_loader = DataLoader(LineDataset(train_rows, args.data, args.repo), batch_size=args.batch_size,
                              shuffle=True, num_workers=0, collate_fn=partial(collate, character_to_id=mapping))
    val_loader = DataLoader(LineDataset(val_rows, args.data, args.repo), batch_size=args.batch_size,
                            shuffle=False, num_workers=0, collate_fn=collate_inference)
    device = torch.device(args.device)
    model = CRNN(len(characters) + 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=False)
    start_epoch, best_cer, bad_epochs = 1, float("inf"), 0
    if args.resume:
        checkpoint = torch.load(args.output / "last.pt", map_location=device, weights_only=False)
        if checkpoint["characters"] != characters:
            raise ValueError("Vocabulary differs from saved checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        start_epoch = checkpoint["epoch"] + 1
        best_cer = checkpoint["best_cer"]
        bad_epochs = checkpoint["bad_epochs"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        random.setstate(checkpoint["python_rng"])
        with (args.output / "resume_segments.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"start_epoch": start_epoch, "end_epoch": args.epochs,
                                     "lr": args.lr, "batch_size": args.batch_size,
                                     "device": args.device}, ensure_ascii=False) + "\n")
    else:
        (args.output / "config.json").write_text(json.dumps({
            "repo": str(args.repo), "data": str(args.data), "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr, "device": args.device,
            "seed": 2026, "image_height": 64, "vocabulary": characters,
            "blank_index": 0, "train_lines": len(train_loader.dataset),
            "validation_lines": len(val_loader.dataset), "smoke": args.smoke,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        steps = 0
        epoch_start = time.monotonic()
        for images, labels, input_lengths, target_lengths, _, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device))
            log_probs = logits.log_softmax(-1).transpose(0, 1)
            loss = ctc(log_probs, labels, input_lengths, target_lengths)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite CTC loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.detach().cpu())
            steps += 1
            if not args.smoke and steps % 100 == 0:
                print(json.dumps({"epoch": epoch, "step": steps,
                                  "steps_per_epoch": len(train_loader),
                                  "elapsed_seconds": round(time.monotonic() - epoch_start, 1),
                                  "train_loss_mean_so_far": loss_sum / steps}), flush=True)
            if args.smoke:
                break
        metrics, scores = evaluate(model, val_loader, val_rows, characters, args.repo, device, args.smoke)
        record = {"epoch": epoch, "steps": steps, "train_loss_mean": loss_sum / steps,
                  "elapsed_seconds": round(time.monotonic() - epoch_start, 1),
                  "validation": metrics, "smoke": args.smoke}
        print(json.dumps(record, ensure_ascii=False), flush=True)
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if args.smoke:
            break
        if metrics["cer"] < best_cer:
            best_cer = metrics["cer"]
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "characters": characters,
                        "epoch": epoch, "validation": metrics}, args.output / "best.pt")
            with (args.output / "best_validation_predictions.jsonl").open("w", encoding="utf-8") as stream:
                for score in scores:
                    stream.write(json.dumps(score, ensure_ascii=False) + "\n")
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "characters": characters, "epoch": epoch, "best_cer": best_cer,
                    "bad_epochs": bad_epochs,
                    "torch_rng": torch.get_rng_state(), "python_rng": random.getstate()},
                   args.output / "last.pt")
        if bad_epochs >= args.patience:
            print(json.dumps({"early_stop_after_epoch": epoch, "best_cer": best_cer}), flush=True)
            break


if __name__ == "__main__":
    main()
