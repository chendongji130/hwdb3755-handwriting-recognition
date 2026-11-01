"""Time a bounded number of real HWDB2.1 CRNN-CTC training steps."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import LineDataset, collate, read_manifest, training_vocabulary
from model import CRNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    rows = read_manifest(args.repo / "segmentation/training/project/manifests/train.jsonl")
    characters = training_vocabulary(rows)
    mapping = {char: i + 1 for i, char in enumerate(characters)}
    loader = DataLoader(LineDataset(rows, args.data, args.repo), batch_size=args.batch_size,
                        shuffle=True, collate_fn=partial(collate, character_to_id=mapping))
    model = CRNN(len(characters) + 1).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    ctc = torch.nn.CTCLoss(blank=0)
    times = []
    for index, (images, labels, input_lengths, target_lengths, _, _) in enumerate(loader):
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images.to(args.device)).log_softmax(-1).transpose(0, 1)
        loss = ctc(logits, labels, input_lengths, target_lengths)
        loss.backward()
        optimizer.step()
        if args.device == "mps":
            torch.mps.synchronize()
        elif args.device == "cuda":
            torch.cuda.synchronize()
        times.append(time.monotonic() - start)
        if index + 1 >= args.steps:
            break
    print(json.dumps({"device": args.device, "batch_size": args.batch_size,
                      "steps": len(times), "seconds_total": round(sum(times), 2),
                      "seconds_per_step_after_warmup": round(sum(times[2:]) / max(1, len(times) - 2), 3),
                      "steps_per_epoch": len(loader)}, indent=2))


if __name__ == "__main__":
    main()
