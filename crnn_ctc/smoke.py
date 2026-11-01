"""Run a real-line forward/backward CTC check without claiming a trained model."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import LineDataset, collate, read_manifest, training_vocabulary
from model import CRNN, greedy_decode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    manifests = args.repo / "segmentation/training/project/manifests"
    rows = read_manifest(manifests / "train.jsonl")
    characters = training_vocabulary(rows)
    mapping = {char: i + 1 for i, char in enumerate(characters)}
    dataset = LineDataset(rows[:2], args.data, args.repo)
    batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=lambda items: collate(items, mapping))))
    images, labels, time_lengths, target_lengths, texts, ids = batch
    model = CRNN(len(characters) + 1)
    logits = model(images)
    assert logits.shape[1] == images.shape[-1] // 4
    assert logits.shape[-1] == len(characters) + 1
    log_probs = logits.log_softmax(-1).transpose(0, 1)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=False)(log_probs, labels,
                                                          time_lengths, target_lengths)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.classifier.weight.grad is not None
    print({"samples": ids, "vocabulary": len(characters), "images": list(images.shape),
           "output": list(logits.shape), "time_lengths": time_lengths.tolist(),
           "target_lengths": target_lengths.tolist(), "finite_ctc_loss": True,
           "backward": True,
           "untrained_prediction_lengths": [len(text) for text in greedy_decode(logits, characters, time_lengths)]})


if __name__ == "__main__":
    main()
