"""Small deterministic checks for the reusable CRNN-CTC code."""

import torch
from PIL import Image

from data import collate, prepare_image
from model import CRNN, greedy_decode


def main():
    image = prepare_image(Image.new("L", (100, 50), 255))
    assert image.shape == (1, 64, 128)
    assert image.max().item() == 0.0
    batch = collate([(image, "人人", "example")], {"人": 1})
    assert batch[2].tolist() == [32]
    assert batch[3].tolist() == [2]
    assert batch[1].tolist() == [1, 1]
    # IDs 1, 1, blank, 1 are two repeated characters after CTC collapse.
    ids = torch.tensor([[1, 1, 0, 1, 2, 2]])
    logits = torch.nn.functional.one_hot(ids, num_classes=3).float()
    assert greedy_decode(logits, ["人", "工"], torch.tensor([4])) == ["人人"]
    assert greedy_decode(logits, ["人", "工"], torch.tensor([6])) == ["人人工"]
    assert CRNN.output_lengths(torch.tensor([128, 129])).tolist() == [32, 32]
    print("core checks passed")


if __name__ == "__main__":
    main()
