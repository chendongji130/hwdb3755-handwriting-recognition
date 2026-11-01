"""HWDB2.1 manifest loader, with no label-dependent inference preprocessing."""

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def valid_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["text"] and not row["invalid_label_indices"]]


def training_vocabulary(rows: list[dict]) -> list[str]:
    return sorted(set("".join(row["text"] for row in valid_rows(rows))))


def prepare_image(image: Image.Image, height: int = 64) -> torch.Tensor:
    """Keep aspect ratio; white becomes 0 and ink approaches 1."""
    if image.width < 1 or image.height < 1:
        raise ValueError("Empty line image")
    width = max(4, round(image.width * height / image.height))
    resized = image.convert("L").resize((width, height), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32)
    return torch.from_numpy((1.0 - array / 255.0).copy()).unsqueeze(0)


class LineDataset(Dataset):
    def __init__(self, rows: list[dict], data_root: Path, repo_root: Path):
        self.rows = valid_rows(rows)
        self.data_root = Path(data_root)
        sys.path.insert(0, str(Path(repo_root) / "segmentation/training/project"))
        from dgrl import read_page
        self._read_page = read_page

    @lru_cache(maxsize=8)
    def _page(self, source: str):
        return self._read_page(self.data_root / source)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = self._page(row["source"])["lines"][row["line_index"]].image()
        return prepare_image(image), row["text"], row["id"]


def collate(batch, character_to_id: dict[str, int]):
    images, texts, ids = zip(*batch)
    widths = torch.tensor([image.shape[-1] for image in images], dtype=torch.long)
    padded_width = int(math.ceil(max(widths).item() / 4) * 4)
    tensor = torch.zeros(len(images), 1, 64, padded_width, dtype=torch.float32)
    for i, image in enumerate(images):
        tensor[i, :, :, :image.shape[-1]] = image
    labels = []
    lengths = []
    for text in texts:
        labels.extend(character_to_id[char] for char in text)
        lengths.append(len(text))
    labels = torch.tensor(labels, dtype=torch.long)
    lengths = torch.tensor(lengths, dtype=torch.long)
    time_lengths = torch.div(widths, 4, rounding_mode="floor")
    # CTC needs another time step for each adjacent repeated character.
    required = [len(text) + sum(a == b for a, b in zip(text, text[1:])) for text in texts]
    if any(t < r for t, r in zip(time_lengths.tolist(), required)):
        raise ValueError("Line too narrow for CTC target after resizing")
    return tensor, labels, time_lengths, lengths, list(texts), list(ids)


def collate_inference(batch):
    images, texts, ids = zip(*batch)
    widths = torch.tensor([image.shape[-1] for image in images], dtype=torch.long)
    padded_width = int(math.ceil(max(widths).item() / 4) * 4)
    tensor = torch.zeros(len(images), 1, 64, padded_width, dtype=torch.float32)
    for i, image in enumerate(images):
        tensor[i, :, :, :image.shape[-1]] = image
    return tensor, torch.div(widths, 4, rounding_mode="floor"), list(texts), list(ids)
