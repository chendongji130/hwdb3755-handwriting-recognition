"""Single-line CRNN-CTC inference interface for group integration."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import prepare_image
from ctc_beam import CharacterTrigram, prefix_beam_search
from model import CRNN, greedy_decode


class CRNNRecognizer:
    def __init__(self, checkpoint: str | Path, device: str = "cpu",
                 decoder: str = "greedy", lm_texts_path: str | Path | None = None):
        self.checkpoint = Path(checkpoint)
        saved = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.characters = saved["characters"]
        self.epoch = saved["epoch"]
        self.device = torch.device(device)
        self.model = CRNN(len(self.characters) + 1)
        self.model.load_state_dict(saved["model"])
        self.model.to(self.device).eval()
        if decoder not in ("greedy", "beam", "beam_lm"):
            raise ValueError("decoder must be greedy, beam, or beam_lm")
        self.decoder = decoder
        self.lm = None
        if decoder == "beam_lm":
            source = Path(lm_texts_path) if lm_texts_path else Path(__file__).with_name("lm_training_texts.json")
            payload = json.loads(source.read_text(encoding="utf-8"))
            if payload["training_lines"] != len(payload["texts"]):
                raise ValueError("Language-model training text count mismatch")
            self.lm = CharacterTrigram(payload["texts"], self.characters)

    @staticmethod
    def _image(image):
        if isinstance(image, Image.Image):
            return image.convert("L")
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8 or image.ndim not in (2, 3):
                raise ValueError("NumPy image must be uint8 grayscale or RGB")
            if image.ndim == 3 and image.shape[2] != 3:
                raise ValueError("Expected RGB image with three channels")
            return Image.fromarray(image).convert("L")
        with Image.open(image) as loaded:
            return loaded.convert("L")

    def recognize_line(self, image, line_id=None):
        image_tensor = prepare_image(self._image(image)).unsqueeze(0)
        length = self.model.output_lengths(torch.tensor([image_tensor.shape[-1]]))
        with torch.inference_mode():
            logits = self.model(image_tensor.to(self.device))
        if self.decoder == "greedy":
            text = greedy_decode(logits, self.characters, length)[0]
        else:
            weight = 0.6 if self.decoder == "beam_lm" else 0.0
            frame = logits.log_softmax(-1)[0, :int(length[0])].cpu().numpy()
            text = prefix_beam_search(frame, self.characters, beam_width=8, top_k=6,
                                      lm=self.lm, lm_weight=weight,
                                      length_bonus=weight * math.log(len(self.characters)))
        result = {"text": text, "model_epoch": self.epoch, "decoder": self.decoder}
        if line_id is not None:
            result["line_id"] = line_id
        return result
