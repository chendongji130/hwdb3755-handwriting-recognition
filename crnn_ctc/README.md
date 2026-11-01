# HWDB2.1 handwritten text-line recognition (CRNN-CTC)

This directory contains the group's text-line recognition branch. It takes an **already cropped handwritten line image** and predicts a Unicode string. It does not use character segmentation or the isolated-character CNN, and it does not detect lines or reading order on a full page.

## Included work

- `model.py`, `data.py`, `train.py`: CRNN-CTC model, DGRL line loading, and training.
- `ctc_beam.py`, `inference_api.py`: greedy, CTC prefix-beam, and train-only character-trigram decoding.
- `experiment_01/frozen_epoch20.pt`: selected 20-epoch model weights; SHA-256 `a5b4bfb52a2b130d297e10ed4a70380d947e512df94de62167d5801e19d0ede6`.
- `lm_training_texts.json`: training transcriptions for the portable trigram decoder, exported from the repository's training manifest.
- `decoder_*/summary.json`: recorded validation and fixed-test results. Per-line test predictions are in `decoder_test_epoch20_lm06/`.

The raw HWDB2.1 images are **not** in this repository. Place the extracted `HWDB2.1Train` and `HWDB2.1Test` directories under a local data root. The split manifests are under `segmentation/training/project/manifests/`. See `STAGE1_DATA_PROTOCOL.md` and `STAGE5_CONTEXT_DECODER.md` for protocol and limitations.

## Inference on one cropped line

Install `requirements.txt`, then run from this directory:

```python
from inference_api import CRNNRecognizer

recognizer = CRNNRecognizer("experiment_01/frozen_epoch20.pt", device="cpu", decoder="beam_lm")
result = recognizer.recognize_line("line.png")
print(result["text"])
```

The image may also be a PIL image or `uint8` NumPy array. Use `device="cuda"` where CUDA is available, or `device="mps"` on a compatible Mac. `decoder="greedy"` and `decoder="beam"` are also supported.

## Evaluation

The validation decoder weight was selected on 1,327 valid HWDB2.1 lines. On the **previously viewed fixed test set** of 3,432 valid lines and 83,761 reference characters, the frozen model's greedy CER was 9.7325%; the validation-selected trigram decoder (weight 0.6) had CER 3.3190% and 2,330 exact lines. CER is corpus character edits divided by reference characters. These are known line crops, not page-level or self-collected handwriting results. The same-domain training text includes repeated full transcriptions, so generalization to new writing content remains to be measured.

To reevaluate, run `evaluate_decoder_validation.py` with `--repo`, `--data`, `--checkpoint`, `--output`, `--split`, and a suitable `--device`; see its argument parser. The script checks saved greedy predictions when batch size is 16. A different accelerator may yield small numerical differences, and batch size 1 has a separately recorded result because right padding affects the current BiLSTM.

Tests: `python test_core.py` and `python test_decoder.py`.
