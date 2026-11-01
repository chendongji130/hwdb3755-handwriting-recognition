# CRNN-CTC implementation check (2026-10-28)

Local code: `data.py`, `model.py`, `train.py`, `smoke.py`, and `test_core.py`.
The original GitHub repository remains unmodified. The code imports its strict
DGRL reader and CER implementation, but uses a separately implemented CRNN:
grayscale line image at height 64, CNN features at width/4, two bidirectional
LSTM layers, and CTC with blank index 0. Decoding collapses repeats and removes
blanks, truncating each prediction to its unpadded time length.

Checks completed:

- Two real HWDB2.1 training lines passed through the CNN, LSTM, CTC loss, and
  backward gradient computation. The resulting loss was finite.
- One MPS optimizer step and a two-line validation scoring **smoke check**
  completed. The 100% CER from an essentially untrained model is not an
  experiment result and is not a checkpoint-selection value.
- Manifest dimensions show no CTC alignment-length failures among valid lines
  in train, validation, or test under the fixed height-64 resize.
- Deterministic tests cover grayscale preprocessing, repeated characters,
  CTC blank removal, padded decoding, and output length calculations.

For formal training, `train.py` evaluates the full validation split each
epoch, selects `best.pt` by validation CER, saves `last.pt` for restart, and
records `history.jsonl`, configuration, and best validation predictions.
The test split is not read by `train.py`.

Run from this directory with the project's Python environment, passing
`--repo`, `--data`, and `--output` paths. Add `--device mps` on this Mac.
`--smoke` performs only one training step and one validation batch.
