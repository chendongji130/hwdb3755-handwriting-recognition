# Stage 4: frozen HWDB2.1 line test (2026-10-29)

## Frozen model and protocol

`experiment_01/frozen_epoch20.pt` was selected by validation CER among the
user-agreed first 20 epochs. Its SHA-256 is
`a5b4bfb52a2b130d297e10ed4a70380d947e512df94de62167d5801e19d0ede6`.
The test script `evaluate_test.py` read this checkpoint once and scored the
frozen `test.jsonl`. It made no model or decoding choices from test labels.
The test inventory was previously viewed by the group's segmentation route;
this is a fixed paired comparison, not a newly blind benchmark.

## Same valid line IDs and CER code

Both routes were compared on the same 3432 valid test line IDs, covering 83761
reference characters from 60 writers. The same 92 invalid/empty lines were
excluded. Predictions were scored using the repository's raw-Unicode
Levenshtein implementation, without text normalization.

| Route | Edits | CER | Exact lines |
| --- | ---: | ---: | ---: |
| Existing segmentation + CNN | 6021 | 7.1883% | 1137 / 3432 |
| Our CRNN-CTC, epoch 20 | 8152 | 9.7325% | 902 / 3432 |

CRNN has 2131 more edits, a 2.5441 percentage point higher CER. In paired
per-line edit counts, CRNN was better on 990 lines, worse on 1557, and tied on
885. By writer, it improved 17 and worsened 42, with one tied writer. The
repository's paired writer bootstrap gives a 95% interval of +1.0610 to
+4.5028 CER percentage points for CRNN minus the existing route. This is a
diagnostic of the fixed inventory, not a fresh independent significance claim.

Error profiles differ: the existing route had 2552 substitutions, 3024
deletions, and 445 insertions; CRNN had 6736 substitutions, 992 deletions, and
424 insertions. In alignment diagnostics, the segmentation route missed more
punctuation and digits, while CRNN made many more Han substitutions. These
observations motivate validation-based integration work; no fusion result has
been measured or claimed.

The test script took 24.35 seconds for 3432 CRNN lines on this Mac's MPS,
including data loading and scoring. This is not a controlled speed comparison
with the segmentation route. Input was an already located true line image, so
neither route's page-level detection or reading order was evaluated.

## Saved evidence and interface

`test_epoch20/summary.json`, `line_predictions.jsonl`, and
`paired_line_changes.jsonl` preserve all results. `inference_api.py` exposes
`CRNNRecognizer.recognize_line(image, line_id=None)` for the group's line-image
interface. It accepts a file path, PIL image, or uint8 NumPy grayscale/RGB
array and returns Unicode text. A validation-line smoke check matched the
saved epoch-20 validation prediction exactly. The GitHub repository was not
changed.
