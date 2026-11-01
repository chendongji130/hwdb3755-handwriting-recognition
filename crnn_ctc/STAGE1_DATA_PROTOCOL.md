# CRNN-CTC: data and evaluation protocol (2026-10-28)

## Scope and provenance

This local work covers the group's CRNN-CTC handwritten text-line route. It does
not alter the GitHub repository or attribute its existing CNN and segmentation
system to this route. The source repository was inspected at commit
`f4db7cd64a887623ec528c93ae125dbe51b3a459`.

CASIA-HWDB2.1 archives supplied by the group:

| Archive | SHA-256 | DGRL files |
| --- | --- | ---: |
| `HWDB2.1Train.zip` | `96e673049f893af4006915d124d1a2b237c86edc51da1bb51a8cc4959ede5af3` | 1200 |
| `HWDB2.1Test.zip` | `c0fdd86d4b9addddd726c399c5cf0776d8d9376f906c69c03694d2c372db8a45` | 300 |

Both archives pass ZIP integrity checks. All 1500 individual DGRL SHA-256
digests match `segmentation/training/project/manifests/source_files.json`.
This check is reproducible with the local `audit_data.py`; its latest result
is saved in `stage1_audit.json` beside this document.
Unpacked data are in `<local data directory>/` outside the
Git repository. The repository's strict DGRL parser read all 1500 pages and
17292 lines. Line counts, exact Unicode text, image sizes and positions, and
invalid-label indices matched every manifest row, with zero discrepancies.

## Fixed split

Use the repository's `train.jsonl`, `val.jsonl`, `test.jsonl`, and
`writer_split.json`. Do not randomly resplit lines or mix writers. The official
HWDB2.1Train archive supplies both project training and validation writers.

| Split | Writers | Pages | All lines | Valid text lines | Valid reference characters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 216 | 1080 | 12400 | 12223 | 305301 |
| Validation | 24 | 120 | 1368 | 1327 | 32985 |
| Test | 60 | 300 | 3524 | 3432 | 83761 |

Valid means nonempty Unicode transcription and no invalid DGRL label indices.
The remaining 177/41/92 lines are excluded from training/validation/test CER,
respectively. The test split is used only for final evaluation, never for
training, vocabulary selection, checkpoint selection, or hyperparameter tuning.
The existing segmentation route has already examined this test inventory, so
later comparisons must be described as a fixed historical test comparison, not
a new blind benchmark.

## Output vocabulary and interface

Build the CRNN-CTC output vocabulary solely from valid **training**
transcriptions: 2294 distinct Unicode characters. Reserve index 0 for the CTC
blank and use a deterministic sorted character-to-index mapping in the saved
model metadata. Do not use validation or test labels to add categories. This
choice permits all 12223 valid training lines. By comparison, restricting
training to the existing 3950-class CNN vocabulary would keep only 10169 valid
training lines; it would drop 2054. Four validation characters and 11 test
characters are outside the training-derived vocabulary. Their full reference
lines stay in CER scoring, so the model receives no artificial benefit from
omitting difficult cases.

The line recognizer accepts a grayscale line image and returns a Unicode text
string. Input labels and reference character counts must not enter inference.
The existing segmentation route can be compared using the same line IDs and
reference texts even though its character vocabulary differs; report this
vocabulary difference alongside the CER comparison.

## Selection and scoring

Use validation CER to select the checkpoint and training settings. The primary
metric is corpus CER on all 1327 valid validation lines or 3432 valid test
lines: `sum(substitutions + deletions + insertions) / sum(reference characters)`.
Compute raw Unicode code-point Levenshtein distance using the repository's
`segmentation/training/final_evaluation.py` functions. Do not normalize case,
punctuation, digits, whitespace, or traditional/simplified characters; do not
average line CER values. Preserve predictions and references by manifest ID for
paired comparison. Also report exact-line accuracy and error examples as
secondary diagnostics. No CRNN-CTC metrics have been measured yet.
