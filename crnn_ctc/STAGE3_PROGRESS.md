# CRNN-CTC training progress

## Through epoch 8 (2026-10-28)

The first formal MPS run used the fixed writer-separated HWDB2.1 training and
validation manifests, train-derived 2294-character vocabulary, batch size 16,
AdamW at learning rate 0.001, and height-64 line images. The complete 1327-line
validation split was scored after every epoch. No test images were evaluated.

| Epoch | Validation CER | Exact lines / 1327 |
| ---: | ---: | ---: |
| 1 | 93.54% | 0 |
| 2 | 71.77% | 0 |
| 3 | 54.63% | 4 |
| 4 | 35.61% | 13 |
| 5 | 32.76% | 10 |
| 6 | 22.43% | 46 |
| 7 | 31.50% | 17 |
| 8 | **21.62%** | 64 |

Epoch 7 worsened despite falling training loss. Epoch 8 recovered and is the
current best. Its validation errors were 6230 substitutions, 537 deletions, and
365 insertions out of 32985 reference characters. The best and resumable
checkpoints were verified to be epoch 8. The epoch-8 pause was an intentional
interrupt after saving both checkpoints; a partial epoch 9 was discarded.

The next five-epoch segment resumes from `last.pt` at epochs 9-13 with learning
rate 0.0003. This is a validation-driven training adjustment; the test split
remains untouched. All results are preliminary validation values, not final
test results.

## Epochs 9-13 (2026-10-28)

Resumed from the epoch-8 checkpoint with AdamW learning rate reduced to 0.0003.
An initial resume attempt failed before epoch 9 because the saved Torch RNG
state was mapped to MPS; the code now restores that state on CPU. No checkpoint
was damaged. The five-epoch run then completed normally.

| Epoch | Validation CER | Exact lines / 1327 |
| ---: | ---: | ---: |
| 9 | 13.44% | 175 |
| 10 | 14.00% | 163 |
| 11 | 13.46% | 173 |
| 12 | 13.97% | 159 |
| 13 | **12.35%** | 187 |

The best and last checkpoints both identify epoch 13. Its validation set has
4073 edits (3397 substitutions, 529 deletions, 147 insertions) over 32985
reference characters. The test split has still not been evaluated. The result
is promising but remains substantially above the existing segmentation route's
historical test CER; no cross-route claim should be made until both are scored
on the same frozen test IDs.

## Epochs 14-18 (2026-10-28)

Resumed from epoch 13 with learning rate 0.0001. All five epochs completed
normally; the test split was not evaluated.

| Epoch | Validation CER | Exact lines / 1327 |
| ---: | ---: | ---: |
| 14 | 11.57% | 217 |
| 15 | 11.51% | 227 |
| 16 | 11.47% | 226 |
| 17 | 11.32% | 241 |
| 18 | **11.15%** | 233 |

The best and last checkpoints both identify epoch 18. The epoch-18 validation
set has 3677 edits (3081 substitutions, 446 deletions, 150 insertions) over
32985 reference characters. CER has improved in each of these five epochs,
though gains are small. The exact-line count is a secondary diagnostic and can
vary independently of corpus CER. The next decision is whether another
validation-only fine-tuning segment is worth the compute before the single
fixed test evaluation.

## User-selected limit: 20 epochs (2026-10-29)

The third segment used learning rate 0.00005. Epoch 19 validation CER was
11.08%; epoch 20 improved to **10.96%** (3616 edits / 32985 reference
characters, 1327 valid lines). Epoch 21 later completed at 11.11%, and epoch
22 began, before the user specified that 20 epochs were sufficient. Training
was immediately stopped. Epochs after 20 are excluded from the selected
result; the execution history is retained rather than erased. The selected
epoch-20 weights are frozen separately as `experiment_01/frozen_epoch20.pt`.
