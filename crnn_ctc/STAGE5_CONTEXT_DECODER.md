# Stage 5: character-context decoding for the frozen CRNN-CTC

Date: 2026-10-29. Original experiments were run locally before this upload.

## Method and provenance

The epoch-20 CRNN-CTC checkpoint is unchanged (SHA-256
`a5b4bfb52a2b130d297e10ed4a70380d947e512df94de62167d5801e19d0ede6`).
The new decoder uses CTC prefix beam search with width 8 and the six most
probable nonblank characters per frame. A smoothed character trigram model is
trained exclusively on the 12,223 valid `train.jsonl` transcriptions. Its
portable text source is `lm_training_texts.json`, exported by
`export_train_lm_texts.py`; the training manifest SHA-256 is
`0b57c83a9660ad4cff27cf40b9c367875032abcb192a465abbd0600300ba9aad`.
The score adds `weight * (log P_LM(character | previous two characters) +
log(vocabulary size))` whenever a new character extends a CTC prefix. The
length term counters the prior's otherwise strong preference for short text.

This is a paper-inspired character language model decoder, not a reproduction
of any complete published architecture. Relevant sources include Tarride and
Kermorvant, *Revisiting N-Gram Models* (2024),
https://arxiv.org/pdf/2404.19317; and Wu, Yin, Liu, *Improving handwritten
Chinese text recognition using neural network language models* (2017),
https://www.sciencedirect.com/science/article/pii/S0031320316304472.

## Validation-only choice

The original 16-image batch size was retained to match the frozen validation
predictions exactly. The checkpoint had already been selected on this
validation split, so the figures are for decoder selection, not a fresh
independent performance estimate. Corpus CER is raw-Unicode edit distance
divided by total reference characters. All 1,327 valid validation lines and
32,985 reference characters were scored.

| Decoder | Edits | CER | Exact lines |
| --- | ---: | ---: | ---: |
| Greedy | 3,616 | 10.9626% | 246 |
| Prefix beam, no LM | 3,607 | 10.9353% | 246 |
| Character LM weight 0.1 | 2,287 | 6.9335% | 446 |
| Character LM weight 0.2 | 1,570 | 4.7597% | 626 |
| Character LM weight 0.4 | 1,042 | 3.1590% | 800 |
| **Character LM weight 0.6, selected** | **926** | **2.8073%** | **830** |
| Character LM weight 0.8 | 928 | 2.8134% | 834 |
| Character LM weight 1.0 | 1,012 | 3.0681% | 822 |
| Character LM weight 1.5 | 1,687 | 5.1144% | 690 |
| Character LM weight 2.0 | 3,706 | 11.2354% | 444 |

Weights above 0.8 increasingly inserted characters. No test labels were used
to choose the 0.6 weight. See `decoder_val_epoch20_batch16/summary.json` and
`decoder_val_epoch20_highweights/summary.json` for full artifacts.

The older `best_validation_predictions.jsonl` has
`exact_training_text_overlap=false` for every row because its exporter passed
an empty training-text set. A direct comparison against the training manifest
finds **260/1,327 validation lines** with exactly repeated transcriptions from
different writers. The LM weight 0.6 improved CER from 11.2290% to 2.9889%
on the 1,067 lines whose full text was not repeated, and from 9.7691% to
1.9937% on the 260 repeated-text lines. The trigram LM does not retrieve full
training lines, but same-domain and repeated text may still make performance
optimistic for new content.

## Fixed historical test, after freezing decoder

The previously viewed HWDB2.1Test inventory contains 3,432 valid lines,
83,761 reference characters, and 60 writers. The 0.6 weight was fixed from
validation before this run. This is a historical paired evaluation, not a
newly blind benchmark.

| Decoder or route | Edits | CER | Exact lines |
| --- | ---: | ---: | ---: |
| Frozen CRNN greedy | 8,152 | 9.7325% | 902 |
| Frozen CRNN beam, no LM | 8,126 | 9.7014% | 906 |
| **Frozen CRNN + train-only character LM** | **2,780** | **3.3190%** | **2,330** |
| Teammate segmentation + CNN (existing record) | 6,021 | 7.1883% | 1,137 |

The selected decoder was better than the existing segmentation route on
1,865 lines, worse on 401, and tied in edit count on 1,166. It had fewer edits
for 58 of the 60 test writers. A direct transcript comparison found 663/3,432
test lines whose entire text occurred in training, written by different
writers. The new decoder's CER was 3.4332% on the 2,769 nonrepeated lines and
2.7973% on the 663 repeated lines. All test line IDs and reference texts
matched the existing route's primary test inventory. Full predictions and
counts are in `decoder_test_epoch20_lm06/`.

## Deployment check and limits

`CRNNRecognizer(..., decoder="beam_lm")` loads the same frozen checkpoint and
the local training-text LM artifact. `decoder="greedy"` remains the default.
Ten fixed-seed single-line API examples exactly matched saved batch-size-1
validation predictions. Batch-size-1 validation CER was 2.9316% with LM and
11.0869% greedy. The original BLSTM processes padded timesteps, so changing
batch composition can alter outputs: with batch size 8, 46/1,327 greedy
validation predictions differed from the original batch-size-16 record.
Future retraining should make sequence lengths explicit in the recurrent
module; current single-image inference is evaluated separately here.

The 3.3190% test CER covers known line crops in this historical dataset. It
does not include line detection, page reading order, or self-collected
handwriting. Language-model gains depend on text domain; proper nouns,
numbers, rare characters, and text outside the 2,294-character output
vocabulary still need dedicated analysis. A new self-collected held-out set
is needed to assess the intended final use.

## Reproducibility

Run with Python 3.14 and the existing PyTorch/MPS environment:

```sh
python3 crnn_ctc/test_core.py
python3 crnn_ctc/test_decoder.py
python3 crnn_ctc/evaluate_decoder_validation.py --repo hwdb3755-handwriting-recognition --data data --checkpoint crnn_ctc/experiment_01/frozen_epoch20.pt --output NEW_OUTPUT_DIR --device mps --weights 0.6 --split val
```

The evaluation script refuses to overwrite an existing output directory.
