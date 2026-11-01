"""Validation-only exploratory fusion of frozen segmentation and CRNN predictions."""

import difflib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return {row["id"]: row for row in (json.loads(s) for s in path.read_text(encoding="utf-8").splitlines())}


def edits(ref, hyp):
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        current = [i]
        for j, b in enumerate(hyp, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def confidence(row, i, j):
    chars = row["characters"]
    if len(chars) != len(row["prediction"]):
        raise ValueError(f"Character scores do not match text: {row['id']}")
    values = [float(x["score"]) for x in chars[i:j]]
    return sum(values) / len(values) if values else 1.0


def block_fuse(seg, crnn_text, threshold):
    source = seg["prediction"]
    out = []
    matcher = difflib.SequenceMatcher(None, source, crnn_text, autojunk=False)
    for tag, i, j, k, l in matcher.get_opcodes():
        if tag == "equal":
            out.append(source[i:j])
        elif tag == "insert":
            out.append(source[i:j])  # No segmentation score for an absent character.
        elif confidence(seg, i, j) < threshold:
            out.append(crnn_text[k:l])
        else:
            out.append(source[i:j])
    return "".join(out)


def line_fuse(seg, crnn_text, threshold):
    return crnn_text if confidence(seg, 0, len(seg["prediction"])) < threshold else seg["prediction"]


def main():
    seg = read(ROOT / "crnn_ctc/fusion/seg_val_1327.jsonl")
    crnn = read(ROOT / "crnn_ctc/experiment_01/best_validation_predictions.jsonl")
    assert set(seg) == set(crnn) and len(seg) == 1327
    rows = list(seg.values())
    assert all(r["reference"] == crnn[r["id"]]["reference"] for r in rows)
    n_chars = sum(len(r["reference"]) for r in rows)
    thresholds = [round(i / 100, 2) for i in range(5, 101, 5)]
    candidates = {"segmentation": {r["id"]: r["prediction"] for r in rows},
                  "crnn_ctc": {r["id"]: crnn[r["id"]]["prediction"] for r in rows}}
    for t in thresholds:
        candidates[f"block_{t:.2f}"] = {r["id"]: block_fuse(r, crnn[r["id"]]["prediction"], t) for r in rows}
        candidates[f"line_{t:.2f}"] = {r["id"]: line_fuse(r, crnn[r["id"]]["prediction"], t) for r in rows}
    errors = {name: {r["id"]: edits(r["reference"], cand[r["id"]]) for r in rows}
              for name, cand in candidates.items()}
    def score(selected_rows, name):
        return sum(errors[name][r["id"]] for r in selected_rows)
    summary = {name: {"edits": score(rows, name), "cer": score(rows, name) / n_chars,
                      "exact_lines": sum(r["reference"] == cand[r["id"]] for r in rows)}
               for name, cand in candidates.items()}
    # Writer-grouped five-fold tuning and evaluation of the threshold only.
    writers = sorted({r["writer"] for r in rows})
    folds = [{w for index, w in enumerate(writers) if index % 5 == fold} for fold in range(5)]
    cv = {}
    for kind in ("block", "line"):
        held_edits = held_chars = held_exact = 0
        choices = []
        for fold in folds:
            train = [r for r in rows if r["writer"] not in fold]
            held = [r for r in rows if r["writer"] in fold]
            names = ["segmentation"] + [f"{kind}_{t:.2f}" for t in thresholds]
            selected = min(names, key=lambda name: (score(train, name), name != "segmentation"))
            chosen = candidates[selected]
            held_edits += score(held, selected)
            held_chars += sum(len(r["reference"]) for r in held)
            held_exact += sum(r["reference"] == chosen[r["id"]] for r in held)
            choices.append({"held_writers": sorted(fold), "selected": selected})
        cv[kind] = {"edits": held_edits, "cer": held_edits / held_chars,
                    "exact_lines": held_exact, "folds": choices}
    oracle = sum(min(errors["segmentation"][r["id"]], errors["crnn_ctc"][r["id"]]) for r in rows)
    result = {"scope": "validation only; checkpoint was previously selected on this validation split",
              "lines": len(rows), "writers": len(writers), "reference_characters": n_chars,
              "standalone": {k: summary[k] for k in ("segmentation", "crnn_ctc")},
              "best_apparent_block": min(((k, v) for k, v in summary.items() if k.startswith("block_")), key=lambda x: x[1]["edits"]),
              "best_apparent_line": min(((k, v) for k, v in summary.items() if k.startswith("line_")), key=lambda x: x[1]["edits"]),
              "writer_grouped_cv": cv,
              "oracle_line_choice_diagnostic": {"edits": oracle, "cer": oracle / n_chars},
              "all_thresholds": summary}
    path = ROOT / "crnn_ctc/fusion/validation_fusion_summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "all_thresholds"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
