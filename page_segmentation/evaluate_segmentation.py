from release_data import font
"""Post-hoc geometric/crop diagnostics. This is the only B0 step loading GT."""
import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from prepare_page_manifest import ROOT, canonical_source, read_jsonl, require, sha256
from prepare_pages import json_file
from segment_pages import overlay


def intersections(a, b):
    a, b = np.array(a, dtype=float).reshape(-1, 4), np.array(b, dtype=float).reshape(-1, 4)
    area_a = (a[:, 2]-a[:, 0])*(a[:, 3]-a[:, 1])
    area_b = (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])
    size = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:])
                      - np.maximum(a[:, None, :2], b[None, :, :2]))
    intersection = size[:, :, 0]*size[:, :, 1]
    iou = intersection / np.maximum(1, area_a[:, None]+area_b[None, :]-intersection)
    overlap = intersection / np.maximum(1, np.minimum(area_a[:, None], area_b[None, :]))
    return iou, overlap


def match_boxes(gt_boxes, pred_boxes, threshold=.5):
    iou, overlap = intersections(gt_boxes, pred_boxes)
    if not iou.size:
        return [], iou, overlap
    eligible = iou >= threshold
    # Cardinality dominates total IoU, so a high-IoU pair cannot hide more matches.
    reward = eligible * (min(iou.shape)+1+iou)
    g, p = linear_sum_assignment(reward, maximize=True)
    return [(int(i), int(j), float(iou[i, j])) for i, j in zip(g, p) if eligible[i, j]], iou, overlap


def crop_sheet(run, page_id, lines):
    sheet = Image.new("RGB", (1150, max(1, len(lines))*120+45), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), f"PREDICTED CROPS | {page_id.split('--')[1]} | no GT used", fill="black",
              font=font(20))
    for i, line in enumerate(lines):
        with Image.open(run / canonical_source(line["crop_path"])) as image:
            image.thumbnail((1080, 105))
            sheet.paste(image.convert("RGB"), (60, 45+i*120))
        draw.text((8, 55+i*120), str(i+1), fill="blue")
        draw.line((0, 44+(i+1)*120, 1149, 44+(i+1)*120), fill=(210, 210, 210))
    return sheet


def evaluate(run, gt_manifest, data_root, gp_root, threshold=.5, make_previews=True):
    run_info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    require(run_info["status"] == "PASS", "Incomplete segmentation run")
    predicted = read_jsonl(run / "page_predictions.jsonl")
    gt_rows = read_jsonl(gt_manifest)
    gt_index = {r["page_id"]: r for r in gt_rows}
    require(len(gt_index) == len(gt_rows), "Duplicate GT page ID")
    require(len({p["page_id"] for p in predicted}) == len(predicted)
            and {p["page_id"] for p in predicted} == set(gt_index), "Prediction/GT page inventory mismatch")
    spec = importlib.util.spec_from_file_location("b0_eval_dgrl", gp_root / "Segmentation + CNN/dgrl.py")
    reader = importlib.util.module_from_spec(spec); sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)
    total = Counter(); per_page = []
    diagnostic_folder = run / "evaluation"
    diagnostic_folder.mkdir(parents=True, exist_ok=True)
    for prediction in predicted:
        row = gt_index[prediction["page_id"]]
        gt = json.loads((data_root / canonical_source(row["annotation_path"])).read_text(encoding="utf-8"))
        lines = prediction["lines"]
        matches, iou, overlap = match_boxes([line["bbox_xyxy"] for line in gt["lines"]],
                                           [line["bbox_xyxy"] for line in lines], threshold)
        with Image.open(data_root / canonical_source(row["image_path"])) as source:
            image = np.array(source.convert("L"))
        require(sha256(data_root / row["image_path"]) == prediction["input_sha256"], "Changed input")
        for line in lines:
            x0, y0, x1, y1 = line["bbox_xyxy"]
            require(0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0], "Invalid prediction bbox")
            crop_path = run / canonical_source(line["crop_path"])
            require(sha256(crop_path) == line["crop_sha256"], "Changed crop")
            with Image.open(crop_path) as crop:
                require(crop.mode == "L" and np.array_equal(np.asarray(crop), image[y0:y1, x0:x1]), "Crop/box mismatch")
        source_page = reader.read_page(gp_root / canonical_source(row["source"]))
        gt_ink = sum(int(np.count_nonzero(np.asarray(line.image()) < 255)) for line in source_page["lines"])
        pred_ink = sum(int(np.count_nonzero(image[b[1]:b[3], b[0]:b[2]] < 255))
                       for b in [line["bbox_xyxy"] for line in lines])
        retained = 0; pair_quality = []
        for g, p, pair_iou in matches:
            line = source_page["lines"][g]
            pixels = np.asarray(line.image()) < 255
            box = lines[p]["bbox_xyxy"]
            x0, y0 = max(line.left, box[0]), max(line.top, box[1])
            x1, y1 = min(line.left+line.width, box[2]), min(line.top+line.height, box[3])
            ink = int(pixels[y0-line.top:y1-line.top, x0-line.left:x1-line.left].sum()) if x1>x0 and y1>y0 else 0
            crop_ink = int(np.count_nonzero(image[box[1]:box[3], box[0]:box[2]] < 255))
            retained += ink
            pair_quality.append({"gt_index": g, "pred_order": p, "iou": pair_iou,
                                 "gt_ink_recall": ink/max(1, int(pixels.sum())),
                                 "pred_ink_precision": ink/max(1, crop_ink)})
        matched_order = [g for g, p, _ in sorted(matches, key=lambda item: item[1])]
        inversions = sum(a>b for i, a in enumerate(matched_order) for b in matched_order[i+1:])
        # These flags are geometric candidates, not manually confirmed error counts.
        merge = np.flatnonzero((overlap >= .5).sum(axis=0) >= 2).tolist()
        split = np.flatnonzero((overlap >= .5).sum(axis=1) >= 2).tolist()
        detail = {"page_id": row["page_id"], "gt_lines": len(gt["lines"]), "pred_lines": len(lines),
                  "tp": len(matches), "fn": len(gt["lines"])-len(matches), "fp": len(lines)-len(matches),
                  "line_count_correct": len(gt["lines"]) == len(lines),
                  "all_boxes_matched": len(matches) == len(gt["lines"]) == len(lines),
                  "matched_order_inversions": inversions,
                  "merge_candidate_pred_orders": merge, "split_candidate_gt_indices": split,
                  "gt_ink_pixels": gt_ink, "pred_crop_ink_pixels": pred_ink,
                  "matched_retained_gt_ink_pixels": retained,
                  "matched_pairs": pair_quality,
                  "missed_gt_indices": sorted(set(range(len(gt["lines"]))) - {g for g, p, v in matches}),
                  "unmatched_pred_orders": sorted(set(range(len(lines))) - {p for g, p, v in matches})}
        per_page.append(detail)
        for key in ("tp", "fp", "fn", "gt_lines", "pred_lines", "gt_ink_pixels", "pred_crop_ink_pixels", "matched_retained_gt_ink_pixels", "matched_order_inversions"):
            total[key] += detail[key]
        total["line_count_correct_pages"] += int(detail["line_count_correct"])
        total["all_boxes_matched_pages"] += int(detail["all_boxes_matched"])
        if not make_previews:
            continue
        gt_preview = Image.fromarray(image).convert("RGB")
        draw = ImageDraw.Draw(gt_preview)
        for line in gt["lines"]:
            x0,y0,x1,y1=line["bbox_xyxy"]
            draw.rectangle((x0,y0,x1-1,y1-1), outline=(220,30,30), width=4)
        gt_preview.thumbnail((850,1150))
        pred_preview=overlay(image, lines, f"PRED B0 | TP={len(matches)} FN={detail['fn']} FP={detail['fp']}")
        sheet=Image.new("RGB",(gt_preview.width+pred_preview.width,max(gt_preview.height+45,pred_preview.height)),"white")
        sheet.paste(gt_preview,(0,45));sheet.paste(pred_preview,(gt_preview.width,0))
        ImageDraw.Draw(sheet).text((8,8),"GT: red boxes (evaluation only)",fill="black",font=font(20))
        sheet.save(diagnostic_folder/f"{row['page_id']}_comparison.png")
        crop_sheet(run,row["page_id"],lines).save(diagnostic_folder/f"{row['page_id']}_crops.png")
    summary = {"scope": "Post-hoc box and crop diagnostics on the specified manifest; not OCR performance",
               "evaluated_split_pages": dict(Counter(row["split"] for row in gt_rows)),
               "iou_threshold": threshold, "matching": "maximum cardinality, then summed IoU; one-to-one",
               "merge_split_flags": "heuristic candidates: intersection/min(box areas)>=0.5 against >=2 boxes",
               "foreground_rule": "DGRL source pixels<255; matched-pair retained ink; all GT/pred denominators include unmatched lines",
               "pages": len(per_page), **dict(total),
               "precision": total["tp"]/max(1,total["tp"]+total["fp"]),
               "recall": total["tp"]/max(1,total["tp"]+total["fn"]),
               "f1": 2*total["tp"]/max(1,2*total["tp"]+total["fp"]+total["fn"]),
               "all_gt_ink_recall_via_matches": total["matched_retained_gt_ink_pixels"]/max(1,total["gt_ink_pixels"]),
               "all_pred_ink_precision_via_matches": total["matched_retained_gt_ink_pixels"]/max(1,total["pred_crop_ink_pixels"]),
               "gt_manifest_sha256": sha256(gt_manifest),
               "evaluator_sha256": sha256(Path(__file__)), "per_page": per_page}
    json_file(diagnostic_folder/"summary.json",summary)
    with (diagnostic_folder/"per_page.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        fields=["page_id","gt_lines","pred_lines","tp","fn","fp","line_count_correct","all_boxes_matched","matched_order_inversions"]
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(per_page)
    print(json.dumps({k:v for k,v in summary.items() if k!="per_page"},indent=2))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--gt-manifest",type=Path,default=ROOT/"data/manifests/train_development_pages_ready.jsonl")
    parser.add_argument("--data-root",type=Path,default=ROOT/"data")
    parser.add_argument("--gp-root",type=Path,default=ROOT.parent)
    parser.add_argument("--iou",type=float,default=.5)
    parser.add_argument("--no-previews",action="store_true")
    args=parser.parse_args()
    require(0 < args.iou <= 1,"Invalid IoU threshold")
    evaluate(args.run,args.gt_manifest,args.data_root,args.gp_root,args.iou,not args.no_previews)


if __name__=="__main__":
    main()
