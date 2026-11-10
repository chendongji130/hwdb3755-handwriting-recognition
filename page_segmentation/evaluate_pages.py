"""Score complete page strings after inference; never pass references to recognizers."""
import argparse
import json
from pathlib import Path

from prepare_page_manifest import read_jsonl, require, sha256
from prepare_pages import json_file


def character_edits(reference, prediction):
    """Raw Unicode code-point Levenshtein; deterministic S/D/I traceback."""
    n,m=len(reference),len(prediction)
    distance=[list(range(m+1))]+[[i]+[0]*m for i in range(1,n+1)]
    for i in range(1,n+1):
        for j in range(1,m+1):
            distance[i][j]=min(distance[i-1][j]+1,distance[i][j-1]+1,
                               distance[i-1][j-1]+(reference[i-1]!=prediction[j-1]))
    i,j=n,m; substitutions=deletions=insertions=0
    while i or j:
        if i and j and reference[i-1]==prediction[j-1] and distance[i][j]==distance[i-1][j-1]:
            i-=1;j-=1
        elif i and j and distance[i][j]==distance[i-1][j-1]+1:
            substitutions+=1;i-=1;j-=1
        elif i and distance[i][j]==distance[i-1][j]+1:
            deletions+=1;i-=1
        else:
            insertions+=1;j-=1
    return {"edits":distance[n][m],"substitutions":substitutions,"deletions":deletions,"insertions":insertions}


def evaluate(run, routes):
    references=json.loads((run/"references_evaluation_only.json").read_text(encoding="utf-8"))
    reference_index={r["page_id"]:r for r in references}
    require(len(reference_index)==len(references),"Duplicate reference pages")
    jobs=read_jsonl(run/"jobs.jsonl")
    expected={j["job_id"]:j for j in jobs}
    require(len(expected)==len(jobs),"Duplicate job IDs")
    summaries={};details={}
    for route in routes:
        folder=run/f"route_{route}"
        status=json.loads((folder/"status.json").read_text(encoding="utf-8"))
        require(status["status"] in ("PASS","COMPLETE_WITH_ERRORS"),"Incomplete route")
        lines=read_jsonl(folder/"line_predictions.jsonl")
        require(len(lines)==len(expected) and {r["job"]["job_id"] for r in lines}==set(expected),"Missing/extra recognition jobs")
        require(all(r["job"]==expected[r["job"]["job_id"]] for r in lines),"Changed recognition jobs")
        page_records=read_jsonl(folder/"page_predictions.jsonl")
        page_index={(r["page_id"],r["input_kind"]):r for r in page_records}
        require(len(page_index)==len(page_records) and set(page_index)=={(p,k) for p in reference_index for k in ["gt_line","b0_line"]},"Missing/extra page predictions")
        per_page=[]
        for (page_id,kind),record in sorted(page_index.items()):
            reference=reference_index[page_id]["reference"]
            # Check saved page output against ordered line results, including errors.
            ordered=sorted((r for r in lines if r["job"]["page_id"]==page_id and r["job"]["input_kind"]==kind),key=lambda r:r["job"]["order"])
            require(record["text"]=="".join(r["text"] for r in ordered),"Page assembly differs from line predictions")
            eligible=reference_index[page_id].get("valid_for_page_cer",True)
            counts=(character_edits(reference,record["text"]) if eligible else
                    {key:None for key in ("edits","substitutions","deletions","insertions")})
            per_page.append({"page_id":page_id,"input_kind":kind,"reference_characters":len(reference),
                             "prediction_characters":len(record["text"]),**counts,
                             "included_in_page_cer":eligible,
                             "exclusion_reason":reference_index[page_id].get("exclusion_reason"),
                             "cer":counts["edits"]/len(reference) if eligible and reference else None,
                             "exact":record["text"]==reference if eligible else None,"failed_lines":record["failed_lines"],
                             "reference":reference,"prediction":record["text"]})
        summaries[route]={}
        for kind in ("gt_line","b0_line"):
            all_rows=[r for r in per_page if r["input_kind"]==kind]
            rows=[r for r in all_rows if r["included_in_page_cer"]]
            chars=sum(r["reference_characters"] for r in rows)
            counts={key:sum(r[key] for r in rows) for key in ["edits","substitutions","deletions","insertions"]}
            summaries[route][kind]={"pages":len(rows),"processed_pages":len(all_rows),
                                   "excluded_pages":len(all_rows)-len(rows),"reference_characters":chars,**counts,
                                   "cer":counts["edits"]/chars if chars else None,
                                   "exact_pages":sum(r["exact"] for r in rows),
                                   "failed_lines":sum(r["failed_lines"] for r in rows)}
        summaries[route]["b0_minus_gt_cer_percentage_points"]=(100*(summaries[route]["b0_line"]["cer"]-summaries[route]["gt_line"]["cer"])
                                                                       if summaries[route]["gt_line"]["cer"] is not None else None)
        details[route]=per_page
    report={"scope":"Fixed exposed development pages; integration diagnostics, not a generalization/acceptance benchmark",
            "processed_pages":len(reference_index),
            "evaluated_split_pages":{split:sum(r.get("split")==split for r in references) for split in sorted({r.get("split","unknown") for r in references})},
            "normalization":"none; raw Unicode code points, no added line separators for scoring",
            "decoder_protocol":"See each route provenance.json for actual decoder and fixed weights; batch size 1 for GT/B0",
            "references_sha256":sha256(run/"references_evaluation_only.json"),
            "evaluator_sha256":sha256(Path(__file__)),"routes":summaries,"per_page":details}
    json_file(run/"page_cer_summary.json",report)
    print(json.dumps(summaries,indent=2))
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--routes",nargs="+",choices=["a","b"],default=["a","b"])
    args=parser.parse_args();evaluate(args.run,args.routes)
