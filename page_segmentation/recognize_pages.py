"""Two independent worker processes reuse frozen line recognizers on GT-free jobs."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import os

from prepare_page_manifest import ROOT, read_jsonl, sha256, require
from prepare_pages import json_file, jsonl_file

VENDOR = Path(os.environ.get("HWDB_RECOGNIZER_ROOT", str(ROOT.parent))).resolve()


def to_json(value):
    if isinstance(value, dict):
        return {str(k): to_json(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [to_json(v) for v in value]
    if hasattr(value,"item"):
        return value.item()
    return value


def load_engine(route, vendor, device, decoder):
    folder=vendor/("segmentation/runtime" if route=="a" else "crnn_ctc")
    sys.path.insert(0,str(folder))
    name="segmentation_api" if route=="a" else "inference_api"
    spec=importlib.util.spec_from_file_location("_integration_"+name,folder/(name+".py"))
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    if route=="a":
        return module.SegmentationRecognizer(device=device,model_dir=folder)
    return module.CRNNRecognizer(folder/"experiment_01/frozen_epoch20.pt",device=device,decoder=decoder)


def provenance(route,vendor,device,decoder,threads):
    import torch
    folder=vendor/("segmentation/runtime" if route=="a" else "crnn_ctc")
    files=(["best.pt","model.py","preprocessing.py","pipeline.py","segmentation_api.py",
            "inference_config.json","classes.json","scoring_models.json","lm_training_texts.json"] if route=="a" else
           ["experiment_01/frozen_epoch20.pt","model.py","data.py","inference_api.py","ctc_beam.py","lm_training_texts.json"])
    return {"route":route,"device":device,"decoder": "frozen_B_with_train_ngram" if route=="a" else decoder,
            "batch_size":1,"threads":threads,"torch_version":torch.__version__,
            "cuda_available":torch.cuda.is_available(),"vendor_sha256":{p:sha256(folder/p) for p in files},
            "adapter_sha256":sha256(Path(__file__))}


def validate_jobs(jobs, inventory):
    allowed={"job_id","page_id","input_kind","order","image_path","image_sha256","bbox_xyxy"}
    require(all(set(j)<=allowed for j in jobs),"Inference jobs must not contain references/GT text")
    require(len({j['job_id'] for j in jobs})==len(jobs),"Duplicate recognition job IDs")
    require(all(set(row)=={"page_id","input_kind"} for row in inventory),"Invalid page inventory fields")
    keys=[(r["page_id"],r["input_kind"]) for r in inventory]
    require(len(set(keys))==len(keys),"Duplicate inventory page")
    for page_id,kind in keys:
        require(Path(page_id).name==page_id and ":" not in page_id,"Unsafe page ID")
        require(kind in ("gt_line","b0_line"),"Unknown input kind")
    require(all((j["page_id"],j["input_kind"]) in keys for j in jobs),"Job missing from inventory")
    for key in keys:
        orders=sorted(j["order"] for j in jobs if (j["page_id"],j["input_kind"])==key)
        require(orders==list(range(len(orders))),"Missing or duplicate line order")


def assemble_pages(results, inventory):
    pages={(r["page_id"],r["input_kind"]):[] for r in inventory}
    for result in results:
        job=result["job"];pages[(job["page_id"],job["input_kind"])].append(result)
    records=[]
    for (page_id,kind),lines in sorted(pages.items()):
        lines.sort(key=lambda x:x["job"]["order"])
        records.append({"page_id":page_id,"input_kind":kind,"text":"".join(r["text"] for r in lines),
                        "line_texts":[r["text"] for r in lines],"failed_lines":sum(r["status"]!="ok" for r in lines)})
    return records


def reusable_result(old, job):
    # Paths can change after verified re-export; identity, pixels and geometry cannot.
    if old.get("status")!="ok":
        return False
    return all(old["job"].get(key)==job.get(key) for key in
               ("job_id","page_id","input_kind","order","image_sha256","bbox_xyxy"))


def worker(route,jobs_path,output,vendor,device,decoder,threads,reuse_run=None):
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if device=="cuda":
        require(torch.cuda.is_available(),"CUDA is unavailable in this Python environment")
    jobs=read_jsonl(jobs_path)
    inventory_path=jobs_path.parent/"page_inventory.json"
    inventory=(json.loads(inventory_path.read_text(encoding="utf-8")) if inventory_path.exists() else
               [{"page_id":p,"input_kind":k} for p,k in sorted({(j["page_id"],j["input_kind"]) for j in jobs})])
    validate_jobs(jobs,inventory)
    folder=output/f"route_{route}";folder.mkdir(parents=True,exist_ok=True)
    receipt=provenance(route,vendor,device,decoder,threads)
    receipt["jobs_sha256"]=sha256(jobs_path)
    receipt["inventory_sha256"]=sha256(inventory_path) if inventory_path.exists() else None
    previous_path=folder/"provenance.json"
    if previous_path.exists():
        require(json.loads(previous_path.read_text(encoding="utf-8"))==receipt,"Cannot resume with changed jobs/weights/settings")
    json_file(previous_path,receipt)
    json_file(folder/"status.json",{"status":"RUNNING","route":route})
    reusable={}
    if reuse_run:
        old_folder=reuse_run/f"route_{route}"
        old_provenance=json.loads((old_folder/"provenance.json").read_text(encoding="utf-8"))
        for key in ("route","device","decoder","batch_size","threads","torch_version","cuda_available","vendor_sha256"):
            require(old_provenance[key]==receipt[key],f"Incompatible reuse provenance: {key}")
        reusable={r["job"]["job_id"]:r for r in read_jsonl(old_folder/"line_predictions.jsonl")}
    engine=load_engine(route,vendor,device,decoder)
    # Route A freezes its own CPU thread setting at initialization.
    torch.set_num_threads(threads)
    results=[];fresh_seconds=0;reused_count=0
    try:
        for index,job in enumerate(jobs):
            image_path=Path(job["image_path"])
            require(sha256(image_path)==job["image_sha256"],"Recognition input changed")
            require(Path(job["job_id"]).name==job["job_id"] and ":" not in job["job_id"],"Unsafe job ID")
            target=folder/"lines"/(job["job_id"]+".json")
            if target.exists():
                result=json.loads(target.read_text(encoding="utf-8"))
                require(result["job"]==job,"Cached recognition job changed")
                reused_count+=1
            elif job["job_id"] in reusable and reusable_result(reusable[job["job_id"]],job):
                result=copy.deepcopy(reusable[job["job_id"]]);result["job"]=job
                result["reused_from"]={"run":str(reuse_run.resolve()),
                                       "provenance_sha256":sha256(reuse_run/f"route_{route}/provenance.json")}
                json_file(target,result);reused_count+=1
            else:
                started=time.perf_counter()
                try:
                    raw=engine.recognize_line(image_path,line_id=job["job_id"])
                    require(isinstance(raw.get("text"),str),"Recognizer did not return text")
                    result={"job":job,"status":"ok","text":raw["text"],"raw":to_json(raw),
                            "elapsed_seconds":time.perf_counter()-started}
                    if route=="a":
                        x0,y0,_,_=job["bbox_xyxy"]
                        result["character_boxes_page_xyxy"]=[[a+x0,b+y0,c+x0,d+y0] for a,b,c,d in raw["boxes"]]
                except Exception as error:
                    result={"job":job,"status":"error","text":"","error":f"{type(error).__name__}: {error}",
                            "elapsed_seconds":time.perf_counter()-started}
                json_file(target,result)
                fresh_seconds+=result["elapsed_seconds"]
            results.append(result)
            if (index+1)%5==0 or index==0 or index+1==len(jobs):
                print(f"route {route}: {index+1}/{len(jobs)} lines; last={result['status']}",flush=True)
        jsonl_file(folder/"line_predictions.jsonl",results)
        page_outputs=assemble_pages(results,inventory)
        for record in page_outputs:
            page_id,kind=record["page_id"],record["input_kind"]
            text_path=folder/"pages"/f"{page_id}--{kind}.txt";text_path.parent.mkdir(parents=True,exist_ok=True)
            text_path.write_text("\n".join(record["line_texts"])+"\n",encoding="utf-8")
        jsonl_file(folder/"page_predictions.jsonl",page_outputs)
        failures=sum(r["status"]!="ok" for r in results)
        json_file(folder/"status.json",{"status":"COMPLETE_WITH_ERRORS" if failures else "PASS",
                                       "route":route,"jobs":len(jobs),"failed_lines":failures,
                                       "inference_seconds":sum(r["elapsed_seconds"] for r in results),
                                       "new_inference_seconds_this_invocation":fresh_seconds,
                                       "reused_line_results_this_invocation":reused_count,
                                       "completed_at_utc":datetime.now(timezone.utc).isoformat()})
    except BaseException as error:
        json_file(folder/"status.json",{"status":"FAILED","error":str(error),"completed_lines":len(results)})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--vendor",type=Path,default=VENDOR)
    parser.add_argument("--routes",nargs="+",choices=["a","b"],default=["a","b"])
    parser.add_argument("--worker",choices=["a","b"])
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--decoder",choices=["greedy","beam","beam_lm"],default="beam_lm")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--reuse-run",type=Path,help="Explicitly reuse successful results with identical frozen model/settings/pixels")
    args=parser.parse_args()
    require(args.threads>0,"Invalid CPU threads")
    if args.worker:
        worker(args.worker,args.jobs,args.output,args.vendor,args.device,args.decoder,args.threads,args.reuse_run)
        return
    require(len(set(args.routes))==len(args.routes),"Duplicate routes")
    processes=[]
    try:
        for route in args.routes:
            command=[sys.executable,str(Path(__file__).resolve()),"--worker",route,"--jobs",str(args.jobs.resolve()),
                     "--output",str(args.output.resolve()),"--vendor",str(args.vendor.resolve()),"--device",args.device,
                     "--decoder",args.decoder,"--threads",str(args.threads)]
            if args.reuse_run:
                command.extend(["--reuse-run",str(args.reuse_run.resolve())])
            processes.append(subprocess.Popen(command,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)))
        while any(p.poll() is None for p in processes):
            time.sleep(.25)
        require(all(p.returncode==0 for p in processes),"Recognition worker failed; inspect status files")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate();process.wait()


if __name__=="__main__":
    main()
