"""Run frozen B1 on test images; hide per-page debug logs and report quartiles."""
import json
import subprocess
import sys
import time
from pathlib import Path
from prepare_page_manifest import ROOT,require,sha256
from prepare_pages import json_file


def main():
    run=ROOT/'outputs/b1_official_test_gpu_v1'
    if (run/'b1/run.json').exists():
        receipt=json.loads((run/'b1/run.json').read_text(encoding='utf-8'))
        require(receipt['status']=='PASS' and receipt['pages']==300,'Existing segmentation is incomplete')
        require(receipt['manifest_sha256']==sha256(ROOT/'data/manifests/test_images.jsonl'),'Input manifest differs')
        require(receipt['config_sha256']==sha256(run/'frozen_config.json'),'Config differs')
        receipt['scope']='Fixed historical official test images; GT-free detection, no test parameter selection'
        receipt['test_scope_wrapper_sha256']=sha256(Path(__file__))
        receipt['metadata_finalized_from_completed_segmentation']=True
        json_file(run/'b1/run.json',receipt)
        print(f'B1 segmentation: 100% (300/300 pages; {receipt["line_jobs"]} predicted lines)',flush=True)
        return
    with (run/'segmentation.log').open('w',encoding='utf-8') as log:
        cmd=[sys.executable,str(ROOT/'run_page_optimization.py'),'--manifest',str(ROOT/'data/manifests/test_images.jsonl'),
             '--config',str(run/'frozen_config.json'),'--variant','curved','--output',str(run/'b1')]
        process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        quarter=0
        try:
            while process.poll() is None:
                count=len(list((run/'b1/working_pages').glob('*.png')))
                target=min(3,4*count//300)
                while quarter<target:
                    quarter+=1;print(f'B1 segmentation: {quarter*25}% ({count}/300 pages)',flush=True)
                time.sleep(2)
            require(process.returncode==0,'B1 test segmentation failed; inspect segmentation.log')
        finally:
            if process.poll() is None:process.terminate()
    receipt=json.loads((run/'b1/run.json').read_text(encoding='utf-8'))
    require(receipt['pages']==300 and receipt['variant']=='curved','Unexpected detector output')
    receipt['scope']='Fixed historical official test images; GT-free detection, no test parameter selection'
    receipt['test_scope_wrapper_sha256']=sha256(Path(__file__))
    json_file(run/'b1/run.json',receipt)
    print(f'B1 segmentation: 100% (300/300 pages; {receipt["line_jobs"]} predicted lines)',flush=True)


if __name__=='__main__':main()
