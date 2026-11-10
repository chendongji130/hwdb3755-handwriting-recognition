"""Audit the completed GT/B1 official test and write its final receipt."""
import json
import shutil
from datetime import datetime,timezone
from pathlib import Path
from prepare_page_manifest import ROOT,require,sha256
from prepare_pages import json_file

RUN=ROOT/'outputs/b1_official_test_gpu_v1'


def main():
    protocol_path=RUN/'effective_protocol.json' if (RUN/'effective_protocol.json').exists() else RUN/'protocol.json'
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    status=json.loads((RUN/'status.json').read_text(encoding='utf-8'))
    summary=json.loads((RUN/'analysis/summary.json').read_text(encoding='utf-8'))
    require(status['status']=='PASS','Recognition incomplete or has failed lines')
    require(set(status['groups'])=={'gt_a','gt_b','b1_a','b1_b'},'Unexpected groups')
    require(all(s['pages']==300 and s['failed_lines']==0 and s['fresh_calls']+s['reused_results']==s['jobs'] for s in status['groups'].values()),'Group population/failures differ')
    require(sum(s['jobs'] for s in status['groups'].values())==14070,'Expected 14070 unique line results')
    require(summary['primary_pages']==253 and summary['reference_characters']==72053,'Primary population differs')
    require(sha256(RUN/'frozen_config.json')==protocol['config_sha256'],'Frozen config differs')
    for name,digest in protocol['source_sha256'].items():require(sha256(ROOT/name)==digest,'Frozen source differs: '+name)
    report=ROOT/'reports/B1官方test四组实验报告_20261110.md';require(report.exists(),'Report missing')
    extra=['write_official_test_report.py','complete_official_test.py']
    for name in extra:shutil.copyfile(ROOT/name,RUN/'source_snapshots'/name)
    receipt={'status':'PASS','completed_at_utc':datetime.now(timezone.utc).isoformat(),
             'scope':'Same-device GT/B1 x CNN/CRNN; fixed historical official test; no B0 or test parameter selection',
             'processed_pages_per_group':300,'primary_pages':253,'primary_reference_characters':72053,
             'unique_line_results':14070,'failed_lines':0,'b0_run':False,'photos_evaluated':False,
             'result_identity':'(group, job_id)',
             'protocol_sha256':sha256(RUN/'protocol.json'),'summary_sha256':sha256(RUN/'analysis/summary.json'),
             'effective_protocol_sha256':sha256(protocol_path),
             'execution_revision_sha256':sha256(RUN/'execution_revision_01.json') if (RUN/'execution_revision_01.json').exists() else None,
             'report_sha256':sha256(report),'execution_status_sha256':sha256(RUN/'status.json'),
             'reporting_sources_sha256':{name:sha256(ROOT/name) for name in extra}}
    json_file(RUN/'completion.json',receipt)
    json_file(ROOT/'reports/b1_official_test_gpu_v1_completed.json',receipt)
    print('Official test final audit: PASS; four groups complete, 14070 unique rows, no B0, frozen inference unchanged')


if __name__=='__main__':main()
