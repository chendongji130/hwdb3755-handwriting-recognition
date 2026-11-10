"""Write a completion receipt only after the frozen full validation passes."""
import json
import shutil
from datetime import datetime,timezone
from pathlib import Path
from prepare_page_manifest import ROOT,sha256,require
from prepare_pages import json_file


def main():
    run=ROOT/'outputs/curved_validation_gpu_v1'
    summary=json.loads((run/'analysis/summary.json').read_text(encoding='utf-8'))
    protocol=json.loads((ROOT/'reports/curved_validation_gpu_v1_protocol.json').read_text(encoding='utf-8'))
    files=[p for p in protocol['sha256'] if p.endswith('.py')]+['recognize_validation_shards.py','analyze_validation_b1.py','write_validation_b1_report.py','complete_validation_b1.py']
    hashes={name:sha256(ROOT/name) for name in files}
    require(all(hashes[name]==protocol['sha256'][name] for name in hashes if name in protocol['sha256']),'Frozen source changed')
    execution=json.loads((run/'cnn_sharding_execution.json').read_text(encoding='utf-8'))
    require(hashes['recognize_validation_shards.py']==execution['launcher_sha256'],'Shard launcher changed')
    require(hashes['recognize_optimization.py']==execution['worker_sha256'],'Worker changed')
    for route in summary['routes'].values():
        for kind,e in route['error_types'].items():
            require(e['substitutions']+e['deletions']+e['insertions']==route['metrics'][kind]['edits'],'Edit counts differ')
    snapshot=run/'source_snapshots';snapshot.mkdir(exist_ok=True)
    for name in files:shutil.copyfile(ROOT/name,snapshot/Path(name).name)
    statuses={r:json.loads((run/f'recognition/route_{r}/status.json').read_text(encoding='utf-8')) for r in ['a','b']}
    require(all(s['status']=='PASS' and s['pages']==120 and s['jobs']==1355 and s['failed_lines']==0 for s in statuses.values()),'Recognition not complete')
    report=ROOT/'reports/B1完整validation报告_20261110.md'
    json_file(ROOT/'reports/curved_validation_gpu_v1_completed.json',
              {'status':'PASS','completed_at_utc':datetime.now(timezone.utc).isoformat(),
               'scope':'Full validation only; 120 processed, 99 scored / 27928 characters; 2710 unique B1 line results',
               'official_test_run':False,'photos_evaluated':False,
               'protocol_sha256':sha256(ROOT/'reports/curved_validation_gpu_v1_protocol.json'),
               'summary_sha256':sha256(run/'analysis/summary.json'),'report_sha256':sha256(report),
               'source_snapshot_sha256':hashes,'route_status':statuses})
    print('Final completion audit: PASS; both routes complete, frozen sources unchanged, S+D+I totals correct')


if __name__=='__main__':main()
