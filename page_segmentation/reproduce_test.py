"""Explicit full GT/B1 test reproduction. It is never run during installation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True,help='Directory containing HWDB2.1Test/')
    parser.add_argument('--recognizer-root',type=Path,default=root.parent)
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    from release_data import validate_models
    validate_models(args.recognizer_root.resolve())
    env=os.environ.copy();env['HWDB_DATA_ROOT']=str(args.data_root.resolve())
    env['HWDB_RECOGNIZER_ROOT']=str(args.recognizer_root.resolve())
    def run(name,*options):
        subprocess.run([sys.executable,str(root/name),*map(str,options)],env=env,check=True)
    run('prepare_official_test.py')
    if args.prepare_only:return
    run('segment_official_test.py')
    run('official_test_recognition.py')
    run('evaluate_optimization.py','--run',root/'outputs/b1_official_test_gpu_v1/b1',
        '--gt-manifest',root/'data/manifests/test_pages_ready.jsonl')
    run('evaluate_official_test.py')
    print('Completed. Scores: '+str(root/'outputs/b1_official_test_gpu_v1/analysis/summary.json'))


if __name__=='__main__':main()
