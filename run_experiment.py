"""Prepare local official archives, train, and generate the result report."""
from pathlib import Path
import json,sys,subprocess,os,argparse

ROOT=Path(__file__).resolve().parent

def status(stage,**extra):
    (ROOT/'run_status.json').write_text(json.dumps({'stage':stage,**extra},indent=2),encoding='utf-8')
    print(stage,flush=True)

def run(script,log,args=None):
    environment=os.environ.copy();environment['PYTHONIOENCODING']='utf-8';environment['MPLBACKEND']='Agg'
    with (ROOT/'logs'/log).open('w',encoding='utf-8') as out:
        process=subprocess.Popen([sys.executable,'-u',str(ROOT/script),*(args or [])],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=environment)
        for line in process.stdout:out.write(line);out.flush();print(line,end='',flush=True)
        code=process.wait()
        if code:raise RuntimeError(f'{script} exited with {code}; see logs/{log}')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path(os.environ.get('HWDB_DATA_DIR',ROOT/'raw_data')))
    args=parser.parse_args()
    (ROOT/'logs').mkdir(exist_ok=True)
    try:
        required=[ROOT/'data_audit.json',*[ROOT/'data'/f'{split}_{suffix}' for split in ['train','val','test'] for suffix in ['images.bin','metadata.npz']]]
        if not all(path.is_file() for path in required):
            status('preparing_images_and_writer_splits');run('prepare_data.py','prepare.log',['--data-dir',str(args.data_dir.resolve())])
        status('training_cnn');run('train.py','train.log')
        status('building_executed_notebook_and_figures');run('build_outputs.py','outputs.log')
        status('completed')
    except Exception as exc:
        status('failed',error=str(exc));raise

if __name__=='__main__':main()
