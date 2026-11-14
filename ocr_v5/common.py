from pathlib import Path
import json,hashlib,sys,os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parent
# Packaged inference assets; no dataset is needed for prediction.
BASE=ROOT
V4=ROOT
# Optional original experiment inputs, intentionally excluded from Git.
DATA_ROOT=Path(os.environ.get('HWDB_PROJECT_DIR',str(ROOT/'local_data'))).expanduser().resolve()
DATA_BASE=DATA_ROOT/'hwdb21_crnn_expanded'
PREVIOUS_V4=DATA_ROOT/'hwdb21_context_v4'
V2=DATA_ROOT/'hwdb21_page_ocr_v2'
LINES=DATA_ROOT/'hwdb21_line_baseline'
PAGES=DATA_ROOT/'hwdb21_page_ocr'
PERSONAL=Path(os.environ.get('HWDB_PERSONAL_DIR',str(DATA_ROOT/'handwriting/evaluation_v2_20261113/inputs'))).expanduser().resolve()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)
def rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
def jsonl(p,rs):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8') as f:
  for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_frozen():
 f=read(ROOT/'results/frozen.json')
 for rel,h in f['files'].items():assert sha(ROOT/rel)==h,rel
 for rel,h in f['dependencies'].items():assert sha(Path(rel))==h,rel
 return f
