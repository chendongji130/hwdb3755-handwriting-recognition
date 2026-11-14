import subprocess,sys
from common import *
verify_frozen()
for domain in ['test','synthetic','pages','personal']:
 print('Generating '+domain,flush=True);subprocess.run([sys.executable,'-u','generate.py',domain],cwd=ROOT,check=True)
subprocess.run([sys.executable,'-u','evaluate.py'],cwd=ROOT,check=True)
