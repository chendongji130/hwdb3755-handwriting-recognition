"""Build Kaggle inputs from tracked files and the repository's old baseline.

Raw datasets remain separate; no training or inference is performed.
"""
from pathlib import Path
import argparse,hashlib,json,zipfile

HERE=Path(__file__).resolve().parent
SEGMENTATION=HERE.parent
REPO=SEGMENTATION.parent

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--baseline-checkpoint',type=Path,default=REPO/'models/best.pt')
    parser.add_argument('--output-dir',type=Path,default=HERE/'generated')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    assert args.baseline_checkpoint.is_file(),'Provide the original 3755-class baseline checkpoint'
    assert sha(args.baseline_checkpoint)=='e399911f35dc9f403f8daac44e9e796ce56bdda54db81e77c555b8eb7929b247','Wrong original CNN checkpoint'
    project_zip=args.output_dir/'Segmentation_CNN_project.zip'
    with zipfile.ZipFile(project_zip,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted((HERE/'project').rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p,'Segmentation + CNN/'+p.relative_to(HERE/'project').as_posix())
        z.write(args.baseline_checkpoint,'Segmentation + CNN/baseline_cnn/models/best.pt')
    metadata=HERE/'frozen_input_metadata'
    receipt_bytes=(metadata/'receipt.json').read_bytes();receipt=json.loads(receipt_bytes)
    final_zip=args.output_dir/'04i(test)_input.zip'
    with zipfile.ZipFile(final_zip,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name,expected in receipt['files'].items():
            source=metadata/name
            if not source.is_file():source=SEGMENTATION/name
            assert source.is_file() and sha(source)==expected,'Frozen input changed: '+name
            z.write(source,'04i_test_frozen_input/'+name)
        z.writestr('04i_test_frozen_input/receipt.json',receipt_bytes)
    for target in [project_zip,final_zip]:
        with zipfile.ZipFile(target) as z:assert z.testzip() is None
        print(target)

if __name__=='__main__':main()
