"""One-image demo using the frozen teammate interface."""
from pathlib import Path
import argparse,json
from segmentation_api import SegmentationRecognizer

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Recognize an already located handwritten text line')
    parser.add_argument('image',help='Path to your already located single-line image')
    parser.add_argument('--device',default='cpu');parser.add_argument('--line-id',default=None)
    args=parser.parse_args()
    engine=SegmentationRecognizer(device=args.device)
    result=engine.recognize_line(args.image,line_id=args.line_id)
    print(json.dumps(result,ensure_ascii=False,indent=2))
