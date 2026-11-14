"""Retain the frozen V2 default segmentation for controlled model comparison."""
from segment_v1 import detect_lines as original
def detect_lines(image,config):
    assert config.get('segmentation',{}).get('backend','local_v1')=='local_v1'
    return original(image,{'deskew':True,'seams':True,'smooth':.12,'distance':.85,'prominence':.06})
