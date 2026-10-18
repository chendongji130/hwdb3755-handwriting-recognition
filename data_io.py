from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def load_split(split):
    with np.load(ROOT/f'data/{split}_metadata.npz') as archive:
        data={k:archive[k] for k in archive.files}
    data['images']=np.memmap(ROOT/f'data/{split}_images.bin',mode='c',dtype=np.uint8,shape=(len(data['labels']),64,64))
    return data
