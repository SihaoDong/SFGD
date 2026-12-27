"""Ship annotations in normalized cx,cy,w,h. Keep test data outside model selection."""
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
cv2.setNumThreads(0)


def records(name,part,root=Path('data')):
    if name == 'SSDD':
        base = root/name
        items = []
        for f in sorted((base/'images'/('test' if part=='test' else 'train')).glob('*.jpg')):
            labels = (base/'labels'/f.parent.name/(f.stem+'.txt')).read_text().splitlines()
            boxes = [list(map(float,line.split()[1:])) for line in labels if line.strip()]
            items.append((f,np.array(boxes,dtype='f').reshape(-1,4)))
        assert len(items) == (232 if part=='test' else 928)
        if part in ('train','validation'):
            rng = np.random.default_rng(41)
            ids = rng.permutation(len(items))
            items = [items[i] for i in (ids[:93] if part=='validation' else ids[93:])]
        return items
    if part=='full':
        return records(name,'train',root)+records(name,'validation',root)
    items = []
    for r in pq.read_table(root/f'hr_{part}.parquet').to_pylist():
        boxes = np.array(r['objects']['bbox'],dtype='f').reshape(-1,4)/800
        boxes[:,:2] += boxes[:,2:]/2
        items.append((root/name/Path(r['image']['path']).name,boxes))
    return items


class Ships(Dataset):
    def __init__(self,name,part,size,augment=False):
        self.name = name
        self.items = records(name,part)
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self,i):
        f,boxes = self.items[i]
        x = cv2.imread(str(f),0)
        if x is None:
            raise FileNotFoundError(f)
        s = self.size
        b = boxes.copy()
        x = cv2.resize(x,(s,s))
        if self.augment:
            if np.random.rand()<0.5:
                x = x.T
                b = b[:,[1,0,3,2]]
            for k in (0,1):
                if np.random.rand()<0.5:
                    x = np.flip(x,1-k)
                    b[:,k] = 1-b[:,k]
            if np.random.rand()<0.8:
                scale = np.random.uniform(0.7,1.35,2)
                shift = (1-scale)*np.random.rand(2)
                m = np.column_stack([np.diag(scale),shift*s])
                x = cv2.warpAffine(x,m,(s,s),borderValue=int(np.median(x[::8,::8])))
                center = b[:,:2]*scale+shift
                wh = b[:,2:]*scale
                lo,hi = (center-wh/2).clip(0,1),(center+wh/2).clip(0,1)
                valid = ((hi-lo)>np.maximum(wh*0.35,1/s)).all(1)
                b = np.concatenate([(lo+hi)/2,hi-lo],1)[valid].astype('f')
            x = cv2.convertScaleAbs(x,alpha=np.random.uniform(.75,1.35),beta=np.random.uniform(-8,8))
        return torch.from_numpy(np.ascontiguousarray(x))[None],torch.from_numpy(b),f.name


def collate(batch):
    x,b,files = zip(*batch)
    gt = torch.zeros(len(x),max(1,max(map(len,b))),4)
    for k,v in enumerate(b):
        gt[k,:len(v)] = v
    return torch.stack(x),gt,files
