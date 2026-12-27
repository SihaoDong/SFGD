"""Integer-aligned proposal crops. Training reads only the HRSID train partition."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from contour_audit import load_coco
from dense_infer import digest
from hrsid_opt import save_atomic

cv2.setNumThreads(0)
SIDE = 96
PAD = 10
MAX_SIDE = 74


def crop(im, boxes, side):
    centers = np.rint((boxes[:,:2]+boxes[:,2:])*.5).astype(int)
    start = centers - side//2
    coords = np.arange(side)
    padded = np.pad(im,side)
    return padded[start[:,1,None,None]+side+coords[:,None],start[:,0,None,None]+side+coords[None,:]], start


def train_samples(source, root):
    annotations = load_coco(source)
    samples = pq.read_table('data/hr_train.parquet').to_pylist()
    images, masks, boxes, names = [], [], [], []
    side=SIDE+2*PAD
    for sample in samples:
        name=Path(sample['image']['path']).name
        rows=annotations[Path(name).stem]
        if sorted(a['bbox'] for a in rows)!=sorted(sample['objects']['bbox']):
            raise ValueError(f'Mismatched annotations in {name}')
        rows=[a for a in rows if 3<=min(a['bbox'][2:]) and max(a['bbox'][2:])<=MAX_SIDE]
        if not rows:
            continue
        frame=cv2.imread(str(Path('data/HRSID')/name),0)
        b=np.array([x['bbox'] for x in rows],dtype=np.float32)
        b[:,2:]+=b[:,:2]
        patches,starts=crop(frame,b,side)
        y=np.zeros_like(patches)
        for i,a in enumerate(rows):
            contours=[np.rint(np.array(c).reshape(-1,2)-starts[i]).astype('i') for c in a['segmentation']]
            if contours:
                cv2.fillPoly(y[i],contours,1)
        local=b-np.tile(starts,2)
        images.append(patches)
        masks.append(y)
        boxes.append(local)
        names.extend([name]*len(b))
    tensors={k:torch.from_numpy(np.concatenate(items)) for k,items in
             [('images',images),('masks',masks),('boxes',boxes)]}
    assert len(set(names)&{Path(x['image']['path']).name for x in pq.read_table('data/hr_validation.parquet').to_pylist()})==0
    print('crops',len(names),'images',len(set(names)),'mask area',tensors['masks'].sum().item(),flush=True)
    save_atomic(dict(**tensors,names=names,source_sha=digest(source)),root/'pixels.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('train_json',type=Path)
    p.add_argument('--root',type=Path,default=Path('runs/contour'))
    args=p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    train_samples(args.train_json,args.root)
