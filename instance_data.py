"""Native candidate patches and neighboring ship centers for local verification."""
from pathlib import Path
import cv2
import torch
from pixel_data import crop
from quality_features import ROOT
from hrsid_opt import save_atomic

SIDE=96
PAD=6
DEST=ROOT/'instance'


def prepare_frames(frames,rows,ids,ground_truth=None):
    images,boxes,targets=[],[],[]
    for j,(frame,p,i) in enumerate(zip(frames,rows,ids)):
        if not len(i):
            continue
        b=torch.as_tensor(p)[i,:4]*800
        pad=0 if ground_truth is None else PAD
        patch,origin=crop(frame,b.numpy(),SIDE+2*pad)
        images.append(torch.from_numpy(patch))
        origin=torch.from_numpy(origin).float()
        boxes.append(b-origin.repeat(1,2))
        if ground_truth is not None:
            g=ground_truth[j]*800
            near=torch.zeros(len(i),16,4)
            if len(g):
                centers=(g[:,:2]+g[:,2:])/2
                index=torch.cdist(origin+(SIDE/2+pad),centers).argsort(1)[:,:16]
                near[:,:index.shape[1]]=g[index]-origin[:,None].repeat(1,1,2)
            targets.append(near)
    if not images:
        return None
    result=dict(images=torch.cat(images),boxes=torch.cat(boxes))
    if targets:
        result['neighbors']=torch.cat(targets)
    return result


def cache(split):
    data=torch.load(ROOT/(split+'.pt'),weights_only=True)
    batches=[]
    for j in range(0,len(data['names']),64):
        s=slice(j,j+64)
        frames=[cv2.imread(str(Path('data/HRSID')/f),0) for f in data['names'][s]]
        batch=prepare_frames(frames,data['rows'][s],data['ids'][s],data['gt'][s] if split=='train' else None)
        if batch:
            batches.append(batch)
        if j%640==0:
            print(split,j,flush=True)
    result={k:torch.cat([batch[k] for batch in batches]) for k in batches[0]}
    assert len(result['images'])==len(data['x'])
    result.update(selection=data['selection'],names=data['names'])
    DEST.mkdir(exist_ok=True,parents=True)
    save_atomic(result,DEST/(split+'.pt'))
    print(split,result['images'].shape,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    cache('validation')
    cache('train')
