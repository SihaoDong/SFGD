"""Compare distinct small-ship recall on dense scenes at equal false positives per image."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torchvision.ops import box_iou


def records(source):
    with source.open() as stream:
        for line in stream:
            yield json.loads(line)


def froc(source):
    images=total=0
    detections=[]
    for d in records(source):
        if len(d['gt'])<10:
            continue
        images+=1
        g=torch.tensor(d['gt'],dtype=torch.float)
        small=((g[:,2:]-g[:,:2]).prod(1).sqrt()*800<32).numpy()
        total+=int(small.sum())
        b=torch.tensor(d['pred'],dtype=torch.float).reshape(-1,5)
        if not len(b):
            continue
        b=b[b[:,4].argsort(descending=True,stable=True)]
        iou=box_iou(b[:,:4],g).numpy()
        taken=np.zeros(len(g),dtype=bool)
        for s,v in zip(b[:,4].tolist(),iou):
            v[taken]=-1
            best=v.argmax()
            hit=v[best]>=.5
            if hit:
                taken[best]=True
            detections.append((s,int(not hit),int(hit and small[best])))
    if not total:
        raise ValueError('No small ships in dense scenes')
    if not detections:
        return dict(images=images,small=total,points={
            str(k):dict(hits=0,recall=0.) for k in (.5,1,2,4)})
    arr=np.asarray(sorted(detections,key=lambda row:-row[0]))
    fp,hits=arr[:,1:].cumsum(axis=0).T
    end=np.r_[arr[1:,0]!=arr[:-1,0],True]
    points={}
    for budget in [.5,1,2,4]:
        allowed=end & (fp<=budget*images)
        count=int(hits[allowed].max(initial=0))
        points[str(budget)]=dict(hits=count,recall=count/total)
    return dict(images=images,small=total,points=points)


if __name__=='__main__':
    torch.set_num_threads(1)
    result={f:froc(Path(f)) for f in sys.argv[1:]}
    print(json.dumps(result,indent=2))
