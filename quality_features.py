"""Read visual evidence for the already localized proposals, without any label input."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision.ops import box_iou
from dense_infer import digest
from hrsid_opt import save_atomic
from miss_audit import validation_rows
from pixel_data import crop, SIDE, MAX_SIDE
from pixel_head import decode
from pixel_test import load_head

ROOT=Path('runs/quality')
PIXELS=Path('runs/contour')
BASE=Path('runs/single')


def context(row):
    b=row[:,:4]*800
    wh=(b[:,2:]-b[:,:2]).clamp_min(1)
    short,long=wh.sort(1).values.unbind(1)
    score=row[:,4]
    near=torch.cdist((b[:,:2]+b[:,2:])*.5,(b[:,:2]+b[:,2:])*.5)
    overlap=box_iou(b,b)
    stronger=score[:,None]<score[None,:]
    duplicate=(overlap*stronger).amax(1)
    dist=near.masked_fill(~stronger,1000).amin(1)
    support=(score[None,:]>.35)&(overlap<.1)
    crowd=(support*(-(near/120).square()).exp()).sum(1)
    full=(score>.35).sum().float().expand_as(long)
    margin=torch.minimum(b[:,:2],800-b[:,2:]).amin(1).clamp_min(0)
    return torch.stack([score.logit(1e-6),short.log(),long.log(),(short/long),
                        duplicate,dist.log1p(),crowd.log1p(),full.log1p(),margin.log1p()],1)


def eligible_indices(row):
    row=torch.as_tensor(row)
    wh=(row[:,2:4]-row[:,:2])*800
    use=(wh.amax(1)<=MAX_SIDE)&(wh.amin(1)>=3)&(row[:,4]>.06)
    return use.nonzero().flatten()


def collect(frame,row):
    row=torch.as_tensor(row)
    idx=eligible_indices(row)
    boxes=row[idx,:4]*800
    patches,starts=crop(frame,boxes.numpy(),SIDE)
    local=boxes-torch.from_numpy(starts).float().repeat(1,2)
    return torch.from_numpy(patches),local,context(row[idx]) if len(idx) else None,idx


def evidence(net,im,b):
    logits,seg=net(im[:,None],b)
    edge,spread=decode(logits)
    wh=(b[:,2:]-b[:,:2]).repeat(1,2)
    offsets=(edge-b).abs()
    p=logits.softmax(-1)
    peak=p.amax(-1)
    c=b-b.new_tensor([0,0,1,1])
    dist=(net.axis-c[:,:,None]).abs()
    entropy=-(logits.log_softmax(-1)*p).sum(-1)
    side_stats=[]
    for stat in (spread,spread/wh,offsets/wh,1-peak,entropy,(p*dist).sum(-1)/wh,
                 (p*(dist>1.05)).sum(-1),(p*(dist>wh[:,:,None]*.12)).sum(-1)):
        side_stats.extend((stat.mean(1),stat.amax(1)))
    coords=net.coords
    inside=((coords>=b[:,:2,None,None])&(coords<b[:,2:,None,None])).all(1)
    mask=seg.sigmoid()
    def avg(x,w):
        return (x*w).sum((1,2))/w.sum((1,2)).clamp_min(1)
    pos=avg(im,inside)
    neg=avg(im,~inside)
    inner=avg(mask,inside)
    outer=avg(mask,~inside)
    texture=avg((im-neg[:,None,None]).square(),~inside).sqrt()
    area=mask.sum((1,2)).clamp_min(1)
    evidence=[inner,outer,avg(inside.float(),mask),avg(mask,mask),area.log(),
              mask.amax((1,2)),avg(im,mask),pos,neg,texture,(pos-neg)/texture.clamp_min(.02),
              avg(im.square(),inside).sqrt(),(im*inside).amax((1,2))]
    return torch.stack(side_stats+evidence,1)


@torch.inference_mode()
def extract(net,frames,rows):
    if len(frames)!=len(rows) or not all(f is not None and f.shape==(800,800) for f in frames):
        raise ValueError('Expected one native 800 px frame per prediction set')
    parts=[collect(f,r) for f,r in zip(frames,rows)]
    ids=[x[3] for x in parts]
    if not any(map(len,ids)):
        return None,ids
    images=torch.cat([x[0] for x in parts])
    boxes=torch.cat([x[1] for x in parts])
    other=torch.cat([x[2] for x in parts if x[2] is not None])
    dev=next(net.parameters()).device
    stats=[]
    for im,b in zip(images.split(96),boxes.split(96)):
        stats.append(evidence(net,im.to(dev).float()/255,b.to(dev)).cpu())
    return torch.cat([other,torch.cat(stats)],1),ids


def features(net,rows,names):
    if len(names)!=len(rows):
        raise ValueError('Different numbers of images and predictions')
    allx,ids=[],[]
    for j in range(0,len(rows),48):
        frames=[cv2.imread(str(Path('data/HRSID')/f),0) for f in names[j:j+48]]
        x,index=extract(net,frames,rows[j:j+48])
        if x is not None:
            allx.append(x)
        ids.extend(index)
        if j%480==0:
            print('features',len(ids),flush=True)
    return torch.cat(allx),ids


def cache(split):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net,choice=load_head(PIXELS,BASE,device)
    sha=digest(PIXELS/'selection.json')
    if split=='train':
        data=torch.load(ROOT/'training.pt',weights_only=True)
        if data['selection']!=sha or data['edge']!=digest(BASE/'edge.pt'):
            raise ValueError('Training cache has changed')
        rows=data['rows']
    else:
        data,rows,_=validation_rows(PIXELS)
        rows=[torch.from_numpy(r) for r in rows]
    x,ids=features(net,rows,data['names'])
    assert torch.isfinite(x).all()
    print(split,len(ids),x.shape,flush=True)
    save_atomic(dict(x=x,ids=ids,rows=rows,gt=data['gt'],names=data['names'],selection=sha),ROOT/(split+'.pt'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('splits',nargs='+',choices=('train','validation'))
    torch.set_num_threads(2)
    for split in p.parse_args().splits:
        cache(split)
