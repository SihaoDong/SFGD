"""Validation-only selection of the position estimate and localization confidence."""
import argparse
import json
from pathlib import Path
import torch
from torchvision.ops import nms

from dense_infer import digest
from yolo_metrics import yolo


def apply(row,idx,out,strength,snap=False,penalty=0.,adaptive=False):
    if len(idx)==0:
        return row.numpy()
    delta,spread=out.split(4,1)
    r=row.clone()
    wh=(r[idx,2:4]-r[idx,:2])*800
    wh=wh.repeat(1,2).clamp_min(3)
    uncertainty=(spread/wh).mean(1)
    weight = strength
    if adaptive:
        # Reduce corrections when an edge is uncertain or shifts far from the proposal.
        variation=(spread/wh).square()+(delta/wh).square()*.25
        weight=strength/(1+variation/.025)
    updated=r[idx,:4]*800+weight*delta
    r[idx,:4]=(updated.round() if snap else updated).clamp(0,800)/800
    if penalty:
        # Use uncertainty to rank detections. Do not change the number of proposals.
        u=(uncertainty-.075).clamp(-.075,.3)
        r[idx,4]=(r[idx,4].logit(1e-5)-penalty*u).sigmoid()
    ids=nms(r[:,:4],r[:,4],.5)
    return r[ids].numpy()


def evaluate(data,out,policy):
    pred=[apply(row,idx,dx,**policy) for row,idx,dx in zip(data['rows'],data['ids'],out)]
    return yolo(data['gt'],pred,800)


def select(root):
    data=torch.load(root/'val.pt',weights_only=True)
    reference=yolo(data['gt'],data['rows'],800)
    results=[]
    for key in ('contour','box'):
        folder=root/key
        out=torch.load(folder/'output.pt',weights_only=True)
        ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        if ck['epoch']!=ck['cfg']['epochs'] or ck['cfg']['sha']!=data['sha']:
            raise ValueError('Mismatched or incomplete training')
        sha=digest(folder/'best.pt')
        for k,s,p,a in [(.4,False,0,False),(.75,False,0,False),(1.,False,0,False),
                        (.75,True,0,False),(.75,False,1.5,False),(.75,False,4.,False),
                        (1.,False,0,True),(1.,True,0,True),(1.,False,1.5,True)]:
            policy=dict(strength=k,snap=s,penalty=p,adaptive=a)
            m=evaluate(data,out,policy)
            results.append(dict(head=key,sha=sha,policy=policy,validation=m))
            print(key,k,s,p,a,round(m['map50']*100,3),round(m['map50_95']*100,3),flush=True)
    valid=[a for a in results if a['validation']['map50']>=reference['map50']-.002]
    if not valid:
        raise ValueError('No candidate meets the AP50 constraint')
    winner=max(valid,key=lambda a:a['validation']['map50_95'])
    result=dict(detector=data['sha'],reference=reference,winner=winner,results=results)
    (root/'selection.json').write_text(json.dumps(result,indent=2))
    print(winner)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('runs/contour'))
    torch.set_num_threads(1)
    select(p.parse_args().root)
