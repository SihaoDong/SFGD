"""Validation-only test of spatial and size support for weak ship detections."""
from pathlib import Path
import tempfile
import json
import numpy as np
import torch
from torchvision.ops import box_iou
from dense_froc import froc
from dense_infer import digest
from pixel_policy import apply
from yolo_metrics import yolo


def support(row):
    a=torch.from_numpy(row)
    if not len(a):
        return torch.empty(0,3)
    b=a[:,:4]*800
    wh=(b[:,2:]-b[:,:2]).clamp_min(2)
    center=(b[:,:2]+b[:,2:])*.5
    d=torch.cdist(center,center)
    iou=box_iou(b,b)
    # A nearby ship can support a weak proposal. Overlapping boxes are not evidence.
    peer=((a[:,4]-.30)/.30).clamp(0,1)
    neigh=(d/85).square().neg().exp()*peer[None]*(iou<.1)
    diff=torch.cdist(wh.log(),wh.log())
    consistent=neigh*(-diff.square()/.55).exp()
    dup=(((iou-.12)/.32).clamp(0,1)*(a[:,4,None]<a[:,4][None,:])).amax(1)
    return torch.stack([1-(-neigh.sum(1)*.5).exp(),1-(-consistent.sum(1)*.7).exp(),dup],1)


def rescore(row,features,weights):
    if not len(row) or not any(weights):
        return row
    r=torch.from_numpy(row).clone()
    r[:,4]=(r[:,4].logit(1e-6)+features@torch.tensor(weights,dtype=torch.float)).sigmoid()
    return r[r[:,4].argsort(descending=True,stable=True)].numpy()


def probe(root):
    plan=json.loads((root/'selection.json').read_text())
    choice=plan['winner']
    data=torch.load(root/'val.pt',weights_only=True)
    if plan['detector']!=data['sha'] or choice['sha']!=digest(root/choice['head']/'best.pt'):
        raise ValueError('Changed model')
    out=torch.load(root/choice['head']/'output.pt',weights_only=True)
    rows=[apply(r,i,o,**choice['policy']) for r,i,o in zip(data['rows'],data['ids'],out)]
    features=[support(row) for row in rows]
    gt=data['gt']
    if len(gt)!=546 or sum(map(len,gt))!=1904:
        raise ValueError('Requires the HRSID validation split')
    results={}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'dense.jsonl'
        for key,weights in [('reference',(0,0,0)),('nearby',(.24,0,0)),('similar',(0,.32,0)),
                            ('duplicate',(0,0,-.6)),('combined',(0,.32,-.6)),
                            ('strong',(0,.60,-1.2))]:
            pred=[rescore(r,x,weights) for r,x in zip(rows,features)]
            score=yolo(gt,pred,800)
            if key=='reference' and abs(score['map50_95']-choice['validation']['map50_95'])>1e-6:
                raise ValueError('Baseline metrics changed')
            with path.open('w') as f:
                for g,p in zip(gt,pred):
                    if len(g)>=10:
                        print(json.dumps(dict(gt=g.tolist(),pred=p.tolist())),file=f)
            crowd=froc(path)
            results[key]=dict(weights=weights,yolo=score,dense=crowd)
            print(key,score['map50'],score['map50_95'],[x['hits'] for x in crowd['points'].values()],flush=True)
    (root/'neighbors.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    probe(Path('runs/contour'))
