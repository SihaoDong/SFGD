"""Paired dense-scene recall differences at fixed false alarms per image, by scene bootstrap."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou
from dense_froc import froc,records


def events(row):
    truth=torch.tensor(row['gt'],dtype=torch.float32)
    small=((truth[:,2:]-truth[:,:2]).prod(1).sqrt()*800<32).numpy()
    p=torch.tensor(row['pred'],dtype=torch.float32).reshape(-1,5)
    p=p[p[:,4].argsort(descending=True,stable=True)]
    taken=np.zeros(len(truth),bool)
    hits=[]
    for score,overlap in zip(p[:,4].tolist(),box_iou(p[:,:4],truth).numpy()):
        overlap[taken]=-1
        idx=overlap.argmax()
        matched=overlap[idx]>=.50
        if matched:
            taken[idx]=True
        hits.append((score,int(not matched),int(matched and small[idx])))
    return int(small.sum()),hits


def curves(rows,group,weights,budgets):
    n=np.bincount(group,minlength=weights.shape[1])
    small=np.zeros_like(n)
    data=[]
    for row,j in zip(rows,group):
        count,det=events(row)
        small[j]+=count
        data.extend((s,fp,h,j) for s,fp,h in det)
    if not data:
        return np.zeros((len(weights),len(budgets)))
    scores,fp,hits,ids=np.array(sorted(data,key=lambda v:-v[0])).T
    ends=np.r_[scores[1:]!=scores[:-1],True]
    ids=ids.astype(int)
    out=[]
    for w in weights:
        mult=w[ids]
        total=small@w
        alarms=np.cumsum(mult*fp)[ends]
        found=np.r_[0,np.cumsum(mult*hits)[ends]]
        out.append(found[np.searchsorted(alarms,(n@w)*budgets,side='right')]/max(1,total))
    return np.array(out)


def compare(old,new,samples=2000,seed=312):
    sets=[[r for r in records(src) if len(r['gt'])>=10] for src in (old,new)]
    a,b=sets
    if not a or len(a)!=len(b) or any(r['file']!=t['file'] or r['gt']!=t['gt'] for r,t in zip(a,b)):
        raise ValueError('Expected identical ordered dense scenes and annotations')
    scenes,group=np.unique([r['file'].split('_')[0] for r in a],return_inverse=True)
    n=len(scenes)
    rng=np.random.default_rng(seed)
    weights=np.vstack([np.ones(n,dtype=int),rng.multinomial(n,np.full(n,1/n),size=samples)])
    budgets=np.array([.5,1,2,4])
    old_rec,new_rec=[curves(rows,group,weights,budgets) for rows in sets]
    for src,rec in zip((old,new),(old_rec,new_rec)):
        check=froc(src)['points']
        np.testing.assert_allclose(rec[0],[check[k]['recall'] for k in ['0.5','1','2','4']])
    delta=(new_rec-old_rec)*100
    result=dict(reference=str(old),candidate=str(new),images=len(a),groups=n,samples=samples,
                seed=seed,grouping='filename prefix before first underscore',delta_pp={})
    for j,k in enumerate(budgets):
        interval=np.percentile(delta[1:,j],[2.5,97.5])
        result['delta_pp'][f'{k:g}']=dict(estimate=float(delta[0,j]),interval95=interval.tolist())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('old',type=Path)
    p.add_argument('new',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    result=compare(args.old,args.new)
    args.out.write_text(json.dumps(result,indent=2))
    print(result)
