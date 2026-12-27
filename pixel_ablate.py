"""Validation diagnostics for a frozen boundary head. This script cannot update selection."""
import json
from pathlib import Path
import torch
from pixel_policy import apply
from yolo_metrics import yolo
from dense_infer import digest


def ablate(root):
    plan=json.loads((root/'selection.json').read_text())
    choice=plan['winner']
    val=torch.load(root/'val.pt',weights_only=True)
    if val['sha']!=plan['detector']:
        raise ValueError('Unexpected detector')
    results={}
    for key in ('box','contour'):
        ck=digest(root/key/'best.pt')
        expected=next(r['sha'] for r in plan['results'] if r['head']==key)
        if ck!=expected:
            raise ValueError('Boundary weights changed')
        out=torch.load(root/key/'output.pt',weights_only=True)
        for strength,snap in [(1,False),(1,True)] + ([(0,True)] if key=='box' else []):
            policy=dict(choice['policy'],strength=strength,snap=snap)
            name=key+('_rounded' if snap else '_continuous') if strength else 'round_only'
            rows=[apply(r,i,x,**policy) for r,i,x in zip(val['rows'],val['ids'],out)]
            metrics=yolo(val['gt'],rows,800,by_iou=True)
            print(name,metrics['map50'],metrics['map50_95'],flush=True)
            results[name]=metrics
    return results


if __name__=='__main__':
    torch.set_num_threads(1)
    root=Path('runs/contour')
    output=ablate(root)
    (root/'ablation.json').write_text(json.dumps(output,indent=2))
