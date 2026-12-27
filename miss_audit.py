"""Distinguish candidate loss from confidence and matching losses, per dense small ship."""
from pathlib import Path
from collections import Counter
import json
import torch
from crowd_recall import matched_truth
from hrsid_diagnostics import load_predictions
from pixel_policy import apply
from yolo_metrics import box_iou


def audit(data,scores,threshold,raw=None):
    counts=Counter()
    bins=Counter()
    for j,(g,p) in enumerate(zip(data,scores)):
        if len(g)<10:
            continue
        g=torch.as_tensor(g)
        small=(g[:,2:]-g[:,:2]).prod(1).sqrt()*800<32
        mask,_=matched_truth(g.numpy(),p,threshold,800)
        p=torch.as_tensor(p)
        iou=box_iou(g*800,p[:,:4]*800)
        qual=(iou>=.5)*p[:,4]
        best=qual.amax(1) if len(p) else torch.zeros(len(g))
        if raw is not None:
            possible=box_iou(g*800,raw[j][:,:4]*800).amax(1)>=.5
        for i in small.nonzero().flatten().tolist():
            if mask[i]:
                counts['matched']+=1
            elif best[i]>=threshold:
                counts['match_conflict']+=1
            elif best[i]>0:
                counts['below_threshold']+=1
                bins[str(int(float(best[i])*10)/10)]+=1
            elif raw is None:
                counts['uncovered']+=1
            elif possible[i]:
                counts['lost_after_proposals']+=1
            else:
                counts['no_raw_iou50']+=1
    return dict(counts=counts,low_score_bins=bins)


def validation_rows(root):
    plan=json.loads((root/'selection.json').read_text())
    choice=plan['winner']
    data=torch.load(root/'val.pt',weights_only=True)
    out=torch.load(root/choice['head']/'output.pt',weights_only=True)
    rows=[apply(r,i,o,**choice['policy']) for r,i,o in zip(data['rows'],data['ids'],out)]
    return data,rows,choice['validation']['threshold']


if __name__=='__main__':
    root=Path('runs/contour')
    torch.set_num_threads(1)
    data,rows,t=validation_rows(root)
    base=Path('runs/single')
    plan=json.loads((base/'plan.json').read_text())
    sources=json.loads((base/'comparison.json').read_text())
    selected=next(Path(r['run']) for r in sources if r['record']==plan)
    raw=torch.load(selected/'val_800_1.pt',weights_only=True)
    assert raw['names']==data['names'] and raw['sha']==data['sha']
    result=dict(validation=audit(data['gt'],rows,t,raw['raw']))
    gt,p,names=load_predictions(root/'test.jsonl')
    result['test']=audit(gt,p,t)
    print(json.dumps(result,indent=2))
