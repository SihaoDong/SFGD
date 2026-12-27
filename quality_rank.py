"""Fit a proposal quality estimator on training images. Lock one policy on validation."""
from pathlib import Path
import json
import tempfile
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou
from dense_froc import froc
from dense_infer import digest
from hrsid_opt import save_atomic
from quality_features import ROOT,PIXELS
from yolo_metrics import yolo


def targets(data):
    # Use the maximum overlap with a ship as a proxy for localization quality.
    # Keep prior overlap with stronger detections as an input to identify duplicates.
    qualities=[]
    for p,g,i in zip(data['rows'],data['gt'],data['ids']):
        q=box_iou(p[i,:4]*800,g*800).amax(1) if len(g) else torch.zeros(len(i))
        qualities.append(q)
    return (torch.cat(qualities)[:,None]>=torch.linspace(.50,.95,10)).float()


class Ranker(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('mu',torch.zeros(width))
        self.register_buffer('sigma',torch.ones(width))
        self.net=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Dropout(.18),
                               nn.Linear(64,32),nn.SiLU(),nn.Linear(32,10))

    def forward(self,x):
        return self.net(((x[:,:len(self.mu)]-self.mu)/self.sigma).clamp(-5,5))


def fit(x,y,width):
    torch.manual_seed(311)
    model=Ranker(width)
    model.mu.copy_(x[:,:width].mean(0))
    model.sigma.copy_(x[:,:width].std(0).clamp_min(.001))
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.025)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,28,eta_min=.00015)
    for epoch in range(28):
        for idx in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            pred=model(x[idx])
            loss=F.binary_cross_entropy_with_logits(pred,y[idx],reduction='none')
            (loss.mean()+.50*loss[:,0].mean()).backward()
            opt.step()
        schedule.step()
    return model.eval()


def rerank(rows,ids,logits,weight,localization):
    if weight==0 or logits is None:
        return [torch.as_tensor(r).numpy() for r in rows]
    # Compress the classification logit into the detector's softer score range.
    presence=(logits[:,0]*.32-.18).sigmoid()
    quality=logits.sigmoid().mean(1)
    score=torch.lerp(presence,quality,localization)
    preds=[]
    for r,i,s in zip(rows,ids,score.split([len(i) for i in ids])):
        p=torch.as_tensor(r).clone()
        p[i,4]=torch.lerp(p[i,4],s,weight)
        preds.append(p[p[:,4].argsort(descending=True,stable=True)].numpy())
    return preds


def evaluate(val,pred):
    metric=yolo(val['gt'],pred,800)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'dense.jsonl'
        with path.open('w') as f:
            for g,p in zip(val['gt'],pred):
                if len(g)>=10:
                    print(json.dumps(dict(gt=g.tolist(),pred=p.tolist())),file=f)
        crowd=froc(path)
    return dict(yolo=metric,dense=crowd)


def utility(m):
    score=m['yolo']
    recall=sum(v['recall'] for v in m['dense']['points'].values())/4
    return score['map50']+.4*score['map50_95']+.10*recall


def eligible(ref,m):
    return (m['yolo']['map50']>=ref['yolo']['map50'] and
            m['yolo']['map50_95']>=ref['yolo']['map50_95']-.001 and
            m['dense']['points']['1']['hits']>ref['dense']['points']['1']['hits'] and
            utility(m)>utility(ref))


def run(root):
    train,val=[torch.load(root/(s+'.pt'),weights_only=True) for s in ('train','validation')]
    if len(train['names'])!=3096 or len(val['names'])!=546 or set(train['names'])&set(val['names']):
        raise ValueError('HRSID training and validation splits must be independent')
    sha=digest(PIXELS/'selection.json')
    if train['selection']!=sha or val['selection']!=sha:
        raise ValueError('Different base detector')
    x,y=train['x'],targets(train)
    print('train',x.shape,'positive',y.sum(0).tolist(),flush=True)
    ref=evaluate(val,[p.numpy() for p in val['rows']])
    old=json.loads((PIXELS/'selection.json').read_text())['winner']['validation']
    if any(abs(old[k]-ref['yolo'][k])>1e-6 for k in ('map50','map50_95')):
        raise ValueError('Unexpected baseline scores')
    print('reference',ref,flush=True)
    results=[]
    for name,width in [('geometry',9),('evidence',x.size(1))]:
        model=fit(x,y,width)
        save_atomic(model.state_dict(),root/(name+'.pt'))
        logits=model(val['x']).detach()
        for weight,localization in [(.25,0.),(.50,0.),(.25,.5),(.50,.5),(.50,1.),(.75,1.)]:
            params=dict(weight=weight,localization=localization)
            rows=rerank(val['rows'],val['ids'],logits,**params)
            m=evaluate(val,rows)
            ok=eligible(ref,m)
            print(name,weight,localization,*[round(m['yolo'][k]*100,3) for k in ('map50','map50_95')],
                  [p['hits'] for p in m['dense']['points'].values()],ok,flush=True)
            results.append(dict(model=name,params=params,metrics=m,eligible=ok,utility=utility(m)))
    winner=max([r for r in results if r['eligible']],key=lambda r:r['utility'],default=None)
    if winner:
        winner['sha']=digest(root/(winner['model']+'.pt'))
    plan=dict(selection=sha,reference=ref,results=results,winner=winner)
    (root/'plan.json').write_text(json.dumps(plan,indent=2))
    print('selected',winner)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(ROOT)
