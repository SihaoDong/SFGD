"""Rank hard positives above nearby false alarms in score space, with a frozen detector."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F

from dense_infer import digest
from hrsid_opt import save_atomic
from quality_features import ROOT,PIXELS
from quality_rank import Ranker,targets,eligible,evaluate,utility

PAIR=ROOT/'pair'


def sample_pairs(data,x,y,n,quality):
    # Decide the positive and negative groups only from training targets.
    dense=torch.cat([torch.full((len(i),),len(g)>=10) for i,g in zip(data['ids'],data['gt'])])
    s=x[:,0].sigmoid()
    left,right=[],[]
    for threshold in ([0,4,6,8] if quality else [0]):
        hit=y[:,threshold].bool()
        # Give training candidates from dense scenes extra weight.
        positives=.45+.55*dense.float()
        negatives=.60+.40*dense.float()
        focus=(s-.40).abs() if threshold==0 else (s-.70).abs()
        prob=(positives*hit*torch.exp(-4*focus))
        pos=torch.multinomial(prob,n//(4 if quality else 1),replacement=True)
        # Sample several false detections then choose the closest by detector score.
        pool=torch.multinomial(negatives*(~hit)*s.clamp_min(.1),len(pos)*10,replacement=True).view(-1,10)
        distance=(s[pool]-s[pos,None]).abs()
        neg=pool.gather(1,distance.argmin(1)[:,None])[:,0]
        left.append(pos)
        right.append(neg)
    return torch.cat(left),torch.cat(right)


def fit_pairs(data,y,quality):
    x=data['x']
    torch.manual_seed(711)
    model=Ranker(x.shape[1])
    model.mu.copy_(x.mean(0))
    model.sigma.copy_(x.std(0).clamp_min(.001))
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.025)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,18,eta_min=.0002)
    for epoch in range(18):
        pos,neg=sample_pairs(data,x,y,16384,quality)
        for idx in torch.randperm(len(pos)).split(512):
            points=torch.cat([pos[idx],neg[idx]])
            z=model(x[points])
            delta=z[:,0]
            a,b=(x[points,0]+delta).chunk(2)
            rank=F.softplus(-(a-b)).mean()
            aux=F.binary_cross_entropy_with_logits(z[:,1:],y[points,1:])
            loss=rank+.12*delta.square().mean()+.3*aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    return model.eval()


def paired_scores(rows,ids,logits,step):
    if logits is None:
        return [torch.as_tensor(r).numpy() for r in rows]
    shift=logits[:,0].clamp(-1.5,1.5)*step
    pred=[]
    for r,i,d in zip(rows,ids,shift.split([len(i) for i in ids])):
        p=torch.as_tensor(r).clone()
        p[i,4]=(p[i,4].logit(1e-6)+d).sigmoid()
        pred.append(p[p[:,4].argsort(descending=True,stable=True)].numpy())
    return pred


def run():
    PAIR.mkdir(parents=True,exist_ok=True)
    train,val=[torch.load(ROOT/(s+'.pt'),weights_only=True) for s in ('train','validation')]
    old=json.loads((ROOT/'plan.json').read_text())
    if train['selection']!=val['selection'] or train['selection']!=old['selection'] or old['selection']!=digest(PIXELS/'selection.json'):
        raise ValueError('Different detector plan')
    if len(train['names'])!=3096 or len(val['names'])!=546 or set(train['names'])&set(val['names']):
        raise ValueError('Invalid training and validation sets')
    ref=old['reference']
    results=[]
    y=targets(train)
    for model_name in ('presence','overlap'):
        net=fit_pairs(train,y,model_name=='overlap')
        save_atomic(net.state_dict(),PAIR/(model_name+'.pt'))
        logits=net(val['x']).detach()
        for step in (.12,.25,.50,.80):
            params=dict(step=step)
            pred=paired_scores(val['rows'],val['ids'],logits,**params)
            m=evaluate(val,pred)
            ok=eligible(ref,m)
            print(model_name,step,*[round(m['yolo'][k]*100,3) for k in ('map50','map50_95')],
                  [p['hits'] for p in m['dense']['points'].values()],ok,flush=True)
            results.append(dict(model=model_name,method='pairs',params=params,metrics=m,eligible=ok,utility=utility(m)))
    winner=max([r for r in results if r['eligible']],key=lambda r:r['utility'],default=None)
    if winner:
        winner['sha']=digest(PAIR/(winner['model']+'.pt'))
    plan=dict(selection=old['selection'],reference=ref,results=results,winner=winner)
    (PAIR/'plan.json').write_text(json.dumps(plan,indent=2))
    print('selected',winner)


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
