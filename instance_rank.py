"""Select the local verifier on validation, then mix its scores with detector confidence."""
import json
import torch
from torch.nn import functional as F
from quality_features import ROOT,PIXELS
from instance_data import DEST
from dense_infer import digest
from quality_rank import targets,eligible,evaluate,utility
from pair_rank import paired_scores


def instance_scores(rows,ids,logits,step,localization):
    if logits is None:
        return paired_scores(rows,ids,None,step)
    # Keep a bounded shift so the local verifier cannot dominate the detector.
    shift=(logits[:,0]+localization*logits[:,1:].mean(1))/(1+localization)
    return paired_scores(rows,ids,shift[:,None]*.33,step)


def run():
    ref_plan=json.loads((ROOT/'plan.json').read_text())
    ref=ref_plan['reference']
    val=torch.load(ROOT/'validation.pt',weights_only=True)
    crops=torch.load(DEST/'validation.pt',weights_only=True)
    if (val['names']!=crops['names'] or len(val['names'])!=546 or
        val['selection']!=ref_plan['selection'] or val['selection']!=digest(PIXELS/'selection.json')):
        raise ValueError('Unexpected validation data')
    target=targets(val)[:,[0,3,6]]
    loss={}
    for e in (4,8,12,16):
        logits=torch.load(DEST/f'val{e}.pt',weights_only=True)
        loss[e]=float(F.binary_cross_entropy_with_logits(logits,target))
    epoch=min(loss,key=loss.get)
    print('validation BCE',loss,'epoch',epoch,flush=True)
    logits=torch.load(DEST/f'val{epoch}.pt',weights_only=True)
    results=[]
    for w in (.12,.25,.5):
        for loc in (0.,1.):
            params=dict(step=w,localization=loc)
            rows=instance_scores(val['rows'],val['ids'],logits,**params)
            m=evaluate(val,rows)
            ok=eligible(ref,m)
            print(epoch,w,loc,*[round(m['yolo'][k]*100,3) for k in ('map50','map50_95')],
                  [p['hits'] for p in m['dense']['points'].values()],ok,flush=True)
            results.append(dict(model=f'e{epoch}',method='instance',params=params,metrics=m,
                                eligible=ok,utility=utility(m)))
    winner=max([r for r in results if r['eligible']],key=lambda r:r['utility'],default=None)
    if winner:
        winner['sha']=digest(DEST/(winner['model']+'.pt'))
    plan=dict(selection=val['selection'],reference=ref,epoch_losses=loss,results=results,winner=winner)
    (DEST/'plan.json').write_text(json.dumps(plan,indent=2))
    print('selected',winner)


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
