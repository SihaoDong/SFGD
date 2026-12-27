"""Optional deployment threshold calibrated on validation. AP predictions are unchanged."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from crowd_recall import matched_truth
from dense_roi import prepare, correct, adjust
from tune_roi import load_edge
from dense_infer import digest


def threshold_for_image(scores, rule):
    crowded=int((scores>=rule['base']).sum())>=rule['minimum']
    return rule['crowd'] if crowded else rule['base']


def measure(gt,pred,rule):
    tp=fp=total=hits=ships=active=0
    for g,p in zip(gt,pred):
        threshold=threshold_for_image(p[:,4],rule)
        active+=int(threshold!=rule['base'])
        mask,extra=matched_truth(g,p,threshold,800)
        tp+=int(mask.sum())
        fp+=extra
        total+=len(g)
        if len(g)>=10:
            small=np.sqrt((g[:,2:]-g[:,:2]).prod(1))*800<32
            hits+=int((mask&small).sum())
            ships+=int(small.sum())
    return dict(tp=tp,fp=fp,fn=total-tp,p=tp/max(1,tp+fp),r=tp/total,f1=2*tp/(total+tp+fp),
                dense_small_hits=hits,dense_small_count=ships,dense_small_recall=hits/ships,active=active)


def tune(root, cache):
    plan=json.loads((root/'plan.json').read_text())
    if plan.get('refit') or 'edge_sha' not in plan or plan['size']!=800:
        raise ValueError('Expected the validation-selected native RoI model')
    raw=torch.load(cache,weights_only=True)
    if raw['sha']!=plan['sha'] or digest(root/'edge.pt')!=plan['edge_sha']:
        raise ValueError('Validation checkpoint mismatch')
    data=prepare(raw)
    outputs=correct(load_edge(root/'edge.pt','cpu'),data)
    pred=[adjust(p,t,plan['strength'],plan['calibration']) for p,t in zip(data['preds'],outputs)]
    gt=[g.numpy() for g in data['gt']]
    default=plan['validation']['threshold']
    rule=dict(minimum=6,base=default,crowd=default)
    original=measure(gt,pred,rule)
    rows=[]
    for cut in [default,.44,.42,.40,.38,.36,.34,.32,.30,.28,.26,.24,.22,.20,.18,.16,.14,.12,.10]:
        if cut>default:
            continue
        cfg=dict(rule,crowd=cut)
        report=measure(gt,pred,cfg)
        rows.append(dict(rule=cfg,validation=report))
    feasible=[x for x in rows if x['validation']['p']>=.92 and x['validation']['f1']>=original['f1']-.005]
    chosen=max(feasible or rows[:1],key=lambda x:(x['validation']['dense_small_hits'],x['validation']['f1']))
    policy=dict(initial_sha=plan['sha'],original=original,selected=chosen,grid=rows)
    (root/'crowd.json').write_text(json.dumps(policy,indent=2))
    print('validation',original,chosen,flush=True)


def evaluate(root,policy_file):
    from hrsid_diagnostics import load_predictions
    plan=json.loads((root/'plan.json').read_text())
    policy=json.loads(policy_file.read_text())
    if plan.get('initial_sha',plan['sha'])!=policy['initial_sha']:
        raise ValueError('The calibration was learned on another model')
    gt,pred,_=load_predictions(root/'test.jsonl')
    rule=policy['selected']['rule']
    result=dict(rule=rule,default=measure(gt,pred,dict(rule,crowd=rule['base'])),crowd=measure(gt,pred,rule))
    (root/'crowd_test.json').write_text(json.dumps(result,indent=2))
    print('test',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=Path('runs/single'))
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--validation',type=Path)
    action.add_argument('--evaluate',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.validation:
        tune(args.run,args.validation)
    else:
        evaluate(args.run,args.evaluate)
