"""Compare native-pixel localization and score correction on validation data."""
import argparse
import json
from pathlib import Path

import torch
from dense_roi import EdgeHead, correct, adjust, prepare
from dense_eval import diagnostic
from dense_infer import digest
from yolo_metrics import yolo


def load_edge(path,device):
    net = EdgeHead()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(device).eval()


def tune(data, edge):
    if data['size']!=800:
        raise ValueError('This head is restricted to native 800-pixel images')
    if 'raw' in data:
        data = prepare(data)
    net = load_edge(edge,'cuda')
    corrections = correct(net,data)
    result = []
    for strength, classifier in [(0.,0.),(.5,0.),(1.,0.),(.7,.1),(.5,.2),(.25,.15),(0.,.15)]:
        pred = [adjust(p,t,strength,classifier) for p,t in zip(data['preds'],corrections)]
        score = yolo(data['gt'],pred,800)
        cov = diagnostic(data['gt'],pred)
        print(strength,classifier,*[round(score[k]*100,3) for k in ('map50','map50_95','p','r')],cov['dense'][0],flush=True)
        result.append(dict(strength=strength,calibration=classifier,yolo=score,coverage=cov))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--edge',type=Path,default=Path('runs/dense/edge.pt'))
    parser.add_argument('--root',type=Path,default=Path('runs/dense'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    path=args.root/'val_800_1.pt'
    data=torch.load(path,map_location='cpu',weights_only=True)
    cache=args.root/'roi_validation.pt'
    src=data
    if cache.exists():
        saved=torch.load(cache,map_location='cpu',weights_only=True)
        if saved['sha']==data['sha'] and saved['names']==data['names']:
            src=dict(saved,size=800)
    result=dict(sha=data['sha'],size=800,edge_sha=digest(args.edge),batch=data['batch'],
                evaluations=tune(src,args.edge))
    (args.root/'edge_scores.json').write_text(json.dumps(result,indent=2))
