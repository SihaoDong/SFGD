"""Evaluate a validation-locked quality ranker or detect ships in a single native frame."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch

from dense_eval import diagnostic
from dense_froc import froc
from dense_infer import digest
from evaluate import metrics
from hrsid_diagnostics import load_predictions,fixed_confidence
from pixel_test import load_head,refine
from quality_features import ROOT,PIXELS,BASE,extract,features,eligible_indices
from instance_head import InstanceHead,infer
from instance_data import prepare_frames
from instance_rank import instance_scores
from quality_rank import Ranker,rerank
from pair_rank import paired_scores
from single_ship import load,detect
from yolo_metrics import yolo


def score_rows(model,choice,x,ids,rows):
    fn=paired_scores if choice.get('method')=='pairs' else rerank
    return fn(rows,ids,None if x is None else model(x),**choice['params'])


def verify_instances(model,choice,frames,rows):
    ids=[eligible_indices(r) for r in rows]
    inputs=prepare_frames(frames,rows,ids)
    logits=None if inputs is None else infer(model,inputs)
    return instance_scores(rows,ids,logits,**choice['params'])


def load_ranker(root,pixels):
    plan=json.loads((root/'plan.json').read_text())
    choice=plan['winner']
    if choice is None or not choice['eligible']:
        raise ValueError('No ranker passed validation')
    path=root/(choice['model']+'.pt')
    if plan['selection']!=digest(pixels/'selection.json') or digest(path)!=choice['sha']:
        raise ValueError('Changed ranking or boundary checkpoints')
    weights=torch.load(path,map_location='cpu',weights_only=True)
    model=InstanceHead() if choice.get('method')=='instance' else Ranker(len(weights['mu']))
    model.load_state_dict(weights)
    return model.eval(),choice


@torch.inference_mode()
def benchmark(root,pixels,base,device):
    model,choice=load_ranker(root,pixels)
    net,boundary=load_head(pixels,base,device)
    prev=json.loads((pixels/'test.json').read_text())
    if prev['sha']!=digest(base/'ema.pt') or prev['policy']!=boundary['policy'] or prev['head']!=boundary['head']:
        raise ValueError('Wrong input predictions')
    gt,rows,names=load_predictions(pixels/'test.jsonl')
    if len(names)!=1962 or sum(map(len,gt))!=5922:
        raise ValueError('Expected the whole HRSID test split')
    reference=yolo(gt,rows,800)
    if any(abs(reference[k]-prev['yolo'][k])>1e-6 for k in ('map50','map50_95')):
        raise ValueError('Changed predictions')
    if choice.get('method')=='instance':
        pred=[]
        model.to(device)
        for j in range(0,len(rows),48):
            frames=[cv2.imread(str(Path('data/HRSID')/name),0) for name in names[j:j+48]]
            pred.extend(verify_instances(model,choice,frames,rows[j:j+48]))
            if j%480==0:
                print('test',len(pred),flush=True)
    else:
        x,ids=features(net,rows,names)
        pred=score_rows(model,choice,x,ids,rows)
    with (root/'test.jsonl').open('w') as stream:
        for name,g,p in zip(names,gt,pred):
            print(json.dumps(dict(file=name,gt=g.tolist(),pred=p.tolist())),file=stream)
    th=choice['metrics']['yolo']['threshold']
    result=dict(rank=choice['sha'],size=800,detector=prev['sha'],reference=reference,
                yolo=yolo(gt,pred,800,by_iou=True),fixed=fixed_confidence(gt,pred,800,th))
    print(result,flush=True)
    result['coverage']=diagnostic([torch.from_numpy(g) for g in gt],pred)
    result['froc']=froc(root/'test.jsonl')
    dg,dp=zip(*[(g,p) for g,p in zip(gt,pred) if len(g)>=10])
    result['dense_yolo']=yolo(dg,dp,800)
    result['dense_fixed']=fixed_confidence(dg,dp,800,th)
    print('dense',result['froc'],result['dense_yolo'],flush=True)
    audit=Path('runs/HRSID_audit.json')
    if audit.exists():
        exclude=json.loads(audit.read_text())['overlap']
        tg,tp=zip(*[(g,p) for g,p,name in zip(gt,pred,names) if name not in exclude])
        result['yolo_no_train_overlap']=yolo(tg,tp,800)
    result['coco']=metrics(gt,pred,800)
    (root/'test.json').write_text(json.dumps(result,indent=2))
    print('COCO',result['coco'],flush=True)


@torch.inference_mode()
def demo(root,pixels,base,device,path,out):
    model,choice=load_ranker(root,pixels)
    net,boundary=load_head(pixels,base,device)
    detector,edge,plan=load(base,device)
    frame=cv2.imread(str(path),0)
    if frame is None or frame.shape!=(800,800):
        raise ValueError('Expected a native 800 x 800 frame')
    x=torch.as_tensor(frame,device=device)[None,None].float()/255
    rows=detect(detector,edge,plan,x,[path])
    rows=refine(net,[frame],rows,boundary['policy'])
    if choice.get('method')=='instance':
        pred=verify_instances(model.to(device),choice,[frame],rows)[0]
    else:
        x,ids=extract(net,[frame],rows)
        pred=score_rows(model,choice,x,ids,rows)[0]
    kept=pred[pred[:,4]>=choice['metrics']['yolo']['threshold']]
    records=[dict(xyxy=(r[:4]*800).tolist(),score=float(r[4])) for r in kept]
    out.mkdir(exist_ok=True,parents=True)
    canvas=cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR)
    for r in records:
        l,t,u,v=np.rint(r['xyxy']).astype(int)
        cv2.rectangle(canvas,(l,t),(u,v),(0,206,255),1)
    (out/'ships.json').write_text(json.dumps(records,indent=2))
    cv2.imwrite(str(out/'ships.png'),canvas)
    print(len(records),'ships')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--pixels',type=Path,default=PIXELS)
    parser.add_argument('--base',type=Path,default=BASE)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--test',action='store_true')
    action.add_argument('--image',type=Path)
    parser.add_argument('--out',type=Path,default=Path('runs/quality_demo'))
    args=parser.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    if args.test:
        benchmark(args.root,args.pixels,args.base,device)
    else:
        demo(args.root,args.pixels,args.base,device,args.image,args.out)
