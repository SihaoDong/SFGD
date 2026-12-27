"""Evaluate the selected pixel-boundary head using fixed single-view predictions."""
import argparse
import json
from pathlib import Path
import cv2
import torch
import numpy as np
from dense_eval import diagnostic
from dense_froc import froc
from dense_infer import digest
from evaluate import metrics
from hrsid_diagnostics import load_predictions, fixed_confidence
from pixel_head import PixelHead, infer
from pixel_policy import apply
from pixel_val import sample_regions
from single_ship import load, detect
from yolo_metrics import yolo


def load_head(root, base, device):
    plan=json.loads((root/'selection.json').read_text())
    choice=plan['winner']
    path=root/choice['head']/'best.pt'
    if digest(path)!=choice['sha'] or digest(base/'ema.pt')!=plan['detector']:
        raise ValueError('Changed checkpoint')
    net=PixelHead()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(device).eval(),choice


def refine(net, frames, rows, policy):
    if len(frames)!=len(rows):
        raise ValueError('Each prediction set must have a corresponding original frame')
    x,b,ids=[],[],[]
    for frame,row in zip(frames,rows):
        if frame is None:
            raise ValueError('Missing frame')
        patch,boxes,index=sample_regions(frame,row)
        x.append(patch)
        b.append(boxes)
        ids.append(torch.from_numpy(index))
    if not any(map(len,ids)):
        return rows
    out=infer(net,dict(images=torch.cat(x),boxes=torch.cat(b),ids=ids))
    return [apply(torch.from_numpy(row),idx,delta,**policy) for row,idx,delta in zip(rows,ids,out)]


def benchmark(root,base,device):
    net,choice=load_head(root,base,device)
    ref=json.loads((base/'test.json').read_text())
    if ref['size']!=800 or ref['sha']!=digest(base/'ema.pt'):
        raise ValueError('Detector cache mismatch')
    gt,raw,names=load_predictions(base/'test.jsonl')
    assert len(names)==1962 and sum(map(len,gt))==5922
    reference=yolo(gt,raw,800)
    for k in ('map50','map50_95'):
        if abs(reference[k]-ref['yolo'][k])>1e-6:
            raise ValueError('Cached predictions disagree with the original metrics')
    pred=[]
    for j in range(0,len(names),64):
        frames=[cv2.imread(str(Path('data/HRSID')/f),0) for f in names[j:j+64]]
        if not all(f is not None and f.shape==(800,800) for f in frames):
            raise ValueError('Expected native HRSID test frames')
        pred.extend(refine(net,frames,raw[j:j+64],choice['policy']))
        if j%256==0:
            print('test',len(pred),flush=True)
    with (root/'test.jsonl').open('w') as f:
        for name,g,p in zip(names,gt,pred):
            print(json.dumps(dict(file=name,gt=g.tolist(),pred=p.tolist())),file=f)
    result=dict(head=choice['head'],size=800,sha=ref['sha'],policy=choice['policy'],
                yolo=yolo(gt,pred,800),reference=reference)
    print(result,flush=True)
    th=choice['validation']['threshold']
    result['fixed']=fixed_confidence(gt,pred,800,th)
    result['coverage']=diagnostic([torch.from_numpy(g) for g in gt],pred)
    result['froc']=froc(root/'test.jsonl')
    dense=[(g,p) for g,p in zip(gt,pred) if len(g)>=10]
    dg,dp=zip(*dense)
    result['dense_yolo']=yolo(dg,dp,800)
    result['dense_fixed']=fixed_confidence(dg,dp,800,th)
    audit=Path('runs/HRSID_audit.json')
    if audit.exists():
        exclude=json.loads(audit.read_text())['overlap']
        tg,tp=zip(*[(g,p) for g,p,name in zip(gt,pred,names) if name not in exclude])
        result['yolo_no_train_overlap']=yolo(tg,tp,800)
    result['coco']=metrics(gt,pred,800)
    (root/'test.json').write_text(json.dumps(result,indent=2))
    print(result['coco'],flush=True)


def demo(root,base,device,path,out):
    net,choice=load_head(root,base,device)
    detector,edge,plan=load(base,device)
    frame=cv2.imread(str(path),0)
    if frame is None or frame.shape!=(800,800):
        raise ValueError('This model is calibrated on 800 x 800 native frames')
    x=torch.as_tensor(frame,device=device)[None,None].float()/255
    rows=detect(detector,edge,plan,x,[path])
    pred=refine(net,[frame],rows,choice['policy'])[0]
    detections=pred[pred[:,4]>=choice['validation']['threshold']]
    records=[dict(xyxy=(r[:4]*800).tolist(),score=float(r[4])) for r in detections]
    out.mkdir(exist_ok=True,parents=True)
    (out/'ships.json').write_text(json.dumps(records,indent=2))
    canvas=cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR)
    for r in records:
        l,t,u,v=np.rint(r['xyxy']).astype(int)
        cv2.rectangle(canvas,(l,t),(u,v),(0,206,255),1)
    cv2.imwrite(str(out/'ships.png'),canvas)
    print(len(records),'ships')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('runs/contour'))
    p.add_argument('--base',type=Path,default=Path('runs/single'))
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--test',action='store_true')
    action.add_argument('--image',type=Path)
    p.add_argument('--out',type=Path,default=Path('runs/pixel_demo'))
    args=p.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    if args.test:
        benchmark(args.root,args.base,device)
    else:
        demo(args.root,args.base,device,args.image,args.out)
