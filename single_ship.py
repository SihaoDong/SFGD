"""Lock an HRSID single-view validation winner and evaluate or deploy it."""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import torch
from torch.utils.data import DataLoader
from dense_cache import raw_predictions
from dense_infer import digest, proposals, refine
from dense_policy import consolidate
from dense_eval import diagnostic
from dense_roi import regions, correct, adjust
from tune_roi import load_edge
from hrsid_diagnostics import fixed_confidence
from sfgd import SFGD, xyxy
from ships import Ships, collate
from yolo_metrics import yolo
from evaluate import metrics


def select(paths, dest, edge, size=None):
    if (dest/'plan.json').exists():
        raise FileExistsError('Use a new output directory to preserve the previous plan')
    options = []
    for folder in paths:
        if not (folder/'ema.pt').exists():
            raise FileNotFoundError(folder/'ema.pt')
        sha = digest(folder/'ema.pt')
        tables = list(sorted(folder.glob('val_*_1.policy.json')))
        if (folder/'edge_scores.json').exists():
            tables.append(folder/'edge_scores.json')
        for path in tables:
            table = json.loads(path.read_text())
            if size and size!=table['size']:
                continue
            if table['sha']!=sha:
                raise ValueError(f'Checkpoint changed since {path}')
            for item in table['evaluations']:
                cfg = dict(size=table['size'],batch=table['batch'],sha=sha,
                           validation=item['yolo'],coverage=item['coverage'],conf=.001)
                if cfg['validation']['images']!=546 or cfg['validation']['ships']!=1904:
                    raise ValueError('Expected the full HRSID validation split')
                if 'edge_sha' in table:
                    if not (item['strength'] or item['calibration']):
                        continue
                    if digest(edge)!=table['edge_sha'] or table['size']!=800:
                        raise ValueError('Native-pixel head or image size changed')
                    cfg.update(edge_sha=table['edge_sha'],strength=item['strength'],
                               calibration=item['calibration'],conf=.01,policy=dict(iou=.5))
                else:
                    cfg.update(policy=item['policy'])
                cfg['steps'] = 5 if cfg['policy'].get('correction') else 0
                options.append((cfg,folder))
    if not options:
        raise ValueError('No validation results found')
    plan,source = max(options,key=lambda pair:pair[0]['validation']['map50'])
    dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source/'ema.pt',dest/'ema.pt')
    if 'edge_sha' in plan:
        shutil.copyfile(edge,dest/'edge.pt')
    (dest/'plan.json').write_text(json.dumps(plan,indent=2))
    (dest/'comparison.json').write_text(json.dumps([dict(record=c,run=str(d)) for c,d in options],indent=2))
    print(plan,flush=True)


def load(root, device):
    plan = json.loads((root/'plan.json').read_text())
    if digest(root/'ema.pt')!=plan['sha']:
        raise ValueError('Unexpected detector checkpoint')
    model = SFGD(False,300)
    model.load_state_dict(torch.load(root/'ema.pt',map_location='cpu',weights_only=True))
    model.to(device,memory_format=torch.channels_last).eval()
    head = None
    if 'edge_sha' in plan:
        if plan['size']!=800 or digest(root/'edge.pt')!=plan['edge_sha']:
            raise ValueError('Unexpected native RoI checkpoint or scale')
        head = load_edge(root/'edge.pt',device)
    return model, head, plan


@torch.inference_mode()
def detect(model, head, plan, x, files):
    if x.shape[-2:]!=(plan['size'],plan['size']):
        raise ValueError('Input size differs from the validation plan')
    if plan['steps']:
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            mask,_,_,boxes,scores=model.encode(x)
            base,conf,raw=proposals(boxes,scores,True)
            refined=refine(model,mask,base,conf).cpu()
            raw=raw.cpu()
    else:
        raw=raw_predictions(model,x)
        refined=[None]*len(raw)
    result=[]
    for r,other,frame in zip(raw,refined,files):
        row=consolidate(r[r[:,4]>plan['conf']],other,**plan['policy'])
        if head is not None and len(row):
            b=row[row[:,4]>.08,:4]
            if len(b):
                cache=dict(boxes=b,images=regions(frame,b),sizes=[len(b)])
                output=correct(head,cache)[0]
                result.append(adjust(row,output,plan['strength'],plan['calibration']))
                continue
        result.append(row.numpy())
    return result


def test(root, device):
    model,head,plan=load(root,device)
    size=plan['size']
    data=Ships('HRSID','test',size)
    loader=DataLoader(data,batch_size=plan['batch'],collate_fn=collate,num_workers=3)
    names,gt,pred=[],[],[]
    torch.manual_seed(123)
    for j,(x,g,files) in enumerate(loader):
        paths=[Path('data/HRSID')/name for name in files]
        pred.extend(detect(model,head,plan,x.to(device).float()/255,paths))
        gt.extend([xyxy(t[t[:,2]>0]) for t in g])
        names.extend(files)
        if j%25==0:
            print('test',len(names),flush=True)
    if len(names)!=1962 or sum(map(len,gt))!=5922:
        raise ValueError('Unexpected HRSID test split')
    with (root/'test.jsonl').open('w') as f:
        for name,g,p in zip(names,gt,pred):
            print(json.dumps(dict(file=name,gt=g.tolist(),pred=p.tolist())),file=f)
    report=dict(size=size,steps=plan['steps'],sha=plan['sha'],conf=plan['conf'],
                yolo=yolo(gt,pred,size),coverage=diagnostic(gt,pred))
    print('YOLO',report['yolo'],flush=True)
    threshold=plan['validation']['threshold']
    report['fixed']=fixed_confidence([g.numpy() for g in gt],pred,size,threshold)
    dense=[(g.numpy(),p) for g,p in zip(gt,pred) if len(g)>=10]
    report['dense_images']=len(dense)
    dg,dp=zip(*dense)
    report['dense_fixed']=fixed_confidence(dg,dp,size,threshold)
    report['dense_yolo']=yolo(dg,dp,size)
    audit=Path('runs/HRSID_audit.json')
    if audit.exists():
        exclude=json.loads(audit.read_text())['overlap']
        tg,pp=zip(*[(g,p) for g,p,f in zip(gt,pred,names) if f not in exclude])
        report['yolo_no_train_overlap']=yolo(tg,pp,size)
    report['coco']=metrics(gt,pred,size)
    (root/'test.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


def demo(root,device,source,out,threshold=None,crowd=None):
    model,head,plan=load(root,device)
    image=cv2.imread(str(source),0)
    if image is None:
        raise FileNotFoundError(source)
    h,w=image.shape
    s=plan['size']
    x=torch.as_tensor(cv2.resize(image,(s,s)),device=device)[None,None].float()/255
    torch.manual_seed(123)
    pred=detect(model,head,plan,x,[source])[0]
    if crowd:
        from crowd_threshold import threshold_for_image
        policy=json.loads(crowd.read_text())
        if policy['initial_sha']!=plan.get('initial_sha',plan['sha']):
            raise ValueError('The threshold was calibrated on another checkpoint')
        threshold=threshold_for_image(pred[:,4],policy['selected']['rule'])
    if threshold is None:
        threshold=plan['validation']['threshold']
    canvas=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    rows=[]
    for row in pred[pred[:,4]>=threshold]:
        coords=(row[:4]*[w,h,w,h]).tolist()
        rows.append(dict(xyxy=coords,score=float(row[4])))
        l,t,r,b=map(round,coords)
        cv2.rectangle(canvas,(l,t),(r,b),(0,206,255),1)
    out.mkdir(parents=True,exist_ok=True)
    (out/'ships.json').write_text(json.dumps(rows,indent=2))
    cv2.imwrite(str(out/'ships.png'),canvas)
    print(len(rows),'ships')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--select',type=Path,nargs='+')
    action.add_argument('--test',action='store_true')
    action.add_argument('--image',type=Path)
    parser.add_argument('--run',type=Path,default=Path('runs/single'))
    parser.add_argument('--out',type=Path,default=Path('runs/demo_single'))
    parser.add_argument('--edge',type=Path,default=Path('runs/dense/edge.pt'))
    parser.add_argument('--size',type=int,help='Restrict validation selection to one input size')
    threshold_group=parser.add_mutually_exclusive_group()
    threshold_group.add_argument('--threshold',type=float)
    threshold_group.add_argument('--crowd',type=Path,help='Optional calibrated crowd.json for --image')
    args=parser.parse_args()
    if (args.crowd or args.threshold is not None) and not args.image:
        parser.error('Threshold controls are for --image only')
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if args.select:
        select(args.select,args.run,args.edge,args.size)
    elif args.test:
        test(args.run,device)
    else:
        demo(args.run,device,args.image,args.out,args.threshold,args.crowd)
