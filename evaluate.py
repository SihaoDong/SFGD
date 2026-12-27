"""COCO AP evaluation with P/R at 0.5 and a separately labelled best-F1 point."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ships import Ships,collate
from sfgd import SFGD,xyxy
from yolo_metrics import yolo


def metrics(targets,predictions,size):
    gt = COCO()
    gt.dataset = dict(info={},images=[],annotations=[],categories=[dict(id=1,name='ship')])
    output = []
    for i,(target,det) in enumerate(zip(targets,predictions)):
        gt.dataset['images'].append(dict(id=i,width=size,height=size))
        for arr,is_gt in [(target,True),(det,False)]:
            for row in arr:
                l,t,r,b = [float(v)*size for v in row[:4]]
                item = dict(image_id=i,category_id=1,bbox=[l,t,r-l,b-t])
                if is_gt:
                    annotations = gt.dataset['annotations']
                    annotations.append(dict(**item,id=len(annotations)+1,area=(r-l)*(b-t),iscrowd=0))
                else:
                    output.append(dict(**item,score=float(row[4])))
    if not output:
        return dict(ap50=0.,ap=0.,precision=0.,recall=0.)
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        ev = COCOeval(gt,gt.loadRes(output),'bbox')
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    entries = [e for e in ev.evalImgs[:len(targets)] if e is not None]
    scores = np.concatenate([e['dtScores'] for e in entries])
    correct = np.concatenate([e['dtMatches'][0]>0 for e in entries])
    order = np.argsort(-scores,kind='stable')
    scores = scores[order]
    tp = np.cumsum(correct[order])
    total = len(gt.anns)
    p = tp/np.arange(1,len(tp)+1)
    r = tp/total
    f1 = 2*p*r/(p+r+1e-10)
    i = np.argmax(f1*(np.r_[np.diff(scores),1]!=0))
    k = int((scores>=.5).sum())
    return dict(images=len(targets),ships=total,ap50=ev.stats[1],ap=ev.stats[0],
                precision=float(p[k-1]) if k else 0.,recall=float(r[k-1]) if k else 0.,
                best_f1=dict(threshold=float(scores[i]),p=float(p[i]),r=float(r[i]),f1=float(f1[i])))


@torch.no_grad()
def evaluate(model,dataset,batch=12,steps=5,denoiser=None,save=None,tta=False,nms_iou=.5):
    model.eval()
    device = next(model.parameters()).device
    data = DataLoader(dataset,batch_size=batch,num_workers=3,collate_fn=collate)
    targets,predictions,names = [],[],[]
    with torch.random.fork_rng(devices=[0] if device.type=='cuda' else []):
        torch.manual_seed(123)
        for x,gt,files in data:
            x = x.to(device).float()/255
            names.extend(files)
            if denoiser is not None:
                with torch.random.fork_rng(devices=[0] if x.is_cuda else []):
                    x = denoiser.sample(x)
            variants = [x,x.flip(3)] if tta else [x]
            boxes,scores = [],[]
            for k,img in enumerate(variants):
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
                    b,s = model.sample(img,steps)
                if k:
                    b[:,:,[0,2]] = 1-b[:,:,[2,0]]
                boxes.append(b)
                scores.append(s)
            for g,b,s in zip(gt,torch.cat(boxes,1),torch.cat(scores,1)):
                targets.append(xyxy(g[g[:,2]>0]).numpy())
                keep = nms(b,s,nms_iou)[:300]
                keep = keep[s[keep]>.001]
                predictions.append(torch.cat([b[keep],s[keep,None]],-1).cpu().numpy())
    result = dict(yolo=yolo(targets,predictions,dataset.size),coco=metrics(targets,predictions,dataset.size),
                  nms_iou=nms_iou,conf=.001,steps=steps,size=dataset.size,flip=tta,sgid=denoiser is not None)
    if save:
        audit = Path('runs')/f'{dataset.name}_audit.json'
        if audit.exists():
            excluded = json.loads(audit.read_text())['overlap']
            if excluded:
                tg,pr = zip(*[(g,b) for f,g,b in zip(names,targets,predictions) if f not in excluded])
                result['yolo_no_train_overlap'] = yolo(tg,pr,dataset.size)
    if save:
        save.with_suffix('.json').write_text(json.dumps(result,indent=2))
        save.with_suffix('.jsonl').write_text(''.join(json.dumps(dict(file=f,gt=g.tolist(),pred=b.tolist()))+'\n'
                                              for f,g,b in zip(names,targets,predictions)))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=Path('runs/ssdd'))
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--steps',type=int,default=5)
    p.add_argument('--sgid',type=Path)
    p.add_argument('--tta',action='store_true')
    p.add_argument('--size',type=int)
    p.add_argument('--nms',type=float,default=.5)
    args = p.parse_args()
    cfg = json.loads((args.run/'config.json').read_text())
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    def load(net,path):
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return net.to(device,memory_format=torch.channels_last).eval()
    model = load(SFGD(False,cfg['proposals']),args.run/'ema.pt')
    if args.sgid:
        from sgid import SGID
    denoiser = load(SGID(),args.sgid) if args.sgid else None
    data = Ships(cfg['dataset'],'test',args.size or cfg['size'])
    name = f'test_{args.steps}step'+('_sgid' if args.sgid else '')+('_flip' if args.tta else '')
    if args.size:
        name += f'_{args.size}'
    if args.nms!=.5:
        name += f'_nms{int(100*args.nms)}'
    print(evaluate(model,data,args.batch,args.steps,denoiser,args.run/name,args.tta,args.nms))


if __name__=='__main__':
    main()
