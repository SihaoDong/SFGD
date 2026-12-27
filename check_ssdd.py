"""Test the HRSID proposal consolidation rule on the existing SSDD model as-is."""
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from dense_infer import load_model, digest
from dense_cache import raw_predictions
from dense_policy import consolidate
from sfgd import xyxy
from ships import Ships,collate
from yolo_metrics import yolo
from evaluate import metrics

if __name__=='__main__':
    torch.set_num_threads(1)
    root=Path('runs/ssdd')
    cfg=json.loads((root/'config.json').read_text())
    size=cfg['size']
    net=load_model(root/'ema.pt')
    data=Ships('SSDD','test',size)
    gt,pred,names=[],[],[]
    for x,y,files in DataLoader(data,batch_size=12,num_workers=2,collate_fn=collate):
        raw=raw_predictions(net,x.cuda().float()/255)
        pred.extend([consolidate(r,iou=.5).numpy() for r in raw])
        gt.extend([xyxy(g[g[:,2]>0]).numpy() for g in y])
        names.extend(files)
    report=dict(size=size,steps=0,sha=digest(root/'ema.pt'),nms=.5,conf=.001,
                yolo=yolo(gt,pred,size),coco=metrics(gt,pred,size))
    audit=Path('runs/SSDD_audit.json')
    if audit.exists():
        exclude=json.loads(audit.read_text())['overlap']
        g,p=zip(*[(g,p) for g,p,f in zip(gt,pred,names) if f not in exclude])
        report['yolo_no_train_overlap']=yolo(g,p,size)
    (root/'consolidation.json').write_text(json.dumps(report,indent=2))
    print(report)
