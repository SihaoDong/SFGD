"""Evaluate single-class predictions using Ultralytics 8.2.50's own validator."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

local = Path(__file__).resolve().parent/'third_party/ultra-src'
if local.exists():
    sys.path.insert(0,str(local))
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class,box_iou,smooth


def yolo(targets,predictions,size,*,by_iou=False):
    validator = SimpleNamespace(iouv=torch.linspace(.5,.95,10))
    tp,conf = [],[]
    for g,b in zip(targets,predictions):
        p = torch.as_tensor(b,dtype=torch.float32)
        gt = torch.as_tensor(g,dtype=torch.float32)
        iou = box_iou(gt*size,p[:,:4]*size)
        hits = BaseValidator.match_predictions(validator,torch.zeros(len(p)),torch.zeros(len(g)),iou)
        tp.append(hits.numpy())
        conf.append(p[:,4].numpy())
    conf = np.concatenate(conf)
    ng = sum(map(len,targets))
    if not ng or not len(conf):
        result=dict(images=len(targets),ships=ng,map50=0.,map50_95=0.,p=0.,r=0.,f1=0.,threshold=0.)
        if by_iou:
            result['ap_by_iou']={f'{t:.2f}':0. for t in validator.iouv}
        return result
    _,_,p,r,f1,ap,_,_,_,curve,x,_ = ap_per_class(
        np.concatenate(tp),conf,np.zeros(len(conf)),np.zeros(ng),names={0:'ship'})
    i = smooth(curve.mean(0),.1).argmax()
    result=dict(images=len(targets),ships=ng,map50=float(ap[0,0]),map50_95=float(ap.mean()),
                p=float(p[0]),r=float(r[0]),f1=float(f1[0]),threshold=float(x[i]))
    if by_iou:
        result['ap_by_iou']={f'{t:.2f}':float(v) for t,v in zip(validator.iouv,ap[0])}
    return result
