"""Paired IoU diagnostics and distinct-ship counts for the native-boundary experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from crowd_recall import matched_truth
from dense_froc import froc
from hrsid_diagnostics import load_predictions
from yolo_metrics import yolo


def compare(base,root):
    result={}
    ref_names=ref_gt=None
    for run in (base,root):
        report=json.loads((run/'test.json').read_text())
        th=report['fixed']['threshold']
        gt,pred,names=load_predictions(run/'test.jsonl')
        if ref_names is None:
            ref_names,ref_gt=names,gt
        elif names!=ref_names or any(not np.array_equal(a,b) for a,b in zip(gt,ref_gt)):
            raise ValueError('Mismatched images or annotations')
        metrics=yolo(gt,pred,800,by_iou=True)
        if any(abs(metrics[k]-report['yolo'][k])>1e-6 for k in ('map50','map50_95')):
            raise ValueError('Test metrics changed since evaluation')
        matched=[]
        dense=[]
        small=[]
        fp=0
        for g,p in zip(gt,pred):
            found,extra=matched_truth(g,p,th,800)
            fp+=extra
            matched.append(found)
            dense.append(np.full(len(g),len(g)>=10))
            small.append(np.sqrt((g[:,2:]-g[:,:2]).prod(1))*800<32)
        hits,d,s=map(np.concatenate,(matched,dense,small))
        if hits.sum()!=report['fixed']['tp'] or fp!=report['fixed']['fp']:
            raise ValueError('One-to-one counts disagree with Ultralytics')
        counts={}
        for label,mask in [('all',np.ones_like(d)),('small',s),('dense',d),('dense_small',d&s)]:
            counts[label]=dict(hits=int(hits[mask].sum()),total=int(mask.sum()),recall=float(hits[mask].mean()))
        if run==base:
            initial=hits
        else:
            result['dense_small_change']=dict(gained=int((hits&~initial&d&s).sum()),
                                               lost=int((initial&~hits&d&s).sum()))
        result[str(run)]=dict(threshold=th,fp=fp,counts=counts,ap=metrics['ap_by_iou'],froc=froc(run/'test.jsonl'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=Path('runs/single'))
    p.add_argument('--root',type=Path,default=Path('runs/contour'))
    args=p.parse_args()
    torch.set_num_threads(1)
    result=compare(args.base,args.root)
    (args.root/'comparison.json').write_text(json.dumps(result,indent=2))
    print(result)
