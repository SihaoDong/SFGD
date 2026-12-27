"""Count distinct ships detected at each model's validation confidence threshold."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from yolo_metrics import box_iou


def matched_truth(g,p,threshold,size):
    # Mirror Ultralytics 8.2.50's non-SciPy IoU matching and keep the GT indices.
    pred = p[p[:,4]>=threshold]
    iou = box_iou(torch.from_numpy(g)*size,torch.from_numpy(pred[:,:4])*size).numpy()
    matches = np.argwhere(iou>=.5)
    if len(matches)>1:
        matches=matches[iou[matches[:,0],matches[:,1]].argsort()[::-1]]
        matches=matches[np.unique(matches[:,1],return_index=True)[1]]
        matches=matches[np.unique(matches[:,0],return_index=True)[1]]
    mask=np.zeros(len(g),dtype=bool)
    mask[matches[:,0]]=True
    return mask,len(pred)-len(matches)


def summarize(root,reference=False):
    if reference:
        threshold=json.loads((root/'selection.json').read_text())['scores']['0.7']['threshold']
        size=640
        filename='final_0_7.jsonl'
    else:
        plan=json.loads((root/'plan.json').read_text())
        threshold=plan['validation']['threshold']
        size=plan['size']
        filename='test.jsonl'
    labels=['all','small','dense','dense_small','dense_other','sparse_small']
    out={k:np.zeros(2,dtype=int) for k in labels}
    fp=0
    with (root/filename).open() as stream:
        for line in stream:
            row=json.loads(line)
            g=np.array(row['gt'],dtype='f').reshape(-1,4)
            p=np.array(row['pred'],dtype='f').reshape(-1,5)
            correct,extra=matched_truth(g,p,threshold,size)
            fp+=extra
            small=np.sqrt((g[:,2:]-g[:,:2]).prod(1))*800<32
            dense=np.full(len(g),len(g)>=10)
            for key,mask in zip(labels,[np.ones_like(small),small,dense,dense&small,
                                        dense&~small,~dense&small]):
                out[key] += [np.sum(mask&correct),mask.sum()]
    counts={k:dict(hits=int(n),total=int(m),recall=float(n/max(1,m))) for k,(n,m) in out.items()}
    counts.update(threshold=threshold,fp=int(fp))
    if not reference:
        stats=json.loads((root/'test.json').read_text())
        if counts['all']['hits']!=stats['fixed']['tp'] or fp!=stats['fixed']['fp']:
            raise ValueError('The one-to-one counts differ from Ultralytics')
    print(root,counts,flush=True)
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--reference',type=Path,default=Path('runs/hrsid_opt'))
    args=p.parse_args()
    torch.set_num_threads(1)
    result={str(args.reference):summarize(args.reference,True)}
    for run in args.runs:
        result[str(run)]=summarize(run)
    (args.runs[0]/'recall.json').write_text(json.dumps(result,indent=2))
