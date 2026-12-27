"""Reconstruct the locked single-view detector validation results for a paired comparison."""
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from torchvision.ops import nms
from dense_roi import prepare, correct, adjust
from dense_infer import digest
from tune_roi import load_edge
from pixel_data import crop, SIDE, MAX_SIDE
from hrsid_opt import save_atomic
from yolo_metrics import yolo


def sample_regions(frame, row):
    b=row[:,:4]*800
    wh=b[:,2:]-b[:,:2]
    idx=np.where((wh.max(1)<=MAX_SIDE)&(wh.min(1)>=3)&(row[:,4]>.10))[0]
    patch,offset=crop(frame,b[idx],SIDE)
    boxes=b[idx]-np.tile(offset,2)
    return torch.from_numpy(patch), torch.tensor(boxes,dtype=torch.float32), idx


def validation(path,root,folder):
    plan=json.loads((folder/'plan.json').read_text())
    if (plan['size']!=800 or plan['steps'] or 'edge_sha' not in plan or
            digest(folder/'edge.pt')!=plan['edge_sha'] or digest(folder/'ema.pt')!=plan['sha']):
        raise ValueError('Expected the locked native 800 px RoI plan and checkpoints')
    if path is None:
        records=json.loads((folder/'comparison.json').read_text())
        source=next(Path(r['run']) for r in records if r['record']==plan)
        path=source/'val_800_1.pt'
    raw=torch.load(path,weights_only=True)
    assert raw['sha']==plan['sha'] and raw['size']==800
    cache=prepare(raw)
    corrections=correct(load_edge(folder/'edge.pt','cpu'),cache)
    rows=[adjust(p,t,plan['strength'],plan['calibration']) for p,t in zip(cache['preds'],corrections)]
    score=yolo(cache['gt'],rows,800)
    print('reference',score,flush=True)
    if any(abs(score[k]-plan['validation'][k])>=.0001 for k in ('map50','map50_95')):
        raise ValueError('Validation metrics do not match the locked detector')
    allx,allb,ids=[],[],[]
    for name,row in zip(raw['names'],rows):
        frame=cv2.imread(str(Path('data/HRSID')/name),0)
        patch,b,idx=sample_regions(frame,row)
        allx.append(patch)
        allb.append(b)
        ids.append(torch.as_tensor(idx))
    print('val',len(rows),sum(len(i) for i in ids),flush=True)
    save_atomic(dict(images=torch.cat(allx),boxes=torch.cat(allb),ids=ids,
                     gt=raw['gt'],names=raw['names'],rows=[torch.from_numpy(x) for x in rows],
                     sha=plan['sha']),root/'val.pt')


def update(row,idx,delta,weight,confidence=None):
    pred=row.clone()
    if len(idx):
        pred[idx,:4]=(pred[idx,:4]+delta*weight/800).clamp(0,1)
        if confidence is not None:
            pred[idx,4]=(pred[idx,4].logit(1e-5)+confidence).sigmoid()
    keep=nms(pred[:,:4],pred[:,4],.5)
    return pred[keep].numpy()


if __name__=='__main__':
    torch.set_num_threads(2)
    validation(None,Path('runs/contour'),Path('runs/single'))
