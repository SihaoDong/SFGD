"""Construct training proposals with the earlier detector and the locked local heads."""
from pathlib import Path
import json
import cv2
import torch

from dense_infer import digest
from dense_roi import prepare,correct,adjust
from hrsid_opt import save_atomic
from pixel_test import load_head,refine
from ships import records
from tune_roi import load_edge


def training_rows(folder,base,pixels,root,device):
    data=torch.load(folder/'train.pt',weights_only=True)
    if data['sha']!=digest(folder/'ema.pt') or data['size']!=800:
        raise ValueError('Expected native training proposals from the earlier checkpoint')
    if data['names']!=[p.name for p,_ in records('HRSID','train')]:
        raise ValueError('Incorrect training partition')
    plan=json.loads((base/'plan.json').read_text())
    if digest(base/'edge.pt')!=plan['edge_sha']:
        raise ValueError('Changed local head')
    head,choice=load_head(pixels,base,device)
    cache=prepare(data)
    print('train regions',len(cache['images']),flush=True)
    corr=correct(load_edge(base/'edge.pt',device),cache)
    unrefined=[adjust(p,t,plan['strength'],plan['calibration']) for p,t in zip(cache['preds'],corr)]
    rows=[]
    for j in range(0,len(unrefined),48):
        frames=[cv2.imread(str(Path('data/HRSID')/name),0) for name in data['names'][j:j+48]]
        batch=refine(head,frames,unrefined[j:j+48],choice['policy'])
        rows.extend(torch.from_numpy(r) for r in batch)
        if j%480==0:
            print('processed',len(rows),flush=True)
    payload=dict(rows=rows,gt=data['gt'],names=data['names'],sha=data['sha'],
                 selection=digest(pixels/'selection.json'),edge=plan['edge_sha'])
    root.mkdir(parents=True,exist_ok=True)
    save_atomic(payload,root/'training.pt')


if __name__=='__main__':
    torch.set_num_threads(2)
    training_rows(Path('runs/dense'),Path('runs/single'),Path('runs/contour'),Path('runs/quality'),'cuda')
