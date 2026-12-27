"""Use the frozen single-view local heads on a detector trained with ship-wise ranking."""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import torch

from dense_infer import digest
from dense_roi import prepare,adjust,correct
from dense_eval import diagnostic
from tune_roi import load_edge
from pixel_test import load_head,refine
from quality_rank import evaluate,eligible,utility
from yolo_metrics import yolo


BASE=Path('runs/single')
PIXELS=Path('runs/contour')


def assess(folder,device):
    plan=json.loads((BASE/'plan.json').read_text())
    net,boundary=load_head(PIXELS,BASE,device)
    if digest(BASE/'edge.pt')!=plan['edge_sha']:
        raise ValueError('Changed score calibration head')
    raw=torch.load(folder/'val_800_1.pt',weights_only=True)
    sha=digest(folder/'ema.pt')
    original=torch.load(PIXELS/'val.pt',weights_only=True)
    if (raw['sha']!=sha or raw['size']!=800 or raw['batch']!=plan['batch'] or
        raw['names']!=original['names'] or len(raw['names'])!=546 or
        not all(torch.equal(a,b) for a,b in zip(raw['gt'],original['gt']))):
        raise ValueError('Expected paired native-resolution validation proposals')
    native=prepare(raw)
    corrections=correct(load_edge(BASE/'edge.pt',device),native)
    rows=[adjust(p,t,plan['strength'],plan['calibration']) for p,t in zip(native['preds'],corrections)]
    pre=yolo(raw['gt'],rows,800)
    plan.update(sha=sha,validation=pre,coverage=diagnostic(raw['gt'],rows))
    print(folder,'before boundary correction',pre,flush=True)
    updated=[]
    for j in range(0,len(rows),48):
        frames=[cv2.imread(str(Path('data/HRSID')/name),0) for name in raw['names'][j:j+48]]
        updated.extend(refine(net,frames,rows[j:j+48],boundary['policy']))
    report=evaluate(raw,updated)
    result=dict(plan=plan,metrics=report,selection=digest(PIXELS/'selection.json'))
    print(folder,report,flush=True)
    (folder/'native.json').write_text(json.dumps(result,indent=2))


def lock(root):
    target=root/'chosen'
    if target.exists():
        raise FileExistsError('The selected run already exists')
    baseline=json.loads(Path('runs/quality/plan.json').read_text())
    sha=digest(PIXELS/'selection.json')
    if baseline['selection']!=sha:
        raise ValueError('Reference model changed')
    ref=baseline['reference']
    options=[]
    for n in (2,4):
        folder=root/f'e{n:02}'
        item=json.loads((folder/'native.json').read_text())
        if item['selection']!=sha or item['plan']['sha']!=digest(folder/'ema.pt'):
            raise ValueError('Validation inputs changed')
        m=item['metrics']
        options.append(dict(epoch=n,**item,eligible=eligible(ref,m),utility=utility(m)))
    chosen=max([r for r in options if r['eligible']],key=lambda r:r['utility'],default=None)
    decision=dict(reference=ref,options=options,epoch=None if chosen is None else chosen['epoch'])
    (root/'selection.json').write_text(json.dumps(decision,indent=2))
    print('Selected epoch',decision['epoch'])
    if chosen is None:
        return
    # Rebind only the detector checkpoint, preserving the original heads and policy.
    source=root/f"e{chosen['epoch']:02}"
    base=target/'detector'
    end=target/'boundary'
    base.mkdir(parents=True)
    plan=chosen['plan']
    shutil.copyfile(source/'ema.pt',base/'ema.pt')
    shutil.copyfile(BASE/'edge.pt',base/'edge.pt')
    (base/'plan.json').write_text(json.dumps(plan,indent=2))
    choice=json.loads((PIXELS/'selection.json').read_text())['winner']
    choice.update(validation=chosen['metrics']['yolo'])
    (end/choice['head']).mkdir(parents=True)
    shutil.copyfile(PIXELS/choice['head']/'best.pt',end/choice['head']/'best.pt')
    (end/'selection.json').write_text(json.dumps(dict(detector=plan['sha'],winner=choice,
                                     original_selection=sha,reference=plan['validation']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('runs/ship_margin'))
    p.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--epoch',type=int,choices=(2,4))
    action.add_argument('--lock',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(3)
    if args.lock:
        lock(args.root)
    else:
        assess(args.root/f'e{args.epoch:02}',args.device)
