"""Inference-only HRSID scale comparison and two-view box voting from saved predictions."""
import json
from pathlib import Path
import numpy as np
import torch
from torchvision.ops import box_iou,nms
from evaluate import metrics
from yolo_metrics import yolo

root = Path('runs/hrsid')


def merge(one,two):
    # Give every seed up to one vote per scale; missing views have zero score.
    proposals = [torch.tensor(x,dtype=torch.float32).reshape(-1,5) for x in (one,two)]
    full = torch.cat(proposals)
    chosen = nms(full[:,:4],full[:,4],.5)[:300]
    seeds = full[chosen,:4]
    numerator = torch.zeros_like(seeds)
    total = torch.zeros(len(seeds))
    for view in proposals:
        if not len(view):
            continue
        iou = box_iou(seeds,view[:,:4])
        score,idx = ((iou>=.5)*view[:,4]).max(dim=1)
        numerator += score[:,None]*view[idx,:4]
        total += score
    boxes = numerator/total.clamp_min(1e-6)[:,None]
    keep = nms(boxes,total,.5)
    keep = keep[total[keep]>.002]
    return torch.cat([boxes[keep],total[keep,None]*.5],-1).numpy()


def recall_by_size(g,p):
    # Score-independent proposal coverage at IoU .5, top 100 per image.
    n = np.zeros((2,2),dtype=int)
    for gt,b in zip(g,p):
        size = np.sqrt(np.maximum(0,(gt[:,2:]-gt[:,:2]).prod(axis=1)))*800
        hits = (box_iou(torch.tensor(gt),torch.tensor(b[:100,:4]))>=.5).any(1).numpy()
        for i,m in enumerate([size<32,size>=32]):
            n[i] += [np.sum(m&hits),m.sum()]
    return dict(small=n[0].tolist(),other=n[1].tolist())


def main():
    torch.set_num_threads(1)
    names,gt,a,b,c = [],[],[],[],[]
    with (root/'test_5step_nms70.jsonl').open() as f, (root/'test_5step_800_nms70.jsonl').open() as h:
        for r,t in zip(f,h):
            x,y = json.loads(r),json.loads(t)
            assert x['file']==y['file'] and x['gt']==y['gt']
            names.append(x['file'])
            gt.append(np.array(x['gt'],dtype='f').reshape(-1,4))
            a.append(np.array(x['pred'],dtype='f').reshape(-1,5))
            b.append(np.array(y['pred'],dtype='f').reshape(-1,5))
            c.append(merge(x['pred'],y['pred']))
    assert len(gt)==1962
    exclude = json.loads(Path('runs/HRSID_audit.json').read_text())['overlap']
    g1,p1 = zip(*[(g,p) for name,g,p in zip(names,gt,c) if name not in exclude])
    result = dict(yolo=yolo(gt,c,800),yolo_no_train_overlap=yolo(g1,p1,800),coco=metrics(gt,c,800),
                  coverage={k:recall_by_size(gt,v) for k,v in [('512',a),('800',b),('voted',c)]})
    (root/'voted.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    main()
