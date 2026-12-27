"""Rank predeclared single-view policies using only HRSID validation."""
import argparse
import json
from pathlib import Path
import torch
from torchvision.ops import box_iou, nms
from yolo_metrics import yolo
from hrsid_diagnostics import fixed_confidence


def decode(row, suppression=.45, average=True, support=0.):
    b, s = row[:, :4], row[:, 4]
    keep = (s>.001) & (b[:,2:]>b[:,:2]).all(1)
    b, s = b[keep], s[keep]
    ids = nms(b, s, suppression)[:300]
    boxes, scores = b[ids], s[ids]
    if average and len(ids):
        # Fuse nearby hypotheses from the same forward pass.
        iou = box_iou(boxes, b)
        weights = (iou >= .60)*s.pow(3)
        boxes = (weights @ b)/weights.sum(1,keepdim=True).clamp_min(1e-12)
        if support:
            agreement = (weights.sum(1)/scores.pow(3)).clamp(1, 6)
            scores = scores*(agreement/6)**support
        ids = nms(boxes, scores, suppression)
        boxes, scores = boxes[ids], scores[ids]
    return torch.cat([boxes, scores[:,None]],1).numpy()


def coverage(gt, pred, top=300):
    total = torch.zeros((2,2),dtype=torch.long)
    for g, b in zip(gt,pred):
        if not len(g):
            continue
        small = (g[:,2:]-g[:,:2]).prod(-1)<(32/800)**2
        b = torch.as_tensor(b)[:top]
        hit = (box_iou(g,b[:,:4])>=.5).any(1)
        for i, part in enumerate((small,~small)):
            total[i] += torch.tensor([(part & hit).sum(),part.sum()])
    return total.tolist()


def diagnostic(gt, pred):
    dense = [(g,p) for g,p in zip(gt,pred) if len(g)>=10]
    result = dict(all=coverage(gt,pred), top100=coverage(gt,pred,100))
    if dense:
        g, p = zip(*dense)
        result.update(dense=coverage(g,p),dense100=coverage(g,p,100))
    return result


def check(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    gt, size = data['gt'], data['size']
    dense_gt, dense_raw = zip(*[(g,b) for g,b in zip(gt,data['raw']) if len(g)>=10])
    stages = {k:coverage(dense_gt,dense_raw,k) for k in [300, 1800]}
    stages['refined'] = diagnostic(gt,data['pred'])['dense']
    print(path, stages, flush=True)
    rows = []
    for threshold, average, support in [(.7,False,0),(.45,False,0),(.45,True,0),
                                       (.40,True,.075),(.50,True,.15),(.45,True,.3)]:
        policy = dict(suppression=threshold, average=average, support=support)
        pred = [decode(x, **policy) for x in data['pred']]
        report = yolo(gt,pred,size)
        cov = diagnostic(gt,pred)
        print(size,threshold,average,support,*[round(report[k]*100,2) for k in ('map50','map50_95','p','r')],
              cov['dense'][0], flush=True)
        rows.append(dict(policy=policy, yolo=report, coverage=cov))
    result = {k:data[k] for k in ('size','batch','diverse','sha')}
    result.update(stages=stages, evaluations=rows)
    path.with_suffix('.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('files',type=Path,nargs='+')
    torch.set_num_threads(1)
    for path in p.parse_args().files:
        check(path)
