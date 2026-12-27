"""Recover crowded candidates from one feature pyramid, then validate on HRSID."""
import argparse
import json
from pathlib import Path
import torch
from torchvision.ops import nms, box_iou

from dense_eval import diagnostic
from yolo_metrics import yolo


def consolidate(raw, refined=None, iou=.48, correction=.0, context=0., vote=.60):
    """Merge per-instance spatial hypotheses. Use one image, no test transformations."""
    b,s = raw[:,:4],raw[:,4]
    ok = (b[:,2:]>b[:,:2]).all(1) & (s>.001)
    b,s = b[ok],s[ok]
    ids = nms(b, s, iou)[:300]
    seed, score = b[ids],s[ids]
    if not len(ids):
        return raw[:0]
    # Low-confidence proposals remain in the AP calculation, without moving stronger boxes.
    m = int((score>.035).sum())
    if not m:
        return torch.cat([seed,score[:,None]],1)
    stop = int((s>.01).sum()) if (s[:-1]>=s[1:]).all() else len(s)
    match = box_iou(seed[:m], b[:stop])
    weights = (match >= vote) * s[:stop].pow(3)
    box = weights @ b[:stop]/weights.sum(1,keepdim=True).clamp_min(1e-12)
    if correction:
        if refined is None:
            raise ValueError('Refined predictions required')
        align = box_iou(box,refined[:,:4])
        val, idx = ((align>=.55)*refined[:,4]).max(1)
        a = (val>0).float()*correction
        box = torch.lerp(box,refined[idx,:4],a[:,None])
        score[:m] = torch.lerp(score[:m],val,a)
    if context:
        # Use nearby, similar-size detections to estimate a local prior.
        wh = (box[:,2:]-box[:,:2]).clamp_min(.001)
        ctr = (box[:,2:]+box[:,:2])/2
        dist = torch.cdist(ctr,ctr)
        scale = wh.prod(1).sqrt()
        similar = (scale[:,None].log()-scale.log()).abs()<.7
        valid = similar & (dist<.15) & (dist>0) & (score[:m]>.6)
        prior = valid.sum(1).clamp(max=4).float()/4
        score[:m] = torch.sigmoid(torch.logit(score[:m],1e-5)+context*prior)
    result = torch.cat([box,seed[m:]])
    keep = nms(result, score, iou)
    return torch.cat([result[keep],score[keep,None]],1)


def validate(path):
    data = torch.load(path,map_location='cpu',weights_only=True)
    size, gt = data['size'], data['gt']
    results = []
    for iou, correction, context in [(.5,0,0),(.45,0,0),(.5,.25,0),(.5,.25,.8),(.5,0,.8),(.45,.25,1.6)]:
        policy = dict(iou=iou,correction=correction,context=context)
        pred = [consolidate(a,b,**policy).numpy() for a,b in zip(data['raw'],data['pred'])]
        report = yolo(gt,pred,size)
        cov = diagnostic(gt,pred)
        print(path.name,iou,correction,context,*[round(report[k]*100,3) for k in ('map50','map50_95','p','r')],
              cov['dense'][0],flush=True)
        results.append(dict(policy=policy,yolo=report,coverage=cov))
    result = {k:data[k] for k in ('size','batch','diverse','sha')}
    result['evaluations'] = results
    path.with_suffix('.policy.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('files',type=Path,nargs='+')
    torch.set_num_threads(1)
    for path in p.parse_args().files:
        validate(path)
