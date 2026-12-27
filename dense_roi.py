"""A native-pixel RoI refinement head for single-view SAR ship detection."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import nms, box_iou

from dense_policy import consolidate
from hrsid_opt import save_atomic
from yolo_metrics import yolo

cv2.setNumThreads(0)


def regions(frame, boxes):
    # The RoI field of view spans 2.8 times the proposal in each direction.
    # Pixel centres on the label grid are (i+.5,j+.5).
    image = cv2.imread(str(frame), 0)
    if image is None:
        raise FileNotFoundError(frame)
    h,w = image.shape
    x = np.empty((len(boxes), 56, 56), np.uint8)
    for i,(l,t,r,b) in enumerate(boxes.numpy()):
        sx,sy = (r-l)*w/20, (b-t)*h/20
        mat = np.array([[sx,0,(l+r)*w/2-27.5*sx-.5],
                        [0,sy,(t+b)*h/2-27.5*sy-.5]])
        cv2.warpAffine(image,mat,(56,56),dst=x[i],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    return torch.from_numpy(x)[:,None]


def prepare(data, training=False):
    images, geom, targets, positive, preds = [], [], [], [], []
    for name,raw,g in zip(data['names'],data['raw'],data['gt']):
        # All retained proposals stay in the final list, only promising ones need RoI work.
        row = consolidate(raw[raw[:,4]>.01],iou=.5)
        preds.append(row)
        b = row[row[:,4]>.08,:4]
        if training:
            # Include GT positives so rare ships without proposals teach boundary localization.
            b = torch.cat([row[:max(5,len(b)),:4],g])
            if len(g):
                q, idx = box_iou(b,g).max(1)
                target = g[idx]
            else:
                q, target = torch.zeros(len(b)),b
            targets.append(target)
            positive.append(q)
        images.append(regions(Path('data/HRSID')/name,b))
        geom.append(b)
    result = dict(images=torch.cat(images),boxes=torch.cat(geom),preds=preds,gt=data['gt'],
                  names=data['names'],sizes=[len(x) for x in images])
    if training:
        result.update(target=torch.cat(targets),quality=torch.cat(positive))
    return result


class EdgeHead(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 2
        for d, stride in [(24,1),(32,2),(32,1),(48,2),(48,1),(64,2),(64,1)]:
            layers += [nn.Conv2d(c,d,3,stride,1,bias=False), nn.BatchNorm2d(d), nn.SiLU()]
            c = d
        self.encoder = nn.Sequential(*layers)
        self.output = nn.Sequential(nn.Linear(64*5*5+2,160), nn.LayerNorm(160),nn.SiLU(),
                                    nn.Dropout(.12),nn.Linear(160,5))

    def forward(self,x,wh):
        avg = x.mean((2,3),keepdim=True)
        std = (x-avg).square().mean((2,3),keepdim=True).sqrt().clamp_min(.03)
        y = self.encoder(torch.cat([x,(x-avg)/std],1))
        out = self.output(torch.cat([y.flatten(1),(wh*32).clamp_min(.01).log()],1)).float()
        return out[:,:4]/8, out[:,4]


def batch_loss(model, x, b, target, quality):
    n = len(x)
    device = x.device
    wh = (b[:,2:]-b[:,:2]).clamp_min(.0001)
    center = (b[:,2:]+b[:,:2])*.5
    edges = (target-center.repeat(1,2))/wh.repeat(1,2)
    # Local coordinate jitter leaves the surrounding pixels and supervision aligned.
    mul = torch.randn(n,2,device=device).clamp(-2,2).mul(.075).exp()
    shift = torch.randn(n,2,device=device).clamp(-2,2)*.06
    axis = (torch.arange(40,device=device)+.5)/20-1
    xy = torch.stack(torch.meshgrid(axis,axis,indexing='xy'),-1)
    grid = (xy*mul[:,None,None]+shift[:,None,None])/1.4
    x = F.grid_sample(x.float()/255,grid,align_corners=False)
    edges = (edges-shift.repeat(1,2))/mul.repeat(1,2)
    wh = wh*mul
    for dim in [0,1]:
        flip = torch.rand(n,device=device)<.5
        x = torch.where(flip[:,None,None,None],x.flip(3-dim),x)
        v = edges[:,[dim,dim+2]]
        edges[:,[dim,dim+2]] = torch.where(flip[:,None],-v.flip(1),v)
    swap = torch.rand(n,device=device)<.5
    x = torch.where(swap[:,None,None,None],x.transpose(2,3),x)
    wh = torch.where(swap[:,None],wh.flip(1),wh)
    edges = torch.where(swap[:,None],edges[:,[1,0,3,2]],edges)
    x = (x*(.8+.4*torch.rand(n,1,1,1,device=device))).clamp(0,1)
    delta,score = model(x,wh)
    base = b.new_tensor([-.5,-.5,.5,.5])
    reg = F.smooth_l1_loss(delta*8,(edges-base)*8,reduction='none',beta=.35).mean(1)
    weight = (quality>.4).float()
    loc = (reg*weight).sum()/weight.sum().clamp_min(1)
    cls = F.binary_cross_entropy_with_logits(score,(quality>.45).float())
    return loc+.35*cls


@torch.inference_mode()
def correct(model, cache):
    dev = next(model.parameters()).device
    b = cache['boxes']
    wh = b[:,2:]-b[:,:2]
    outputs = []
    for x,w in zip(cache['images'].split(256), wh.split(256)):
        d,s = model(x[:,:,8:48,8:48].to(dev).float()/255,w.to(dev))
        outputs.append(torch.cat([d,s[:,None]],1).cpu())
    return torch.cat(outputs).split(cache['sizes'])


def adjust(row,out,strength,calibration):
    m = len(out)
    r = row.clone()
    wh = r[:m,2:4]-r[:m,:2]
    r[:m,:4] += out[:,:4].clamp(-.22,.22)*strength*wh.repeat(1,2)
    r[:,:4].clamp_(0,1)
    if calibration:
        logit = r[:m,4].logit(1e-6)
        r[:m,4] = (logit+calibration*out[:,4].clamp(-5,5)).sigmoid()
    return r[nms(r[:,:4],r[:,4],.5)[:300]].numpy()


def run(root,epochs):
    torch.manual_seed(132)
    torch.set_num_threads(1)
    for split, name in [('train','train.pt'),('validation','val_800_1.pt')]:
        dest = root/f'roi_{split}.pt'
        if not dest.exists():
            data = torch.load(root/name,weights_only=True)
            cache = prepare(data,split=='train')
            cache['sha'] = data['sha']
            print(split,len(cache['images']),flush=True)
            save_atomic(cache,dest)
    train = torch.load(root/'roi_train.pt',weights_only=True)
    val = torch.load(root/'roi_validation.pt',weights_only=True)
    assert train['sha']==val['sha'] and not set(train['names']).intersection(val['names'])
    tensors = [train[k].cuda() for k in ('images','boxes','target','quality')]
    net = EdgeHead().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00003)
    best = -1
    for epoch in range(1,epochs+1):
        net.train()
        losses = []
        for idx in torch.randperm(len(tensors[0]),device='cuda').split(256):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = batch_loss(net,*(x[idx] for x in tensors))
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        print(epoch,float(torch.stack(losses).mean()),flush=True)
        if epoch%5 and epoch!=epochs:
            continue
        outputs = correct(net.eval(),val)
        preds = [adjust(p,t,.7,.1) for p,t in zip(val['preds'],outputs)]
        metrics = yolo(val['gt'],preds,800)
        print('validation',metrics,flush=True)
        if metrics['map50_95']>best:
            best = metrics['map50_95']
            save_atomic(net.state_dict(),root/'edge.pt')
            (root/'edge.json').write_text(json.dumps(dict(epoch=epoch,metrics=metrics),indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('runs/dense'))
    p.add_argument('--epochs',type=int,default=25)
    args = p.parse_args()
    run(args.root,args.epochs)
