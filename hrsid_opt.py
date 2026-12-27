"""HRSID fine-tuning with multiscale crops and IoU-aware scoring.

Training starts from the SSDD checkpoint. Only the validation split selects EMA weights.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from diffusion import diffuse, harris
from sfgd import SFGD, overlap, pool, take
from ships import Ships, collate


def transform(image, boxes, side, rng, full=False):
    # Simulate resizing the original image to a random resolution, then crop.
    # Resample only once, directly from the sensor-sized JPG.
    if full:
        zoom = rng.uniform(.90, 1.12)
    else:
        zoom = rng.uniform(560, 960) / side
    scales = zoom * rng.uniform(.94, 1.06, 2)
    if not full and len(boxes) and rng.random() < .78:
        center = boxes[rng.integers(len(boxes)), :2]
        shift = (rng.uniform(.12, .88, 2) - center*scales).clip(1-scales, 0)
    else:
        shift = (1-scales)*rng.random(2)
    matrix = np.column_stack([np.diag(scales*side/np.array(image.shape[::-1])), shift*side])
    x = cv2.warpAffine(image, matrix, (side, side), borderValue=int(image[::16, ::16].mean()))
    centers = boxes[:, :2]*scales + shift
    widths = boxes[:, 2:]*scales
    lo, hi = (centers-widths/2).clip(0, 1), (centers+widths/2).clip(0, 1)
    valid = ((hi-lo) >= np.maximum(.4*widths, 1/side)).all(1)
    b = np.concatenate([(hi+lo)/2, hi-lo], 1)[valid].astype('f')
    if rng.random() < .5:
        x = x.T
        b = b[:, [1, 0, 3, 2]]
    for d in (0, 1):
        if rng.random() < .5:
            x = np.flip(x, 1-d)
            b[:, d] = 1-b[:, d]
    x = cv2.addWeighted(np.ascontiguousarray(x), rng.uniform(.78, 1.25), x, 0, rng.uniform(-5, 5))
    return torch.from_numpy(x)[None], torch.from_numpy(b)


class Crops(Ships):
    def __init__(self, seed):
        super().__init__('HRSID', 'train', 320)
        self.seed = seed

    def __getitem__(self, index):
        i, epoch, side, full = index
        f, boxes = self.items[i]
        rng = np.random.default_rng([self.seed, epoch, i])
        image = cv2.imread(str(f), 0)
        if image is None:
            raise FileNotFoundError(f)
        return (*transform(image, boxes, side, rng, full), f.name)


class Batches:
    def __init__(self, length, batch, seed, epochs):
        self.length, self.batch, self.seed, self.epochs = length, batch, seed, epochs
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        ids = rng.permutation(self.length)
        i = 0
        while i < len(ids):
            full = rng.random() < (.70 if self.epoch >= .84*self.epochs else .20)
            side = int(rng.choice([512, 640, 768])) if full else 320
            count = min(self.batch, max(4, int(self.batch*(320/side)**2)))
            if len(ids)-i < 2:
                break
            yield [(int(k), self.epoch, side, full) for k in ids[i:i+count]]
            i += count


@torch.no_grad()
def match(gt, grid, stride, boxes, scores, return_ids=False):
    # Permit the closest P2 location even for objects smaller than one grid cell.
    # Chunk across images because the densest HRSID crops contain >100 objects.
    targets, masks, assigned = [], [], []
    chunk = max(1, 10000000 // (gt.shape[1]*grid.shape[0]))
    for g, b, s in zip(gt.split(chunk), boxes.split(chunk), scores.split(chunk)):
        d = (grid[None, None]-g[:, :, None, :2]).abs()/stride
        wh = g[:, :, None, 2:]/stride
        dist = d.amax(-1)
        ratio = wh.amax(-1)
        valid = ((d < (.5*wh+.25).clamp_min(.51)).all(-1) &
                 (dist < 2.25) & (ratio > 0) & (ratio < 32) &
                 ((ratio > 1.5) | (stride[:, 0] == stride[0, 0])))
        iou = overlap(b[:, None], g[:, :, None])
        scale = (ratio/5).clamp_min(.05).log2().abs()
        cost = .7*dist + .45*scale - 4*iou - s[:, None].sigmoid()
        vals, idx = cost.masked_fill_(~valid, 1e5).topk(6, -1, largest=False)
        val, j = torch.full_like(cost, 1e5).scatter_(-1, idx, vals).min(1)
        targets.append(take(g, j))
        masks.append(val < 1e4)
        if return_ids:
            assigned.append(j)
    if return_ids:
        return torch.cat(targets), torch.cat(masks), torch.cat(assigned)
    return torch.cat(targets), torch.cat(masks)


def quality_loss(box, score, gt, fg):
    norm = fg.sum().clamp_min(1)
    # A floor keeps badly localized small positives trainable early on.
    target = (.25 + .75*overlap(box.detach(), gt).clamp(0, 1))*fg
    bce = F.binary_cross_entropy_with_logits(score, target, reduction='none')
    cls = (bce * (score.sigmoid()-target).square()).sum()/norm
    reg = ((2*(1-overlap(box, gt, True)) + (box-gt).abs().sum(-1))*fg).sum()/norm
    return cls, reg


class OptimizedSFGD(SFGD):
    def forward(self, x, gt):
        mask, grid, stride, boxes, scores = self.encode(x)
        margin=getattr(self,'ship_margin',0.)
        matched=match(gt,grid,stride,boxes,scores,return_ids=bool(margin))
        target,fg=matched[:2]
        cls, reg = quality_loss(boxes, scores, target, fg)
        if margin:
            from ship_margin import ship_loss
            cls=cls+margin*ship_loss(boxes,scores,gt,matched[2],fg)
        # Keep the proposal density comparable for crop and whole-image batches.
        count = min(self.n, max(100, int(self.n*(x.size(-1)/640)**2)))
        ids = (fg.float()+scores.detach().sigmoid()).topk(count).indices
        base = take(boxes.detach(), ids)
        score = scores.gather(1, ids)
        pos = fg.gather(1, ids)
        clean = torch.where(pos[..., None], take(target, ids), base)
        points = F.max_pool2d((harris(x) > .1).float(), 3, 1, 1)
        label = pool(points, clean, 7).view(len(x), count, -1)*pos[..., None]
        t = torch.rand(len(x), 1, 1, device=x.device)
        bt = diffuse(clean*2-1, t, torch.randn_like(clean))
        pt = diffuse(label*2-1, t, torch.randn_like(label))
        pred, delta, logits = self.dim(mask, base, bt, pt, t)
        rc, rr = quality_loss(pred, score+delta, clean, pos)
        m = logits.sigmoid()
        dice = 1-(2*(m*label).sum(-1)+1e-4)/((m.square()+label.square()).sum(-1)+1e-4)
        has_points = label.sum(-1) > 0
        point = (dice*has_points).sum()/has_points.sum().clamp_min(1)
        return torch.stack([cls, reg, rc, rr, point])


def save_atomic(data, dest):
    tmp = dest.with_suffix('.pending')
    torch.save(data, tmp)
    tmp.replace(dest)


def train(args, crowd=False):
    import faulthandler
    faulthandler.dump_traceback_later(145, repeat=True)
    root = Path(args.run)
    root.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    refit = getattr(args,'refit',False)
    if crowd:
        from dense_train import CrowdCrops, CrowdBatches, validate
        ds = CrowdCrops(args.seed, full=refit)
        batches = CrowdBatches(ds.counts, args.batch, args.seed, args.epochs)
    else:
        ds = Crops(args.seed)
        batches = Batches(len(ds), args.batch, args.seed, args.epochs)
    valid = [] if refit else Ships('HRSID', 'validation', args.size)
    if not refit:
        assert not ({p.name for p, _ in ds.items} & {p.name for p, _ in valid.items})
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=collate,
                        num_workers=5, pin_memory=True, persistent_workers=True)
    model = OptimizedSFGD(False, n=300)
    model.ship_margin = getattr(args,"ship_margin",0.)
    cfg = dict(vars(args), dataset='HRSID', proposals=300, holdout=not refit)
    cfg.pop('resume')
    if crowd:
        cfg['crowd'] = True
    if not args.resume:
        if (root/'config.json').exists():
            raise FileExistsError('Use --resume or select a new --run directory')
        model.load_state_dict(torch.load(args.init, map_location='cpu', weights_only=True))
        (root/'config.json').write_text(json.dumps(cfg, indent=2))
    elif json.loads((root/'config.json').read_text()) != cfg:
        raise ValueError('Use the original arguments to resume')
    model.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    body = [p for p in model.backbone.body.parameters() if p.requires_grad]
    ids = set(map(id, body))
    opt = torch.optim.AdamW([{'params': body, 'factor': .15},
                             {'params': [p for p in params if id(p) not in ids], 'factor': 1.}],
                            lr=args.lr, weight_decay=.01, fused=True)
    best, start_epoch, step = -1, 0, 0
    if args.resume:
        ck = torch.load(root/'last.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(ck['net'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        start_epoch, best, step = ck['epoch'], ck['best'], ck['step']
        torch.cuda.set_rng_state(ck['rng'])
        del ck
    state = [p for p in model.state_dict().values() if p.is_floating_point()]
    avg = [p for p in ema.state_dict().values() if p.is_floating_point()]
    weights = torch.tensor([1., 1., 1., 1., .35], device='cuda')
    if crowd:
        weights = torch.tensor([1., 1.35, .8, 1.15, .25], device='cuda')
    start = time.monotonic()
    print('begin', len(ds), len(valid), cfg, start_epoch, flush=True)
    for epoch in range(start_epoch, args.epochs):
        batches.epoch = epoch
        model.train()
        model.backbone.body.bn1.eval()
        model.backbone.body.layer1.eval()
        if crowd:
            # Keep normalization fixed even for small full-frame batches.
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        stats, count = 0., 0
        for j, (x, gt, _) in enumerate(loader):
            phase = (epoch+count/batches.length)/args.epochs
            rate = args.lr*min(1., (step+1)/(60 if crowd else 150))*(.04+.96*math.cos(phase*math.pi/2)**2)
            for group in opt.param_groups:
                group['lr'] = group['factor']*rate
            step += 1
            x = x.cuda(non_blocking=True).float()/255
            gt = gt.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                losses = model(x, gt)
                loss = (weights*losses).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
            opt.step()
            torch._foreach_lerp_(avg, state, max(.006, 2/(step+1)))
            stats = stats + losses.detach()*len(x)
            count += len(x)
            if j%10 == 0:
                faulthandler.dump_traceback_later(145, repeat=True)
                print(epoch+1, j+1, count, (stats/count).tolist(), round(time.monotonic()-start, 1),
                      round(torch.cuda.max_memory_allocated()/1e9, 1), flush=True)
        report = dict(epoch=epoch+1, images=count, step=step, lr=rate, losses=(stats/count).tolist())
        if refit:
            if epoch+1 == args.epochs:
                save_atomic(ema.state_dict(),root/'ema.pt')
        elif epoch+1 == args.epochs or (epoch+1)%args.interval == 0 or (not crowd and epoch+1 in (5,12)):
            if crowd:
                result = {'yolo':validate(ema,args.size,root/f'e{epoch+1:02}')}
            else:
                from evaluate import evaluate
                result = evaluate(ema, valid, batch=24, steps=5, nms_iou=.7)
            report['validation'] = result['yolo']
            if result['yolo']['map50'] > best:
                best = result['yolo']['map50']
                save_atomic(ema.state_dict(), root/'ema.pt')
                (root/'best.json').write_text(json.dumps(report, indent=2))
        report.update(best=best, seconds=time.monotonic()-start)
        save_atomic(dict(net=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                         rng=torch.cuda.get_rng_state(), epoch=epoch+1, step=step, best=best),
                    root/'last.pt')
        with (root/'history.jsonl').open('a') as f:
            print(json.dumps(report), file=f)
        print(report, flush=True)
    faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='runs/hrsid_opt')
    p.add_argument('--init', default='runs/ssdd/ema.pt')
    p.add_argument('--size', type=int, default=640)
    p.add_argument('--batch', type=int, default=48)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--interval', type=int, default=5)
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--lr', type=float, default=.00035)
    p.add_argument('--resume', action='store_true')
    train(p.parse_args())
