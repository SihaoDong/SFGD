"""Single-view HRSID proposal inspection and inference."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from torchvision.ops import nms

from sfgd import SFGD, take, xyxy
from diffusion import ddim
from ships import Ships, collate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(path):
    model = SFGD(False, 300)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.cuda().to(memory_format=torch.channels_last).eval()


def proposals(boxes, score, diversify=False):
    scores, idx = score.topk(min(1800, score.shape[1]))
    base = take(boxes, idx)
    corners = xyxy(base).clamp(0, 1)
    if diversify:
        order = []
        for b, s in zip(corners, scores):
            good = nms(b, s, .75)[:300]
            if len(good)<300:
                mask = torch.ones(len(s), dtype=torch.bool, device=s.device)
                mask[good] = False
                good = torch.cat([good, mask.nonzero().flatten()])[:300]
            order.append(good)
        ids = torch.stack(order)
        selected, conf = take(base, ids), scores.gather(1, ids)
    else:
        selected, conf = base[:, :300].contiguous(), scores[:, :300].contiguous()
    return selected, conf, torch.cat([corners, scores.sigmoid()[..., None]], -1)


def refine(model, mask, base, score, steps=5):
    bt = torch.randn_like(base)
    pt = torch.randn(*bt.shape[:2], 49, device=base.device)
    for j in range(steps, 0, -1):
        t = base.new_full((len(base), 1, 1), j/steps)
        s = base.new_full((len(base), 1, 1), (j-1)/steps)
        pred, delta, logits = model.dim(mask, base, bt, pt, t)
        bt = ddim(bt, 2*pred-1, t, s)
        pt = ddim(pt, 2*logits.sigmoid()-1, t, s)
    return torch.cat([xyxy((bt+1)*.5).clamp(0,1), (score+delta).sigmoid()[...,None]], -1)


@torch.inference_mode()
def collect(model, split, size, batch, diverse=False, keep_raw=False):
    dataset = Ships('HRSID', split, size)
    loader = DataLoader(dataset, batch_size=batch, num_workers=3, collate_fn=collate)
    torch.manual_seed(123)
    gt, names, raw, out = [], [], [], []
    start = time.monotonic()
    for j, (x, target, files) in enumerate(loader):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            mask, _, _, boxes, scores = model.encode(x.cuda().float()/255)
            base, conf, dense = proposals(boxes, scores, diverse)
            pred = refine(model, mask, base, conf)
        gt.extend([xyxy(g[g[:, 2]>0]) for g in target])
        names.extend(files)
        if keep_raw:
            raw.append(dense.cpu())
        out.append(pred.cpu())
        if j % 25 == 0:
            print(split, size, len(names), round(time.monotonic()-start, 1),
                  round(torch.cuda.max_memory_allocated()/1e9, 2), flush=True)
    return dict(gt=gt, names=names, pred=torch.cat(out), raw=torch.cat(raw) if raw else None)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, default=Path('runs/hrsid_opt/ema.pt'))
    p.add_argument('--out', type=Path, default=Path('runs/dense'))
    p.add_argument('--sizes', type=int, nargs='+', default=[800, 640, 1024])
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--diverse', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.weights)
    for size in args.sizes:
        data = collect(model, 'validation', size, args.batch, args.diverse, True)
        data.update(size=size, batch=args.batch, diverse=args.diverse, sha=digest(args.weights))
        dest = args.out/f'val_{size}_{int(args.diverse)}.pt'
        torch.save(data, dest)
        print(dest, flush=True)
