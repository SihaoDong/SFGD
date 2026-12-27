"""Continue HRSID training at native resolution with additional crowded crops."""
import argparse
import cv2
import numpy as np
import torch
from ships import Ships
from hrsid_opt import transform, train


class CrowdCrops(Ships):
    def __init__(self, seed, full=False):
        super().__init__('HRSID', 'full' if full else 'train', 384)
        self.seed = seed
        self.counts = np.array([len(b) for f, b in self.items])

    def __getitem__(self, index):
        i, epoch, side, serial, native = index
        f, b = self.items[i]
        rng = np.random.default_rng([self.seed, epoch, serial])
        x = cv2.imread(str(f), 0)
        if x is None:
            raise FileNotFoundError(f)
        if native:
            img, gt = aligned_crop(x, b, side, rng)
        else:
            img, gt = transform(x, b, side, rng, full=side>384)
        return img, gt, f.name


def aligned_crop(x, b, side, rng):
    # Use integer offsets so the sensor pixels are not interpolated.
    width = x.shape[1]
    if not (side <= width == x.shape[0]):
        raise ValueError('Expected a square input no smaller than the crop')
    offset = rng.integers(0, width-side+1, 2)
    if len(b) and side<width and rng.random() < .85:
        center = b[rng.integers(len(b)),:2]*width
        offset = np.rint(center-rng.uniform(.15, .85, 2)*side).clip(0,width-side).astype(int)
    l,t = offset
    x = x[t:t+side,l:l+side]
    center = b[:,:2]*width-offset
    wh = b[:,2:]*width
    lo,hi = (center-wh/2).clip(0,side), (center+wh/2).clip(0,side)
    valid = ((hi-lo)>=np.maximum(.4*wh,1)).all(1)
    gt = np.concatenate([.5*(lo+hi),hi-lo],1)[valid].astype('f')/side
    if rng.random() < .5:
        x = x.T
        gt = gt[:,[1,0,3,2]]
    for dim in (0,1):
        if rng.random() < .5:
            x = np.flip(x,1-dim)
            gt[:,dim] = 1-gt[:,dim]
    x = np.ascontiguousarray(x)
    if rng.random()<.7:
        x = cv2.addWeighted(x,rng.uniform(.85,1.18),x,0,rng.uniform(-3,3))
    return torch.from_numpy(x)[None], torch.from_numpy(gt)


class CrowdBatches:
    def __init__(self, counts, batch, seed, epochs):
        self.counts, self.batch = counts, batch
        self.seed, self.epochs, self.epoch = seed, epochs, 0
        self.length = len(counts) + int((counts>=10).sum())*3

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        repeated = np.repeat(np.flatnonzero(self.counts >= 10),3)
        ids = rng.permutation(np.concatenate([np.arange(len(self.counts)),repeated]))
        start = 0
        late = self.epoch >= .7*self.epochs
        while start<len(ids):
            full = rng.random() < (.55 if late else .22)
            native = rng.random() < (.72 if late else .52)
            side = (800 if native else int(rng.choice([704,896,960]))) if full else 384
            n = max(2,int(self.batch*(384/side)**2))
            yield [(int(k),self.epoch,side,start+j,native)
                   for j,k in enumerate(ids[start:start+n])]
            start += n


def validate(model, size, folder):
    from dense_infer import collect, digest
    from hrsid_opt import save_atomic
    from dense_eval import decode, diagnostic
    from yolo_metrics import yolo
    with torch.random.fork_rng(devices=[0]):
        data = collect(model,'validation',size,8,diverse=True,keep_raw=True)
    folder.mkdir(parents=True,exist_ok=True)
    save_atomic(model.state_dict(),folder/'ema.pt')
    data.update(size=size,batch=8,diverse=True,sha=digest(folder/'ema.pt'))
    save_atomic(data,folder/f'val_{size}_1.pt')
    pred = [decode(r,.5,True,0) for r in data['pred']]
    result = yolo(data['gt'],pred,size)
    result['coverage'] = diagnostic(data['gt'],pred)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='runs/dense_ft')
    p.add_argument('--init', default='runs/hrsid_opt/ema.pt')
    p.add_argument('--size', type=int, default=800)
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--interval', type=int, default=4)
    p.add_argument('--seed', type=int, default=131)
    p.add_argument('--lr', type=float, default=.000085)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--refit',action='store_true',
                   help='Use train+validation for a fixed schedule after locking the plan')
    args = p.parse_args()
    if not args.refit:
        del args.refit
    train(args,crowd=True)
