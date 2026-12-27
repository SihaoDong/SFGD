"""Cache training detections for a native-resolution RoI head, no augmented views."""
from pathlib import Path
import argparse
import torch
from torch.utils.data import DataLoader
from dense_infer import load_model, digest
from ships import Ships, collate
from sfgd import take, xyxy


@torch.inference_mode()
def raw_predictions(model, x):
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        _, _, _, b, s = model.encode(x)
        value, idx = s.topk(1800)
        boxes = xyxy(take(b, idx)).clamp(0,1)
        return torch.cat([boxes,value.sigmoid()[...,None]],-1).cpu()


@torch.inference_mode()
def cache(path, root, batch):
    torch.set_num_threads(2)
    root.mkdir(parents=True,exist_ok=True)
    dataset = Ships('HRSID','train',800)
    model = load_model(path)
    sha = digest(path)
    raw, names, gt = [], [], []
    for j,(x,g,files) in enumerate(DataLoader(dataset,batch_size=batch,num_workers=3,collate_fn=collate)):
        raw.append(raw_predictions(model,x.cuda().float()/255))
        names.extend(files)
        gt.extend([xyxy(t[t[:,2]>0]) for t in g])
        if j%40==0:
            print(len(names),torch.cuda.max_memory_allocated()/1e9,flush=True)
    torch.save(dict(raw=torch.cat(raw),gt=gt,names=names,sha=sha,size=800),root/'train.pt')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,default=Path('runs/hrsid_opt/ema.pt'))
    p.add_argument('--out',type=Path,default=Path('runs/dense'))
    p.add_argument('--batch',type=int,default=8)
    args = p.parse_args()
    cache(args.weights,args.out,args.batch)
