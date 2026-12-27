"""SFGD training. For a full split run the final EMA is used without test selection."""
import argparse
from pathlib import Path
import copy
import time
import random
import math
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from ships import Ships,collate
from sfgd import SFGD


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['SSDD','HRSID'],default='SSDD')
    p.add_argument('--run',default='runs/ssdd')
    p.add_argument('--size',type=int,default=384)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--proposals',type=int,default=300)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=.0005)
    p.add_argument('--init')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--holdout',action='store_true')
    return p.parse_args()


def main(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    out = Path(args.run)
    out.mkdir(exist_ok=True,parents=True)
    train = Ships(args.dataset,'train' if args.holdout else 'full',args.size,True)
    loader = DataLoader(train,batch_size=args.batch,num_workers=args.workers,shuffle=True,
                        collate_fn=collate,drop_last=True,pin_memory=True,persistent_workers=args.workers>0)
    model = SFGD(pretrained=not(args.resume or args.init),n=args.proposals)
    if args.init and not args.resume:
        model.load_state_dict(torch.load(args.init,map_location='cpu',weights_only=True))
    model.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    body = [p for p in model.backbone.body.parameters() if p.requires_grad]
    ids = set(map(id,body))
    opt = torch.optim.AdamW([{'params':body,'lr':args.lr*.12},
                             {'params':[p for p in params if id(p) not in ids],'lr':args.lr}],
                            weight_decay=.01,fused=True)
    total = args.epochs*len(loader)
    def rate(i):
        return min(1,(i+1)/min(250,total*.08))*(.05+.95*(1+math.cos(i/total*math.pi))/2)
    sch = torch.optim.lr_scheduler.LambdaLR(opt,rate)
    start_epoch = 0
    if args.resume:
        ck = torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        sch.load_state_dict(ck['sch'])
        start_epoch = ck['epoch']
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['cuda'])
        del ck
    else:
        (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    state = [v for v in model.state_dict().values() if v.is_floating_point()]
    avg = [v for v in ema.state_dict().values() if v.is_floating_point()]
    weights = torch.tensor([1.,1.,1.,1.,.5],device='cuda')
    start = time.time()
    for epoch in range(start_epoch,args.epochs):
        model.train()
        for m in [model.backbone.body.bn1,model.backbone.body.layer1]:
            m.eval()
        stats = 0.
        for j,(x,gt,_) in enumerate(loader):
            step = epoch*len(loader)+j+1
            x = x.cuda(non_blocking=True).float()/255
            gt = gt.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                losses = model(x,gt)
                loss = (weights*losses).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True)
            opt.step()
            sch.step()
            torch._foreach_lerp_(avg,state,max(.01,2/(step+1)))
            stats = stats+losses.detach()
            if j==0 or (j+1)%50==0 or j+1==len(loader):
                print(epoch+1,j+1,np.round((stats/(j+1)).cpu().numpy(),4),
                      round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
        if (epoch+1)%5==0 or epoch+1==args.epochs or epoch==0 or args.dataset=="HRSID":
            torch.save(dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                            sch=sch.state_dict(),epoch=epoch+1,cpu=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state()),out/'pending.pt')
            (out/'pending.pt').replace(out/'last.pt')
            torch.save(ema.state_dict(),out/'ema.pt')
        if args.holdout and (epoch+1)%5==0:
            from evaluate import evaluate
            print('validation',evaluate(ema,Ships(args.dataset,'validation',args.size),args.batch),flush=True)


if __name__ == '__main__':
    main(arguments())
