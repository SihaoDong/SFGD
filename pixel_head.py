"""Native-grid four-boundary distributions with optional instance contour supervision."""
import argparse
from pathlib import Path
import json
import time

import torch
from torch import nn
from torch.nn import functional as F
from pixel_data import SIDE,PAD
from pixel_val import update
from hrsid_opt import save_atomic
from yolo_metrics import yolo


def conv(i,o,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1,stride=stride,bias=False),
                         nn.BatchNorm2d(o),nn.SiLU())


class PixelHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(conv(5,16),conv(16,16))
        self.block2=nn.Sequential(conv(16,32,2),conv(32,32))
        self.block3=nn.Sequential(conv(32,48,2),conv(48,48))
        self.block4=nn.Sequential(conv(48,64,2),conv(64,64),conv(64,48))
        self.fuse3=nn.Sequential(conv(96,48),conv(48,32))
        self.fuse2=conv(64,24)
        self.out=nn.Sequential(conv(40,24),nn.Conv2d(24,5,1))
        self.register_buffer('axis',torch.arange(SIDE,dtype=torch.float))
        coords=torch.stack(torch.meshgrid(self.axis+.5,self.axis+.5,indexing='xy'),0)
        self.register_buffer('coords',coords[None])

    def forward(self,img,box):
        center=(box[:,:2]+box[:,2:])*.5
        wh=(box[:,2:]-box[:,:2]).clamp_min(2)
        d=(self.coords-center[:,:,None,None])/wh[:,:,None,None]
        prior=(d.abs().amax(1,keepdim=True)-.5).clamp(-.5,.5)
        mu=img.mean((2,3),keepdim=True)
        contrast=(img-mu)/(img-mu).square().mean((2,3),keepdim=True).sqrt().clamp_min(.035)
        f=torch.cat([img,contrast,d.clamp(-1,1),prior],1)
        f1=self.stem(f.contiguous(memory_format=torch.channels_last))
        f2=self.block2(f1)
        f3=self.block3(f2)
        f4=self.block4(f3)
        def skip(a,b):
            return torch.cat([a,F.interpolate(b,scale_factor=2,mode='nearest')],1)
        u3=self.fuse3(skip(f3,f4))
        u2=self.fuse2(skip(f2,u3))
        logits=self.out(skip(f1,u2)).float()
        # Every side has a score for each possible extremal foreground pixel.
        h=logits[:,[0,2]].logsumexp(-2)
        v=logits[:,[1,3]].logsumexp(-1)
        edges=torch.stack([h[:,0],v[:,0],h[:,1],v[:,1]],1)
        return edges,logits[:,4]


def decode(logits):
    p=logits.softmax(-1)
    axis=torch.arange(logits.size(-1),device=logits.device)
    mean=(p*axis).sum(-1)
    var=(p*(axis-mean[:,:,None]).square()).sum(-1)
    return mean+mean.new_tensor([0,0,1,1]),var.sqrt()


def augment(x,mask,gt):
    n=len(x)
    dev=x.device
    xy=torch.randint(0,2*PAD+1,(n,2),device=dev)
    idx=torch.arange(SIDE,device=dev)
    image_id=torch.arange(n,device=dev)[:,None,None]
    ix=xy[:,0,None,None]+idx[None,:]
    iy=xy[:,1,None,None]+idx[:,None]
    img=x[image_id,iy,ix].float()/255
    mask=mask[image_id,iy,ix].float()
    g=gt.float()-xy.repeat(1,2)
    for i in (0,1):
        flip=torch.rand(n,device=dev)<.5
        img=torch.where(flip[:,None,None],img.flip(2-i),img)
        mask=torch.where(flip[:,None,None],mask.flip(2-i),mask)
        sides=g[:,[i,i+2]]
        g[:,[i,i+2]]=torch.where(flip[:,None],SIDE-sides.flip(1),sides)
    swap=torch.rand(n,device=dev)<.5
    img=torch.where(swap[:,None,None],img.transpose(1,2),img)
    mask=torch.where(swap[:,None,None],mask.transpose(1,2),mask)
    g=torch.where(swap[:,None],g[:,[1,0,3,2]],g)
    img=(img*(.85+.3*torch.rand(n,1,1,device=dev))).clamp(0,1)
    wh=g[:,2:]-g[:,:2]
    jitter=torch.randn(n,4,device=dev).clamp(-2.2,2.2)
    amplitude=.04+.12*torch.rand(n,1,device=dev)
    box=g+jitter*(wh.repeat(1,2)*amplitude+.32)
    box[:,2:]=torch.maximum(box[:,2:],box[:,:2]+2)
    return img[:,None],mask,g,box


def criterion(logits,seg,g,mask,auxiliary):
    target=(g-g.new_tensor([0,0,1,1])).long()
    ce=F.cross_entropy(logits.flatten(0,1),target.flatten())
    edge,_=decode(logits)
    relative=(edge-g)/(g[:,2:]-g[:,:2]).repeat(1,2).clamp_min(3)
    loss=ce+2*relative.abs().mean()
    if auxiliary:
        p=seg.sigmoid()
        dice=1-(2*(p*mask).sum((1,2))+1)/((p.square()+mask).sum((1,2))+1)
        loss=loss+.65*dice.mean()+.5*F.binary_cross_entropy_with_logits(seg,mask)
    return loss


@torch.inference_mode()
def infer(net,data):
    device=next(net.parameters()).device
    outputs=[]
    net.eval()
    for img,b in zip(data['images'].split(96),data['boxes'].split(96)):
        logits,_=net(img[:,None].to(device).float()/255,b.to(device))
        pred,std=decode(logits)
        limit=(b[:,2:]-b[:,:2]).repeat(1,2)*.25
        delta=(pred.cpu()-b).clamp(-limit,limit)
        outputs.append(torch.cat([delta,std.cpu()],1))
    return torch.cat(outputs).split([len(i) for i in data['ids']])


def run(args):
    torch.manual_seed(217)
    torch.set_num_threads(2)
    data=torch.load(args.data/'pixels.pt',weights_only=True)
    val=torch.load(args.data/'val.pt',weights_only=True)
    assert not set(data['names']).intersection(val['names'])
    inputs=[data[k].cuda() for k in ('images','masks','boxes')]
    net=PixelHead().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005,fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=3e-5)
    root=args.data/('box' if args.box_only else 'contour')
    root.mkdir(exist_ok=True)
    cfg=dict(epochs=args.epochs,batch=args.batch,auxiliary=not args.box_only,
             sha=val['sha'],annotations=data['source_sha'],seed=217)
    start,best=0,-1
    if args.resume:
        ck=torch.load(root/'last.pt',map_location='cpu',weights_only=True)
        assert cfg==ck['cfg']
        net.load_state_dict(ck['net'])
        opt.load_state_dict(ck['opt'])
        schedule.load_state_dict(ck['schedule'])
        torch.cuda.set_rng_state(ck['rng'])
        best,start=ck['best'],ck['epoch']
    elif (root/'last.pt').exists():
        raise FileExistsError('Use --resume to continue')
    tic=time.monotonic()
    print(cfg,len(inputs[0]),start,flush=True)
    for epoch in range(start+1,args.epochs+1):
        net.train()
        losses=[]
        for idx in torch.randperm(len(inputs[0]),device='cuda').split(args.batch):
            opt.zero_grad(set_to_none=True)
            img,mask,g,b=augment(*(x[idx] for x in inputs))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,seg=net(img,b)
            loss=criterion(logits,seg,g,mask,not args.box_only)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        report=dict(epoch=epoch,loss=float(torch.stack(losses).mean()),seconds=round(time.monotonic()-tic,1))
        if epoch%5==0 or epoch==args.epochs:
            out=infer(net,val)
            pred=[update(r,i,o[:,:4],.75) for r,i,o in zip(val['rows'],val['ids'],out)]
            score=yolo(val['gt'],pred,800)
            report['validation']=score
            if score['map50_95']>best:
                best=score['map50_95']
                save_atomic(net.state_dict(),root/'best.pt')
                save_atomic(list(out),root/'output.pt')
                (root/'best.json').write_text(json.dumps(report,indent=2))
        save_atomic(dict(net=net.state_dict(),opt=opt.state_dict(),schedule=schedule.state_dict(),
                         cfg=cfg,rng=torch.cuda.get_rng_state(),epoch=epoch,best=best),root/'last.pt')
        with (root/'history.jsonl').open('a') as f:
            print(json.dumps(report),file=f)
        print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('runs/contour'))
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--box-only',action='store_true')
    run(parser.parse_args())
