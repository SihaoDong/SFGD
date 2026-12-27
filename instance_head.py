"""Verify native ship regions with auxiliary dense supervision from nearby ship centers."""
import argparse
import json
import time
import torch
from torch import nn
from torch.nn import functional as F

from hrsid_opt import save_atomic
from instance_data import SIDE,PAD,DEST
from quality_features import ROOT
from quality_rank import targets
from pixel_head import conv


class InstanceHead(nn.Module):
    def __init__(self):
        super().__init__()
        axis=torch.arange(SIDE,dtype=torch.float)+.5
        self.register_buffer('xy',torch.stack(torch.meshgrid(axis,axis,indexing='xy'))[None])
        self.stem=nn.Sequential(conv(4,24,2),conv(24,24))
        self.mid=nn.Sequential(conv(24,40,2),conv(40,40))
        self.deep=nn.Sequential(conv(40,64,2),conv(64,64),conv(64,64))
        self.center=nn.Sequential(conv(104,32),nn.Conv2d(32,1,1))
        self.head=nn.Sequential(conv(64,96,2),conv(96,64),nn.AdaptiveAvgPool2d(3),
                                nn.Flatten(),nn.Linear(64*9,96),nn.LayerNorm(96),
                                nn.SiLU(),nn.Dropout(.20),nn.Linear(96,3))

    def forward(self,image,b):
        c=(b[:,:2]+b[:,2:])*.5
        wh=(b[:,2:]-b[:,:2]).clamp_min(3)
        offset=((self.xy-c[:,:,None,None])/wh[:,:,None,None]).abs()
        contrast=image-image.mean((2,3),keepdim=True)
        contrast=contrast/contrast.square().mean((2,3),keepdim=True).sqrt().clamp_min(.04)
        x=torch.cat([image,contrast,offset.clamp_max(1)],1)
        z=self.stem(x.contiguous(memory_format=torch.channels_last))
        f=self.mid(z)
        m=self.deep(f)
        scores=self.head(m).float()
        if not self.training:
            return scores
        fused=torch.cat([f,F.interpolate(m,scale_factor=2,mode='nearest')],1)
        return scores,self.center(fused)[:,0].float()


def augment(patch,boxes,neighbors):
    dev=patch.device
    n=len(patch)
    start=torch.randint(0,2*PAD+1,(n,2),device=dev)
    axis=torch.arange(SIDE,device=dev)
    col=axis[None,None,:]+start[:,0,None,None]
    row=axis[None,:,None]+start[:,1,None,None]
    im=patch[torch.arange(n,device=dev)[:,None,None],row,col].float()/255
    g=torch.cat([boxes[:,None],neighbors],1)-start[:,None,:].repeat(1,1,2)
    for i in (0,1):
        flip=torch.rand(n,device=dev)<.5
        im=torch.where(flip[:,None,None],im.flip(2-i),im)
        v=g[:,:,[i,i+2]]
        g[:,:,[i,i+2]]=torch.where(flip[:,None,None],SIDE-v.flip(-1),v)
    swap=torch.rand(n,device=dev)<.5
    im=torch.where(swap[:,None,None],im.transpose(1,2),im)
    g=torch.where(swap[:,None,None],g[:,:,[1,0,3,2]],g)
    scale=.8+.4*torch.rand(n,1,1,device=dev)
    im=(im*scale+.03*(torch.rand(n,1,1,device=dev)-.5)).clamp(0,1)
    return im[:,None],g[:,0],g[:,1:]


def center_targets(g):
    axis=torch.arange(SIDE//4,device=g.device)*4+2
    wh=g[:,:,2:]-g[:,:,:2]
    c=(g[:,:,:2]+g[:,:,2:])*.5
    sigma=(wh*.19).clamp(2.2,8)
    d=((axis-c[:,:,:,None])/sigma[:,:,:,None]).square()
    valid=(wh.amin(2)>0)
    return ((-.5*(d[:,:,0,None,:]+d[:,:,1,:,None])).exp()*valid[:,:,None,None]).amax(1)


def objective(logits,aux,labels,neighbors):
    cls=F.binary_cross_entropy_with_logits(logits,labels,reduction='none')
    center=center_targets(neighbors)
    weight=(aux.sigmoid()-center).square()+.04
    loss=F.binary_cross_entropy_with_logits(aux,center,reduction='none')
    return cls[:,0].mean()+.5*cls[:,1:].mean()+2*(weight*loss*(1+20*center)).mean()


@torch.inference_mode()
def infer(net,data):
    net.eval()
    device=next(net.parameters()).device
    pieces=[]
    for im,b in zip(data['images'].split(192),data['boxes'].split(192)):
        pieces.append(net(im[:,None].to(device).float()/255,b.to(device)).cpu())
    return torch.cat(pieces)


def train(resume):
    torch.manual_seed(137)
    data=torch.load(ROOT/'train.pt',weights_only=True)
    cache=torch.load(DEST/'train.pt',weights_only=True)
    val=torch.load(DEST/'validation.pt',weights_only=True)
    if (data['names']!=cache['names'] or len(data['names'])!=3096 or len(val['names'])!=546 or
           set(cache['names'])&set(val['names']) or cache['selection']!=val['selection']):
        raise ValueError('Incompatible caches or splits')
    y=targets(data)[:,[0,3,6]]
    # Sample matched ships and hard negatives equally. Retain some low-score background.
    positive=(y[:,0]>0).nonzero().flatten().cuda()
    negative=(y[:,0]==0).nonzero().flatten().cuda()
    confidence=data['x'][:,0].sigmoid().cuda()
    hard=confidence[negative].square()+.003
    samples=[cache[k].cuda() for k in ('images','boxes','neighbors')]+[y.cuda()]
    epochs=16
    model=InstanceHead().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.012,fused=True)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00006)
    start=0
    if resume:
        state=torch.load(DEST/'last.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        lr.load_state_dict(state['lr'])
        torch.cuda.set_rng_state(state['rng'])
        start=state['epoch']
    elif (DEST/'last.pt').exists():
        raise FileExistsError('Use --resume')
    print('train',len(positive),len(negative),'start',start,flush=True)
    for epoch in range(start+1,epochs+1):
        model.train()
        tic=time.monotonic()
        ids=torch.cat([positive,negative[torch.multinomial(hard,len(positive),replacement=False)]])
        losses=[]
        for i in ids[torch.randperm(len(ids),device='cuda')].split(192):
            im,b,near=augment(*(x[i] for x in samples[:3]))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,aux=model(im,b)
            loss=objective(logits,aux,samples[-1][i],near)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        lr.step()
        if epoch%4==0:
            save_atomic(model.state_dict(),DEST/f'e{epoch}.pt')
            save_atomic(infer(model,val),DEST/f'val{epoch}.pt')
        save_atomic(dict(net=model.state_dict(),opt=opt.state_dict(),lr=lr.state_dict(),
                         rng=torch.cuda.get_rng_state(),epoch=epoch),DEST/'last.pt')
        info=dict(epoch=epoch,loss=float(torch.stack(losses).mean()),seconds=time.monotonic()-tic,
                  memory_gb=torch.cuda.max_memory_allocated()/1e9)
        with (DEST/'history.jsonl').open('a') as f:
            print(json.dumps(info),file=f)
        print(info,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    torch.set_num_threads(2)
    train(p.parse_args().resume)
