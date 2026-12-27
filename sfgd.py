"""Approximate SFGD with image-conditioned, anchor-free proposal association."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.ops import roi_align, sigmoid_focal_loss
from diffusion import alpha, diffuse, ddim, harris


def xyxy(b):
    c,r = b[...,:2],b[...,2:]*.5
    return torch.cat([c-r,c+r],-1)


def overlap(b,g,giou=False):
    l,r = xyxy(b).chunk(2,-1)
    u,v = xyxy(g).chunk(2,-1)
    inter = (torch.minimum(r,v)-torch.maximum(l,u)).relu().prod(-1)
    union = b[...,2:].prod(-1)+g[...,2:].prod(-1)-inter
    iou = inter/union.clamp_min(1e-9)
    if not giou:
        return iou
    area = (torch.maximum(r,v)-torch.minimum(l,u)).prod(-1)
    return iou-(area-union)/area.clamp_min(1e-9)


def take(x,ids):
    return x.gather(1,ids[...,None].expand(-1,-1,x.size(-1)))


def block(i,o,k=3):
    return nn.Sequential(nn.Conv2d(i,o,k,padding=k//2,bias=False),nn.GroupNorm(8,o),nn.SiLU())


class SFS(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.reduce = block(256,c,1)
        self.local = block(c,c)
        self.wide = nn.Conv2d(c,c,5,padding=2,groups=c)
        self.mag = nn.Conv2d(c,c,1)
        self.phase = nn.Conv2d(c,c,1)
        self.cross = nn.ModuleList([nn.Conv2d(c,3*c,1) for _ in range(2)])
        self.fuse = block(2*c,2*c,1)
        self.gate = nn.Conv2d(2*c,2*c,1)

    def forward(self,x):
        x = self.reduce(x)
        y = x+self.local(x)+self.wide(x)
        z = torch.fft.rfft2(x.float(),norm='ortho')
        mag = z.abs()
        phase = z.angle()
        # Relative amplitude and phase corrections preserve the FFT layout.
        a = 1+0.5*self.mag(mag.log1p()).float().tanh()
        p = 0.5*self.phase(phase).float().tanh()
        f = torch.fft.irfft2(torch.polar(mag*a,phase+p),s=x.shape[-2:],norm='ortho').to(y.dtype)
        q,k,v = self.cross[0](y).flatten(2).chunk(3,1)
        u,r,w = self.cross[1](f).flatten(2).chunk(3,1)
        def dca(q,k,v):
            return ((q@k.transpose(1,2)/q.size(-1)**.5).softmax(-1)@v).reshape_as(y)
        h = self.fuse(torch.cat([y+dca(q,r,w),f+dca(u,k,v)],1))
        l,g = (self.gate(h).sigmoid()*h).chunk(2,1)
        return x+l+g


def pool(feature,boxes,res):
    # ROI coordinates are detached to keep gradients on the feature path.
    idx = torch.arange(len(boxes),device=boxes.device)[:,None,None].expand(-1,boxes.shape[1],1)
    rois = torch.cat([idx,xyxy(boxes.detach())*feature.shape[-1]],2).reshape(-1,5)
    return roi_align(feature.float(),rois,res,sampling_ratio=2,aligned=True)


class DIM(nn.Module):
    def __init__(self,c=64,d=128,res=7):
        super().__init__()
        self.res = res
        self.roi = nn.Sequential(block(c,32,1),nn.Flatten(),nn.Linear(32*res*res,d),nn.LayerNorm(d))
        self.time_box = nn.Sequential(nn.Linear(9,d),nn.SiLU(),nn.Linear(d,d))
        self.point = nn.Sequential(nn.Linear(res*res,d),nn.SiLU(),nn.Linear(d,d))
        self.self_attn = nn.MultiheadAttention(d,4,batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d,4,batch_first=True)
        self.dynamic = nn.Linear(d,c*8)
        self.merge = nn.Sequential(nn.Linear(8*res*res+d,d),nn.LayerNorm(d),nn.SiLU())
        self.kernel = nn.Linear(d,c+1)
        self.out = nn.Linear(d,5)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,feature,base,bt,pt,t):
        b,n,_ = bt.shape
        # At large t rely on image locations. At small t pool around the current box.
        scale = base[...,2:]
        noisy = (bt+1)*.5
        diff = ((noisy-base)/scale.repeat(1,1,2)).clamp(-.45,.45)
        ref = base + (1-t)*diff*scale.repeat(1,1,2)
        roi = pool(feature,ref,self.res)
        q = self.roi(roi).view(b,n,-1)+self.time_box(torch.cat([bt,base,t.expand(-1,n,1)],-1))
        p = self.point(pt)
        h = q+self.self_attn(q,q,q,need_weights=False)[0]
        cross = self.cross_attn(p,h,h,need_weights=False)[0]
        dynamic = self.dynamic(p).view(b*n,8,-1) @ roi.flatten(2)
        fused = h+self.merge(torch.cat([cross,dynamic.reshape(b,n,-1)],-1))
        pred = self.out(fused).float()
        box = torch.cat([base[...,:2]+pred[...,:2].tanh()*scale*.5,
                         scale*pred[...,2:4].clamp(-1,1).exp()],-1)
        kernel = self.kernel(fused).view(b*n,1,-1)
        logits = (kernel[:,:,:-1]@roi.flatten(2)+kernel[:,:,-1:]).view(b,n,-1).float()
        return box,pred[...,4],logits


@torch.no_grad()
def assign(gt,grid,stride,boxes,scores):
    # Top-k assignment using center distance, scale and detached prediction quality.
    d = (grid[None,None]-gt[:,:,None,:2]).abs()
    size = gt[:,:,None,2:]
    dist = (d/stride).amax(-1)
    scale = (size.amax(-1)/(6*stride.squeeze(-1))).clamp_min(.01).log2().abs()
    valid = (d<size*.5+stride*.25).all(-1) & (dist<2.5) & (scale<2.5) & (size[...,0]>0)
    iou = overlap(boxes[:,None],gt[:,:,None])
    cost = dist+.7*scale-3*iou-scores[:,None].sigmoid()
    cost.masked_fill_(~valid,1e5)
    vals,idx = cost.topk(9,-1,largest=False)
    match = torch.full_like(cost,1e5).scatter_(-1,idx,vals)
    val,j = match.min(1)
    return take(gt,j),val<1e4


def losses(box,score,gt,fg):
    norm = fg.sum().clamp_min(1)
    iou = overlap(box,gt,True)
    cls = sigmoid_focal_loss(score,fg.float(),alpha=.5,gamma=2,reduction='sum')/norm
    reg = ((2*(1-iou)+(box-gt).abs().sum(-1))*fg).sum()/norm
    return cls,reg


class SFGD(nn.Module):
    def __init__(self,pretrained=True,n=300,c=64):
        super().__init__()
        self.n = n
        self.backbone = fasterrcnn_resnet50_fpn_v2(weights='DEFAULT' if pretrained else None,
                                                   weights_backbone=None).backbone
        for name,param in self.backbone.body.named_parameters():
            param.requires_grad_(name.startswith(('layer2','layer3','layer4')))
        self.sfs = SFS(c)
        self.tower = nn.Sequential(block(c,c),block(c,c),block(c,c),nn.Conv2d(c,5,3,padding=1))
        nn.init.normal_(self.tower[-1].weight,std=.01)
        nn.init.zeros_(self.tower[-1].bias)
        self.tower[-1].bias.data[4] = -4
        self.mask = block(c,c)
        self.dim = DIM(c)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def encode(self,x):
        features = self.backbone((x-self.mean)/self.std)
        pyr = [self.sfs(f) for f in features.values()]
        mask = self.mask(pyr[0]+F.interpolate(pyr[1],size=pyr[0].shape[-2:],mode='nearest'))
        preds,grids,strides = [],[],[]
        for f in pyr:
            s = f.shape[-1]
            r = (torch.arange(s,device=x.device)+.5)/s
            grid = torch.stack(torch.meshgrid(r,r,indexing='xy'),-1).reshape(-1,2)
            grids.append(grid)
            strides.append(torch.full_like(grid[:,:1],1/s))
            preds.append(self.tower(f).flatten(2))
        grid = torch.cat(grids)
        stride = torch.cat(strides)
        raw = torch.cat(preds,2).transpose(1,2).float()
        boxes = torch.cat([grid+raw[...,:2]*stride,6*stride*raw[...,2:4].clamp(-3,3).exp()],-1)
        return mask,grid,stride,boxes,raw[...,4]

    def forward(self,x,gt):
        mask,grid,stride,boxes,scores = self.encode(x)
        target,fg = assign(gt,grid,stride,boxes,scores)
        cls,reg = losses(boxes,scores,target,fg)
        ids = (fg.float()+scores.detach().sigmoid()).topk(self.n).indices
        base = take(boxes.detach(),ids)
        score = scores.gather(1,ids)
        pos = fg.gather(1,ids)
        clean = torch.where(pos[...,None],take(target,ids),base)
        # Project the GT-restricted point mask into each positive instance's ROI.
        points = (harris(x)>.1).float()
        points = F.max_pool2d(points,3,1,1)
        label = pool(points,clean,7).view(len(x),self.n,-1)*pos[...,None]
        t = torch.rand(len(x),1,1,device=x.device)
        bt = diffuse(clean*2-1,t,torch.randn_like(clean))
        pt = diffuse(label*2-1,t,torch.randn_like(label))
        pred,delta,logits = self.dim(mask,base,bt,pt,t)
        rc,rr = losses(pred,score+delta,clean,pos)
        m = logits.sigmoid()
        dice = 1-(2*(m*label).sum(-1)+1e-4)/((m.square()+label.square()).sum(-1)+1e-4)
        has_points = label.sum(-1)>0
        point = (dice*has_points).sum()/has_points.sum().clamp_min(1)
        return torch.stack([cls,reg,rc,rr,point])

    @torch.no_grad()
    def sample(self,x,steps=5):
        mask,_,_,boxes,scores = self.encode(x)
        score,ids = scores.topk(self.n)
        base = take(boxes,ids)
        bt = torch.randn_like(base)
        pt = torch.randn(*bt.shape[:2],49,device=x.device)
        for j in range(steps,0,-1):
            t = x.new_full((len(x),1,1),j/steps)
            s = torch.full_like(t,(j-1)/steps)
            pred,delta,logits = self.dim(mask,base,bt,pt,t)
            bt = ddim(bt,2*pred-1,t,s)
            pt = ddim(pt,2*logits.sigmoid()-1,t,s)
        return xyxy((bt+1)*.5).clamp(0,1),(score+delta).sigmoid()
