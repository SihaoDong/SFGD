"""Shared VP diffusion and multiscale Harris-Laplace response."""
import torch
from torch.nn import functional as F


def alpha(t):
    return torch.exp(-0.1*t - 9.95*t.square())


def diffuse(clean, t, noise):
    a = alpha(t)
    return a.sqrt()*clean + (1-a).sqrt()*noise


def ddim(x, clean, t, s):
    a = alpha(t)
    eps = (x - a.sqrt()*clean) / (1-a).sqrt().clamp_min(1e-6)
    return diffuse(clean, s, eps)


def harris(x):
    # Discrete scale space, scale-normalized Laplacian selects the scale per pixel.
    with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
        x = x.float()
        responses, laps = [], []
        for k in (3,5,9):
            d = k//2
            y = F.avg_pool2d(x,k,1,d,count_include_pad=False)
            p = F.pad(y,(d,d,d,d),mode='replicate')
            l,r = p[:,:,d:-d,:-2*d], p[:,:,d:-d,2*d:]
            u,b = p[:,:,:-2*d,d:-d], p[:,:,2*d:,d:-d]
            dx,dy = r-l,b-u
            xx,xy,yy = F.avg_pool2d(torch.cat([dx*dx,dx*dy,dy*dy],1),k,1,d).chunk(3,1)
            score = (xx*yy-xy.square()-0.04*(xx+yy).square()).relu()
            responses.append(score / score.amax((2,3),True).clamp_min(1e-12))
            laps.append((l+r+u+b-4*y).abs())
        sel = torch.cat(laps,1).argmax(1,keepdim=True)
        response = torch.cat(responses,1).gather(1,sel)
        return response * (response == F.max_pool2d(response,3,1,1))
