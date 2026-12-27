"""Fine-tune the dense detector by ranking one strong match per ship above hard background."""
import argparse
import torch
from torch.nn import functional as F
from sfgd import overlap,take


def ship_loss(boxes,scores,gt,assignment,positive):
    # Hard negative mining never uses proposals that substantially cover any ship.
    with torch.no_grad():
        neg_scores,neg_ids=scores.masked_fill(positive,-1e4).topk(min(96,scores.size(1)),1)
        nearby=overlap(take(boxes,neg_ids)[:,:,None],gt[:,None]).amax(-1)
        background=(nearby<.30)&(neg_scores>-1e3)
        neg_idx=neg_scores.masked_fill(~background,-1e4).argmax(1,keepdim=True)
        hard_id=neg_ids.gather(1,neg_idx)
        # Keep a single assigned hypothesis for each object. Repeated easy matches
        # on large objects should not outweigh a small ship with only one match.
        iou=overlap(boxes,take(gt,assignment))
        quality=(iou+.2*scores.sigmoid()).masked_fill(~positive,-1)
        best=scores.new_full(gt.shape[:2],-1)
        best.scatter_reduce_(1,assignment,quality,reduce='amax')
        ids=torch.arange(scores.size(1),device=scores.device).expand_as(assignment)
        winner=torch.full(gt.shape[:2],scores.size(1),device=scores.device,dtype=torch.long)
        winner.scatter_reduce_(1,assignment,ids.masked_fill(quality!=best.gather(1,assignment),scores.size(1)),
                               reduce='amin')
        valid=(gt[:,:,2]>0)&(best>0)&background.any(1,keepdim=True)
        winner.clamp_max_(scores.size(1)-1)
        reliable=iou.gather(1,winner).clamp(0,1)
        weight=valid*(.2+.8*((reliable-.25)/.3).clamp(0,1))
        weight*=1+.5*(gt[:,:,2:4].prod(-1).sqrt()<.04)
    pos=scores.gather(1,winner)
    neg=scores.gather(1,hard_id)
    penalty=.5*F.softplus((.65-pos+neg)*2)
    return (weight*penalty).sum()/weight.sum().clamp_min(1)


if __name__=='__main__':
    from hrsid_opt import train
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',default='runs/ship_margin')
    cli.add_argument('--init',default='runs/single/ema.pt')
    cli.add_argument('--epochs',type=int,default=4)
    cli.add_argument('--interval',type=int,default=2)
    cli.add_argument('--size',type=int,default=800)
    cli.add_argument('--batch',type=int,default=20)
    cli.add_argument('--seed',type=int,default=319)
    cli.add_argument('--lr',type=float,default=.000045)
    cli.add_argument('--ship-margin',type=float,default=.10)
    cli.add_argument('--resume',action='store_true')
    train(cli.parse_args(),crowd=True)
