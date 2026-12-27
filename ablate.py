"""Inference-only controls on an unchanged, jointly trained network."""
from pathlib import Path
import torch
from sfgd import SFGD,take,xyxy
from evaluate import evaluate
from ships import Ships


class Control(SFGD):
    def sample(self,x,steps=5):
        if steps:
            return super().sample(x,steps)
        _,_,_,boxes,scores = self.encode(x)
        scores,ids = scores.topk(self.n)
        return xyxy(take(boxes,ids)).clamp(0,1),scores.sigmoid()


if __name__=='__main__':
    model = Control(False)
    root = Path('runs/ssdd')
    model.load_state_dict(torch.load(root/'ema.pt',map_location='cpu',weights_only=True))
    model.cuda().to(memory_format=torch.channels_last)
    data = Ships('SSDD','test',384)
    for n in [0,1]:
        print(evaluate(model,data,steps=n,save=root/f'test_{n}step_nms70',nms_iou=.7))
