"""Run SGID and/or SFGD on one grayscale or RGB image."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torchvision.ops import nms
from sfgd import SFGD


@torch.inference_mode()
def predict(source,out,detector=None,sgid=None,threshold=None,seed=123,steps=5,selected=False):
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    image = cv2.imread(str(source),0)
    if image is None:
        raise ValueError(source)
    h,w = image.shape
    cfg = json.loads((detector/'config.json').read_text()) if detector else None
    size = cfg['size'] if cfg else None
    x = cv2.resize(image,(size,size)) if size else image
    x = torch.as_tensor(x,device=device)[None,None].float()/255
    out.mkdir(parents=True,exist_ok=True)
    def load(model,path):
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return model.to(device).eval()
    if sgid:
        from sgid import SGID
        denoiser = load(SGID(),sgid)
        x = denoiser.sample(x)
        clean = (x[0,0].cpu().numpy()*255).round().astype(np.uint8)
        cv2.imwrite(str(out/'sgid.png'),cv2.resize(clean,(w,h)))
    if detector:
        net = load(SFGD(False,cfg['proposals']),detector/'ema.pt')
        if selected:
            from select_inference import predict_selected
            dets,default = predict_selected(net,image,detector,size,seed)
            boxes,scores = dets[:,:4],dets[:,4]
        else:
            boxes,scores = net.sample(x,steps)
            keep = nms(boxes[0],scores[0],.7)
            boxes,scores = boxes[0,keep],scores[0,keep]
            default = .8
        keep = scores >= (default if threshold is None else threshold)
        scaled = boxes[keep]*boxes.new_tensor([w,h,w,h])
        det = []
        preview = cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        for box,s in zip(scaled.tolist(),scores[keep].tolist()):
            det.append(dict(xyxy=box,score=s))
            l,t,r,b = map(round,box)
            cv2.rectangle(preview,(l,t),(r,b),(0,206,255),2)
            cv2.putText(preview,f'{s:.2f}',(l,max(12,t-4)),cv2.FONT_HERSHEY_SIMPLEX,
                        .44,(0,206,255),1,cv2.LINE_AA)
        (out/'ships.json').write_text(json.dumps(det,indent=2))
        cv2.imwrite(str(out/'ships.png'),preview)
        print(len(det),'ships')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,default=Path('runs/demo'))
    p.add_argument('--detector',type=Path)
    p.add_argument('--sgid',type=Path)
    p.add_argument('--threshold',type=float)
    p.add_argument('--selected',action='store_true',help='Use the validated HRSID inference plan')
    p.add_argument('--steps',type=int,default=5)
    p.add_argument('--seed',type=int,default=123)
    args = p.parse_args()
    if not args.detector and not args.sgid:
        p.error('Select --detector, --sgid or both')
    if args.selected and (not args.detector or args.sgid or args.steps != 5):
        p.error('--selected requires a detector, five steps and the original SAR image')
    predict(**vars(args))
