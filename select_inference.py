"""Select HRSID postprocessing on validation predictions and freeze before testing."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, nms

from evaluate import metrics
from sfgd import SFGD, xyxy
from ships import Ships, collate
from yolo_metrics import yolo


def candidates(boxes, scores, threshold):
    idx = nms(boxes, scores, threshold)[:300]
    idx = idx[scores[idx] > .001]
    return torch.cat([boxes[idx], scores[idx, None]], dim=1)


def vote(views):
    """Fuse one vote per view for each seed and downweight unsupported predictions."""
    boxes = torch.cat(views)
    seeds = boxes[nms(boxes[:, :4], boxes[:, 4], .50)[:300], :4]
    if not len(seeds):
        return boxes
    coords = torch.zeros_like(seeds)
    weights = torch.zeros_like(seeds[:, 0])
    for v in views:
        if not len(v):
            continue
        iou = box_iou(seeds, v[:, :4])
        value, idx = ((iou >= .5)*v[:, 4]).max(dim=1)
        coords += v[idx, :4]*value[:, None]
        weights += value
    return candidates(coords/weights[:, None].clamp_min(1e-6), weights/len(views), .5)


def sample_view(model, x, op):
    if op == 'flip':
        x = x.flip(3)
    elif op == 'transpose':
        x = x.transpose(2, 3)
    elif op != 'original':
        raise ValueError(f'Unsupported transform {op}')
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        b, s = model.sample(x, steps=5)
    if op == 'flip':
        b[:, :, [0, 2]] = 1-b[:, :, [2, 0]]
    elif op == 'transpose':
        b = b[:, :, [1, 0, 3, 2]]
    return torch.cat([b, s[:, :, None]], dim=-1).cpu()


def read_plan(root, checkpoint, size):
    selection = json.loads((root/'selection.json').read_text())
    if selection['checkpoint'] != checkpoint or selection['views'] != view_list(size):
        raise ValueError('Checkpoint or views changed after validation')
    return selection


def view_list(size):
    return [[size, 'original'], [size, 'flip'], [768, 'transpose']]


@torch.inference_mode()
def predict_selected(model, image, root, size, seed):
    import cv2
    checkpoint = hashlib.sha256((root/'ema.pt').read_bytes()).hexdigest()
    selection = read_plan(root, checkpoint, size)
    mode = selection['mode']
    device = next(model.parameters()).device
    outputs = []
    for scale, op in selection['views']:
        torch.manual_seed(seed)
        x = torch.as_tensor(cv2.resize(image, (scale, scale)), device=device)[None, None].float()/255
        outputs.append(sample_view(model, x, op))
        if mode != 'vote':
            break
    det = postprocess(outputs, mode)[0]
    return torch.from_numpy(det), selection['scores'][mode]['threshold']


@torch.inference_mode()
def collect(model, split, batch, views):
    """Use the same sample order and RNG initialization for each view."""
    gt, names, outputs = [], [], []
    device = next(model.parameters()).device
    for scale, op in views:
        data = Ships('HRSID', split, scale)
        loader = DataLoader(data, batch_size=batch, num_workers=4, collate_fn=collate)
        torch.manual_seed(123)
        raw = []
        for x, targets, files in loader:
            if not outputs:
                gt.extend([xyxy(g[g[:, 2]>0]).numpy() for g in targets])
                names.extend(files)
            else:
                assert list(files) == names[len(raw):len(raw)+len(files)]
            x = x.to(device).float()/255
            raw.extend(sample_view(model, x, op).unbind(0))
        outputs.append(raw)
        print(split, scale, op, len(raw), flush=True)
    return names, gt, outputs


def postprocess(outputs, mode):
    if mode == 'vote':
        return [vote([candidates(r[:, :4], r[:, 4], .65) for r in rows]).numpy()
                for rows in zip(*outputs)]
    return [candidates(r[:, :4], r[:, 4], float(mode)).numpy() for r in outputs[0]]


def score(gt, pred, names, root, name, size):
    result = dict(yolo=yolo(gt, pred, size), coco=metrics(gt, pred, size))
    audit = Path('runs/HRSID_audit.json')
    if audit.exists():
        exclude = json.loads(audit.read_text())['overlap']
        tg, p = zip(*[(a, b) for a, b, fname in zip(gt, pred, names) if fname not in exclude])
        result['yolo_no_train_overlap'] = yolo(tg, p, size)
    result.update(size=size, steps=5, conf=.001, mode=name)
    file = root/f'final_{name.replace(".", "_")}'
    file.with_suffix('.json').write_text(json.dumps(result, indent=2))
    with file.with_suffix('.jsonl').open('w') as f:
        for a, b, fname in zip(gt, pred, names):
            print(json.dumps(dict(file=fname, gt=a.tolist(), pred=b.tolist())), file=f)
    print(name, result['yolo'], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, default=Path('runs/hrsid_opt'))
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--test', action='store_true')
    args = p.parse_args()
    root = args.run
    cfg = json.loads((root/'config.json').read_text())
    assert cfg['holdout'] and cfg['dataset'] == 'HRSID'
    size = cfg['size']
    views = view_list(size)
    torch.set_num_threads(2)
    model = SFGD(False, cfg['proposals'])
    path = root/'ema.pt'
    checkpoint = hashlib.sha256(path.read_bytes()).hexdigest()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.cuda().to(memory_format=torch.channels_last).eval()
    plan = root/'selection.json'
    if not args.test:
        names, gt, outputs = collect(model, 'validation', args.batch, views)
        scores = {}
        for mode in ('0.7', '0.55', '0.45', 'vote'):
            scores[mode] = yolo(gt, postprocess(outputs, mode), size)
            print(mode, scores[mode], flush=True)
        best = max(scores, key=lambda k: scores[k]['map50'])
        plan.write_text(json.dumps(dict(checkpoint=checkpoint, batch=args.batch, views=views,
                                        scores=scores, mode=best), indent=2))
    else:
        selection = read_plan(root, checkpoint, size)
        if selection['batch'] != args.batch:
            raise ValueError('Batch size changed after validation')
        mode = selection['mode']
        names, gt, outputs = collect(model, 'test', args.batch, views if mode=='vote' else views[:1])
        for choice in dict.fromkeys(['0.7', mode]):
            score(gt, postprocess(outputs, choice), names, root, choice, size)


if __name__ == '__main__':
    main()
