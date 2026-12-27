"""Check candidate coverage and measure test P/R at validation-selected confidence."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from multiscale import recall_by_size
from yolo_metrics import BaseValidator, box_iou


def load_predictions(path):
    gt, pred, names = [], [], []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            gt.append(np.asarray(row['gt'], dtype='f').reshape(-1, 4))
            pred.append(np.asarray(row['pred'], dtype='f').reshape(-1, 5))
            names.append(row['file'])
    return gt, pred, names


def fixed_confidence(gt, pred, size, threshold):
    validator = SimpleNamespace(iouv=torch.tensor([.50]))
    tp, total, ships = 0, 0, 0
    for g, b in zip(gt, pred):
        p = torch.from_numpy(b[b[:, 4] >= threshold])
        iou = box_iou(torch.from_numpy(g)*size, p[:, :4]*size)
        matches = BaseValidator.match_predictions(validator, torch.zeros(len(p)), torch.zeros(len(g)), iou)
        tp += int(matches.sum())
        total += len(p)
        ships += len(g)
    return dict(threshold=threshold, tp=tp, fp=total-tp, fn=ships-tp,
                p=tp/max(total, 1), r=tp/max(ships, 1), f1=2*tp/max(ships+total, 1))


def main():
    torch.set_num_threads(1)
    root = Path('runs/hrsid_opt')
    plan = json.loads((root/'selection.json').read_text())
    size = plan['views'][0][0]
    paths = {'baseline': Path(f'runs/hrsid/test_5step_{size}_nms70.jsonl')}
    for mode in ('0.7', plan['mode']):
        paths[mode] = root/f'final_{mode.replace(".", "_")}.jsonl'
    report = {}
    reference = None
    for key, path in paths.items():
        gt, pred, names = load_predictions(path)
        if reference is None:
            reference = (gt, names)
        elif names != reference[1] or any(not np.array_equal(g, h) for g, h in zip(gt, reference[0])):
            raise ValueError('The images or annotations differ between runs')
        row = dict(coverage=recall_by_size(gt, pred))
        dense = [(g, p) for g, p in zip(gt, pred) if len(g) >= 10]
        if dense:
            row['dense_images'] = len(dense)
            row['dense_coverage'] = recall_by_size(*zip(*dense))
        if key in plan['scores']:
            row['fixed'] = fixed_confidence(gt, pred, size, plan['scores'][key]['threshold'])
        report[key] = row
    (root/'diagnostics.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()
