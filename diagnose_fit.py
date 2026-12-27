"""Evaluate a fixed random subset of unaugmented HRSID training images."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import evaluate
from ships import Ships
from sfgd import SFGD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/hrsid'))
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--size', type=int)
    parser.add_argument('--train-only', action='store_true',
                        help='Use the same 3,096-image pool for both HRSID recipes.')
    args = parser.parse_args()
    root = args.run
    cfg = json.loads((root/'config.json').read_text())
    if cfg['dataset'] != 'HRSID':
        raise ValueError('This diagnostic expects an HRSID model')
    model = SFGD(False, cfg['proposals'])
    model.load_state_dict(torch.load(root/'ema.pt', map_location='cpu', weights_only=True))
    model.cuda().to(memory_format=torch.channels_last)
    split = 'train' if args.train_only or cfg.get('holdout') else 'full'
    size = args.size or cfg['size']
    data = Ships('HRSID', split, size, augment=False)
    ids = np.random.default_rng(731).choice(len(data), 960, replace=False)
    data.items = [data.items[i] for i in ids]
    report = evaluate(model, data, batch=args.batch, steps=5, nms_iou=.7)
    report.update(subset_seed=731, split=split, batch=args.batch)
    suffix = f'_{split}_{size}' if args.train_only or args.size else ''
    (root/f'train_sample{suffix}.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()
