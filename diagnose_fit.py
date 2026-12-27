"""Compare the final detector on an unaugmented training sample and the saved test split."""
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import evaluate
from ships import Ships
from sfgd import SFGD

if __name__ == '__main__':
    root = Path('runs/hrsid')
    cfg = json.loads((root/'config.json').read_text())
    model = SFGD(False, cfg['proposals'])
    model.load_state_dict(torch.load(root/'ema.pt', map_location='cpu', weights_only=True))
    model.cuda().to(memory_format=torch.channels_last)
    data = Ships('HRSID','full',cfg['size'],augment=False)
    ids = np.random.default_rng(731).choice(len(data), 960, replace=False)
    data.items = [data.items[i] for i in ids]
    report = evaluate(model,data,batch=12,steps=5,nms_iou=.7)
    report['subset_seed'] = 731
    (root/'train_sample.json').write_text(json.dumps(report,indent=2))
    print(report)
