"""Copy a locked inference plan to its fixed-schedule train+validation refit."""
import argparse
import json
import shutil
from pathlib import Path
from dense_infer import digest


def finalize(base, dst):
    cfg = json.loads((dst/'config.json').read_text())
    plan = json.loads((base/'plan.json').read_text())
    if cfg['holdout'] or not cfg.get('refit') or digest(Path(cfg['init']))!=plan['sha']:
        raise ValueError('Expected refitting from the selected checkpoint')
    history = [json.loads(l) for l in (dst/'history.jsonl').read_text().splitlines()]
    if len(history)!=cfg['epochs'] or any('validation' in x for x in history):
        raise ValueError('Incomplete or changed fixed schedule')
    if 'edge_sha' in plan:
        shutil.copyfile(base/'edge.pt',dst/'edge.pt')
    plan['initial_sha'] = plan['sha']
    plan['sha'] = digest(dst/'ema.pt')
    plan['refit'] = True
    plan['validation_source'] = 'Before full-data refitting. Threshold carried over unchanged.'
    (dst/'plan.json').write_text(json.dumps(plan,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    finalize(args.base,args.destination)
