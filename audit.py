"""Check byte-identical images across partitions before interpreting AP."""
import hashlib
from pathlib import Path
import argparse
import json
from ships import records


def audit(name):
    train = {}
    test = {}
    dup = {}
    for split,partition in [('full',train),('test',test)]:
        for f,_ in records(name,split):
            h = hashlib.sha256(f.read_bytes()).hexdigest()
            partition.setdefault(h,[]).append(f.name)
            if split=='test' and h in train:
                dup[f.name] = train[h]
    return dict(train_unique=len(train),test_unique=len(test),overlap=dup)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset',choices=['SSDD','HRSID'])
    name = parser.parse_args().dataset
    Path("runs").mkdir(exist_ok=True)
    result = audit(name)
    Path(f'runs/{name}_audit.json').write_text(json.dumps(result,indent=2))
    print(name,len(result['overlap']))
