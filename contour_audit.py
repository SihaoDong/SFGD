"""Audit COCO HRSID annotations against image identities and converted horizontal boxes."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np


def load_coco(path):
    data=json.loads(path.read_bytes())
    names={im['id']:Path(im['file_name']).stem for im in data['images']}
    assert len(set(names.values()))==len(names)==len(data['images'])
    out={k:[] for k in names.values()}
    for a in data['annotations']:
        out[names[a['image_id']]].append(a)
    return out


def audit(path,parts):
    coco=load_coco(path)
    mirror={}
    for part in parts:
        for row in pq.read_table(f'data/hr_{part}.parquet').to_pylist():
            key=Path(row['image']['path']).stem
            assert key not in mirror
            mirror[key]=row['objects']['bbox']
    mismatches=[]
    for k in coco.keys() & mirror.keys():
        ref=Counter(tuple(a['bbox']) for a in coco[k])
        obs=Counter(map(tuple,mirror[k]))
        if obs!=ref:
            mismatches.append((k,list((ref-obs).elements())[:1],list((obs-ref).elements())[:1]))
    stats=Counter()
    for records in coco.values():
        for ann in records:
            if not ann['segmentation']:
                stats['missing_polygon']+=1
                continue
            poly=np.concatenate([np.array(v).reshape(-1,2) for v in ann['segmentation']])
            stats[str(tuple((np.r_[poly.min(0),np.ptp(poly,axis=0)]-ann['bbox']).astype(int)))]+=1
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),images=len(coco),
                boxes=sum(map(len,coco.values())),different_names=len(coco.keys()^mirror.keys()),
                different_boxes_images=len(mismatches),examples=sorted(mismatches)[:2],
                polygon_bbox_differences=stats.most_common(6))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    folder=cli.parse_args().folder
    print(json.dumps({path.name:audit(path,['train','validation'] if split=='train' else ['test'])
                      for split in ('train','test') for path in sorted(folder.glob('*'+split+'.json'))},indent=2))
