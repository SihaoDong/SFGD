"""Re-evaluate frozen predictions on native integer boxes with two COCO area conventions."""
import argparse
import contextlib
import io
import json
from collections import Counter
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from dense_froc import records


def assemble(source,predictions):
    ref=json.loads(source.read_bytes())
    image_ids={Path(i['file_name']).stem:i['id'] for i in ref['images']}
    if len(image_ids)!=1962 or len(ref['annotations'])!=5922:
        raise ValueError('Expected native HRSID test annotations')
    labels={i:[] for i in image_ids.values()}
    for j,a in enumerate(ref['annotations'],1):
        # COCOeval reserves zero as the sentinel for an unmatched annotation.
        a['id']=j
        if a['iscrowd'] or a['category_id']!=1:
            raise ValueError('Expected one ship class and no crowd labels')
        labels[a['image_id']].append(tuple(a['bbox']))
    det=[]
    seen=set()
    counts=Counter()
    for row in records(predictions):
        i=image_ids[Path(row['file']).stem]
        if i in seen:
            raise ValueError('Duplicated image')
        seen.add(i)
        g=np.array(row['gt'],dtype='f').reshape(-1,4)
        b=np.rint(g*800).astype(int)
        b[:,2:]-=b[:,:2]
        if sorted(map(tuple,b))!=sorted(labels[i]):
            raise ValueError('Native box mismatch')
        exact=b[:,2:].prod(1)<1024
        prev=((g[:,2:]-g[:,:2]).prod(1)**.5*800)<32
        counts.update(exact_small=int(exact.sum()),float_small=int(prev.sum()),
                      changed=int((prev!=exact).sum()),dense_changed=int((prev!=exact).sum()) if len(g)>=10 else 0)
        for l,t,r,bottom,s in row['pred']:
            det.append(dict(image_id=i,category_id=1,bbox=[800*l,800*t,800*(r-l),800*(bottom-t)],score=s))
    if len(seen)!=len(image_ids):
        raise ValueError('Incomplete evaluation')
    return ref,det,dict(counts)


def measure(ref,det,box_area):
    dataset=dict(ref)
    if box_area:
        dataset['annotations']=[dict(a,area=a['bbox'][2]*a['bbox'][3]) for a in ref['annotations']]
    area=np.array([a['area'] for a in dataset['annotations']])
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO()
        gt.dataset=dataset
        gt.createIndex()
        ev=COCOeval(gt,gt.loadRes(det),'bbox')
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    # Greedy matches at IoU .50, up to 100 detections per image.
    tp=n=0
    for e in ev.evalImgs[:len(ref['images'])]:
        if e is None:
            continue
        keep=np.asarray(e['dtScores'])>=.25
        n+=int(keep.sum())
        tp+=int((e['dtMatches'][0,keep]>0).sum())
    return dict(zip(('ap','ap50','ap75','ap_small','ap_medium','ap_large'),map(float,ev.stats[:6])),
                tp25=tp,fp25=n-tp,p25=tp/max(1,n),r25=tp/len(area),
                area_bins_strict=[int((area<1024).sum()),int(((area>=1024)&(area<9216)).sum()),
                                  int((area>=9216).sum())])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('test_annotations',type=Path)
    cli.add_argument('runs',nargs='+',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    summary={}
    for run in args.runs:
        gt,dt,counts=assemble(args.test_annotations,run/'test.jsonl')
        result=dict(check=counts,box=measure(gt,dt,True),annotation=measure(gt,dt,False))
        if abs(result['box']['ap']-result['annotation']['ap'])>1e-9:
            raise ValueError('Area convention changed overall AP')
        summary[str(run)]=result
        print(run,result,flush=True)
    args.out.write_text(json.dumps(summary,indent=2))
