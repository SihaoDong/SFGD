"""Unit checks for candidate quality ranking and data separation."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from dense_infer import digest
from miss_audit import audit
from pixel_head import PixelHead
from quality_features import extract
from quality_rank import Ranker,targets,rerank,eligible
from quality_test import load_ranker


class QualityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.img=np.zeros((800,800),np.uint8)
        self.rows=torch.tensor([[.00,.01,.02,.03,.6],[.14,.25,.18,.29,.32],
                                [.12,.12,.24,.34,.15],[.2,.3,.21,.35,.02]])

    def test_native(self):
        net=PixelHead().eval()
        x,ids=extract(net,[self.img,self.img],[self.rows,self.rows[:0]])
        self.assertEqual(x.shape,(2,38))
        self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(ids[0].tolist(),[0,1])
        self.assertEqual(len(ids[1]),0)
        torch.testing.assert_close(x[:,0].sigmoid(),self.rows[:2,4])
        logits=Ranker(38).eval()(x.clone()).detach()
        pred=rerank([self.rows,self.rows[:0]],ids,logits,.5,.5)
        self.assertEqual(pred[1].shape,(0,5))
        self.assertEqual(sorted(map(tuple,pred[0][:,:4])),sorted(map(tuple,self.rows[:,:4].numpy())))
        self.assertTrue((np.diff(pred[0][:,4])<=0).all())

    def test_empty_and_excluded(self):
        x,ids=extract(None,[self.img],[self.rows[2:]])
        self.assertIsNone(x)
        np.testing.assert_array_equal(rerank([self.rows[2:]],ids,None,.5,.5)[0],self.rows[2:])

    def test_target(self):
        y=targets(dict(rows=[self.rows]*2,gt=[self.rows[:1,:4],torch.empty(0,4)],
                       ids=[torch.arange(2),torch.arange(2)]))
        self.assertEqual(y.sum(1).tolist(),[10,0,0,0])

    def test_miss_categories(self):
        gt=torch.tensor([[i/15,.1,i/15+.02,.12] for i in range(10)])
        row=torch.cat([gt[:8],torch.ones(8,1)],1)
        row[-1,4]=.3
        raw=torch.cat([gt[:9],torch.ones(9,1)],1)
        counts=audit([gt],[row.numpy()],.5,[raw])['counts']
        self.assertEqual(dict(counts),dict(matched=7,below_threshold=1,lost_after_proposals=1,no_raw_iou50=1))

    def test_selection(self):
        def report(ap,hits):
            return dict(yolo=dict(map50=ap,map50_95=.71),
                        dense=dict(points={'1':dict(hits=hits,recall=hits/10)}))
        self.assertFalse(eligible(report(.94,7),report(.93,9)))
        self.assertFalse(eligible(report(.94,7),report(.95,7)))
        self.assertTrue(eligible(report(.94,7),report(.94,8)))

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            (path/'selection.json').write_text('{}')
            torch.save(Ranker(9).state_dict(),path/'geometry.pt')
            winner=dict(model='geometry',eligible=True,sha=digest(path/'geometry.pt'))
            plan=dict(selection=digest(path/'selection.json'),winner=winner)
            (path/'plan.json').write_text(json.dumps(plan))
            model,_=load_ranker(path,path)
            self.assertFalse(model.training)
            (path/'selection.json').write_text('changed')
            with self.assertRaises(ValueError):
                load_ranker(path,path)


if __name__=='__main__':
    unittest.main()
