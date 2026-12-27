import unittest
import numpy as np
import torch
from dense_infer import proposals
from dense_train import aligned_crop, CrowdBatches
from dense_policy import consolidate
from dense_roi import EdgeHead, adjust, batch_loss
from dense_eval import coverage
from crowd_threshold import threshold_for_image
from crowd_recall import matched_truth


class TestDense(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(102)

    def test_rare_ship_survives(self):
        boxes = torch.tensor([.2,.2,.03,.04]).repeat(1,500,1)
        boxes[:,450,0] = .8
        logits = torch.linspace(4,1,500).unsqueeze(0)
        old = proposals(boxes,logits)[0]
        new,confidence,raw = proposals(boxes,logits,True)
        self.assertEqual(old.shape,new.shape)
        self.assertEqual(int((old[0,:,0]>.7).sum()),0)
        self.assertEqual(int((new[0,:,0]>.7).sum()),1)
        self.assertAlmostEqual(float(confidence[0,1]),float(logits[0,450]))
        self.assertEqual(len(consolidate(raw[0])),2)

    def test_vote_does_not_merge_neighbors(self):
        boxes = torch.tensor([[.1,.1,.2,.2,.9],[.11,.1,.21,.2,.8],
                              [.2,.1,.3,.2,.7],[.7,.8,.7,.9,.3]])
        out = consolidate(boxes)
        self.assertEqual(len(out),2)
        self.assertTrue(.1<float(out[0,0])<.11)
        torch.testing.assert_close(out[1],boxes[2])
        self.assertEqual(len(consolidate(boxes[:0])),0)
        self.assertEqual(coverage([boxes[[0,2],:4]],[out])[0][1],0)

    def test_integer_crop_alignment(self):
        img = np.zeros((800,800),np.uint8)
        img[250:270,390:410] = 255
        boxes = np.array([[.5,.325,.025,.025]],dtype='f')
        for s in (384,800):
            for seed in range(10):
                x,b=aligned_crop(img,boxes,s,np.random.default_rng(seed))
                if len(b):
                    y,xid=np.nonzero(x[0].numpy()>100)
                    np.testing.assert_allclose([xid.mean()+.5,y.mean()+.5],s*b[0,:2],atol=.001)
        _,g = aligned_crop(img,boxes[:0],384,np.random.default_rng(0))
        self.assertEqual(tuple(g.shape),(0,4))

    def test_repeat_and_resume(self):
        sampler=CrowdBatches(np.array([2,9,10,115]),4,66,12)
        sampler.epoch=6
        self.assertEqual(list(sampler),list(sampler))
        counts=np.bincount([i for batch in sampler for i,*_ in batch])
        np.testing.assert_array_equal(counts,[1,1,4,4])

    def test_recall_counts_one_ship_once(self):
        g = np.array([[.1,.1,.3,.3],[.5,.5,.6,.6]],dtype='f')
        p = np.array([[.1,.1,.3,.3,.85],[.11,.1,.3,.3,.7],[.5,.5,.6,.6,.4]],dtype='f')
        matches, extra = matched_truth(g,p,.5,800)
        self.assertEqual(matches.tolist(),[True,False])
        self.assertEqual(extra,1)
        self.assertEqual(matched_truth(g,p,.35,800)[0].sum(),2)

    def test_crowd_rule_only_uses_strong_detections(self):
        rule = dict(minimum=6,base=.46,crowd=.40)
        scores = np.array([.6]*5+[.455]*9)
        self.assertEqual(threshold_for_image(scores,rule),.46)
        scores[6] = .51
        self.assertEqual(threshold_for_image(scores,rule),.40)

    def test_equal_fp_budget(self):
        import json
        import tempfile
        from pathlib import Path
        from dense_froc import froc
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'predictions.jsonl'
            gt = [[i*.08,.2,i*.08+.02,.22] for i in range(10)]
            row = dict(gt=gt,pred=[gt[0]+[.9],gt[0]+[.8],gt[1]+[.7]])
            path.write_text(json.dumps(row))
            report = froc(path)
            self.assertEqual(report['points']['0.5']['hits'],1)
            self.assertEqual(report['points']['1']['hits'],2)
            row['pred'] = []
            path.write_text(json.dumps(row))
            self.assertEqual(froc(path)['points']['1']['hits'],0)

    def test_roi_head(self):
        head=EdgeHead()
        x=torch.randint(0,256,(4,1,56,56),dtype=torch.uint8)
        b=torch.tensor([[.3,.4,.4,.45]]).repeat(4,1)
        loss=batch_loss(head,x,b,b,torch.tensor([0.,0.,1.,1.]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(head.output[-1].weight.grad.abs().sum()),0)
        row=torch.tensor([[.1,.2,.4,.5,.8],[.7,.7,.8,.8,.04]])
        np.testing.assert_allclose(adjust(row,torch.zeros(1,5),.5,0.),row.numpy())


if __name__=='__main__':
    unittest.main()
