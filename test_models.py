import unittest
import torch
import numpy as np
from diffusion import diffuse,ddim,harris
from sfgd import SFGD
from evaluate import metrics
from yolo_metrics import yolo


class TestModels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        torch.set_num_threads(2)

    def test_ddim(self):
        x = torch.randn(4,10,4)
        t = torch.rand(4,1,1)
        eps = torch.randn_like(x)
        z = diffuse(x,t,eps)
        torch.testing.assert_close(ddim(z,x,t,t*.2),diffuse(x,t*.2,eps))
        torch.testing.assert_close(ddim(z,x,t,0*t),x)

    def test_sfgd(self):
        model = SFGD(False,n=24)
        x = torch.rand(2,1,96,96)
        gt = torch.tensor([[[.5,.5,.6,.5]],[[0.,0.,0.,0.]]])
        loss = model(x,gt)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        for part in [model.sfs.phase,model.sfs.mag,model.dim.kernel,model.dim.cross_attn,model.dim.dynamic]:
            self.assertGreater(sum(p.grad.abs().sum() for p in part.parameters()),0.)
        model.eval()
        box,score = model.sample(x,5)
        self.assertEqual(box.shape,(2,24,4))
        self.assertTrue(torch.isfinite(score).all())

    def test_eval(self):
        g = np.array([[.2,.2,.4,.4]],dtype='f')
        p = np.array([[.2,.2,.4,.4,.9],[.2,.2,.4,.4,.8]],dtype='f')
        self.assertGreater(yolo([g],[p],384)['map50'],.99)
        self.assertAlmostEqual(metrics([g],[p],384)['ap50'],1)
        self.assertEqual(yolo([g],[p[:0]],384)['map50'],0)


if __name__=='__main__':
    unittest.main()
