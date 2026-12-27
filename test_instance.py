"""Local verification tests independent of trained weights and HRSID data."""
import unittest
import numpy as np
import torch
from instance_data import prepare_frames
from instance_head import InstanceHead,center_targets,augment,objective
from quality_test import verify_instances
from pair_rank import sample_pairs,paired_scores
from quality_features import eligible_indices


class TestVerifier(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(57)
        self.img=np.zeros((800,800),np.uint8)
        self.img[105:112,74:89]=255
        self.row=torch.tensor([[74.,105.,89.,112.,400.],[0.,0.,9.,9.,70.]])/800
        self.ids=[eligible_indices(self.row)]

    def test_center_alignment(self):
        d=prepare_frames([self.img],[self.row],self.ids,[self.row[:,:4]])
        x,b,g=augment(d['images'],d['boxes'],d['neighbors'])
        y,xloc=(x[0,0]>.5).nonzero(as_tuple=True)
        actual=torch.tensor([xloc.min(),y.min(),xloc.max()+1,y.max()+1]).float()
        torch.testing.assert_close(b[0],actual)
        torch.testing.assert_close(b,g[:,0])
        t=center_targets(g)
        self.assertTrue((t.amax((1,2))>.4).all())
        self.assertTrue((center_targets(torch.zeros_like(g))==0).all())
        model=InstanceHead()
        logits,aux=model(x,b)
        loss=objective(logits,aux,torch.ones_like(logits),g)
        loss.backward()
        self.assertGreater(model.center[-1].weight.grad.abs().sum().item(),0)
        self.assertGreater(model.head[-1].weight.grad.abs().sum().item(),0)

    def test_inference_without_labels(self):
        choice=dict(params=dict(step=.5,localization=1.))
        empty=np.zeros((0,5),dtype='f')
        predictions=verify_instances(InstanceHead(),choice,[self.img,self.img],[self.row,empty])
        self.assertEqual(predictions[1].shape,(0,5))
        self.assertEqual(sorted(map(tuple,predictions[0][:,:4])),sorted(map(tuple,self.row[:,:4].numpy())))

    def test_pairs(self):
        y=torch.tensor([[1.]*10,[0.]*10])
        a,b=sample_pairs(dict(ids=self.ids,gt=[self.row[:,:4]]),torch.zeros(2,38),y,32,True)
        self.assertTrue((a==0).all() and (b==1).all())
        pred=paired_scores([self.row],self.ids,torch.zeros(2,10),.4)
        np.testing.assert_allclose(pred[0],self.row.numpy(),atol=1e-6)


if __name__=='__main__':
    unittest.main()
