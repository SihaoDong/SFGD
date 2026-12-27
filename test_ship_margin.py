"""Check hard-negative selection and coverage of small adjacent ships."""
import unittest
import numpy as np
from dense_uncertainty import curves
import torch
from hrsid_opt import match
from ship_margin import ship_loss


class MarginTests(unittest.TestCase):
    def test_group_resampling_keeps_score_ties(self):
        gt=[[i*.08,0,i*.08+.01,.02] for i in range(10)]
        blank=[.9,.1,.93,.13,.8]
        # Two false alarms tie with a true detection. A one-image budget of
        # one cannot take a fraction of that score group.
        one=dict(gt=gt,pred=[gt[0]+[.8],blank,blank])
        other=dict(gt=gt,pred=[gt[1]+[.95]])
        weights=np.array([[1,1],[2,0],[0,2]])
        out=curves([one,other],np.array([0,1]),weights,np.array([.5,1,2]))
        np.testing.assert_allclose(out,[[.05,.10,.10],[0.,0.,.1],[.1,.1,.1]])

    def test_one_per_ship(self):
        g=torch.tensor([[[.2,.4,.02,.01],[.23,.4,.01,.02]]])
        # Two assigned duplicates, an adjacent target, an unassigned near match,
        # a genuine high-scoring background candidate and another weak distractor.
        boxes=torch.cat([g[:,:1],g,g[:,:1],g+.4],1)
        scores=torch.tensor([[1.,.8,-.2,2.,.4,.1]],requires_grad=True)
        assignment=torch.tensor([[0,0,1,0,0,0]])
        positive=torch.tensor([[True,True,True,False,False,False]])
        cost=ship_loss(boxes,scores,g,assignment,positive)
        cost.backward()
        grad=scores.grad[0]
        self.assertLess(grad[0],0)
        self.assertLess(grad[2],grad[0])
        self.assertGreater(grad[4],0)
        self.assertTrue((grad[[1,3,5]]==0).all())
        self.assertAlmostEqual(float(grad.sum()),0.,places=5)

    def test_empty_and_no_negatives(self):
        for filled in (True,False):
            boxes=torch.tensor([[[.5,.5,.1,.2]]])
            g=boxes if filled else torch.zeros_like(boxes)
            score=torch.zeros(1,1,requires_grad=True)
            loss=ship_loss(boxes,score,g,torch.zeros(1,1,dtype=torch.long),
                           torch.full((1,1),filled,dtype=torch.bool))
            loss.backward()
            self.assertEqual(float(loss),0.)
            self.assertEqual(float(score.grad),0.)

    def test_assignment_compatible(self):
        g=torch.tensor([[[.5,.5,.03,.02]]])
        grid=torch.tensor([[.5,.5],[.52,.49],[.49,.51],[.5,.49],[.1,.1],[.9,.3]])
        stride=torch.full((6,1),.01)
        boxes=torch.cat([grid,torch.full_like(grid,.03)],1)[None]
        scores=torch.zeros(1,6)
        args=(g,grid,stride,boxes,scores)
        a,b=match(*args)
        t,p,ids=match(*args,return_ids=True)
        self.assertTrue(torch.equal(a,t) and torch.equal(b,p))
        self.assertTrue((ids[p]==0).all())


if __name__=='__main__':
    unittest.main()
