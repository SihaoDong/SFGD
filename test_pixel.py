import unittest
import numpy as np
import torch

from pixel_data import SIDE, PAD, crop
from pixel_head import PixelHead, criterion, augment, decode
from pixel_val import sample_regions
from pixel_policy import apply
from pixel_test import refine
from yolo_metrics import yolo


class TestBoundaries(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(2)

    def test_field_of_view(self):
        frame=np.arange(120*120,dtype=np.uint8).reshape(120,120)
        b=np.array([[0,0,8,8],[30,30,50,50],[116,116,120,120]],dtype=np.float32)
        x,xy=crop(frame,b,96)
        self.assertEqual(x.shape,(3,96,96))
        self.assertEqual(x[0,48,48],frame[4,4])
        self.assertEqual(x[2,48,48],frame[118,118])
        self.assertEqual(x[2,-1,-1],0)
        self.assertEqual(x[0,0,0],0)

    def test_inclusive_extrema(self):
        logits=torch.full((1,4,SIDE),-100.)
        for i,j in enumerate([7,2,9,8]):
            logits[0,i,j]=0
        b,std=decode(logits)
        torch.testing.assert_close(b,torch.tensor([[7.,2.,10.,9.]]))
        self.assertTrue((std<.0001).all())

    def test_augmentation_alignment(self):
        im=torch.zeros((24,SIDE+2*PAD,SIDE+2*PAD),dtype=torch.uint8)
        im[:,37:52,28:76]=255
        g=torch.tensor([[28,37,76,52]]).expand(len(im),-1)
        img,mask,target,box=augment(im,im>0,g)
        self.assertTrue((mask==(img[:,0]>0)).all())
        for t,m in zip(target,mask):
            y,x=m.nonzero(as_tuple=True)
            torch.testing.assert_close(t,torch.tensor([x.min(),y.min(),x.max()+1,y.max()+1]).float())
        net=PixelHead()
        logits,seg=net(img[:3],box[:3])
        for aux in (False,True):
            net.zero_grad(set_to_none=True)
            loss=criterion(logits,seg,target[:3],mask[:3],aux)
            self.assertTrue(torch.isfinite(loss))
            loss.backward(retain_graph=True)
            grad=net.out[-1].weight.grad
            self.assertGreater(float(grad[:4].abs().sum()),0.)
            self.assertEqual(float(grad[4].abs().sum())>0,aux)

    def test_unmodified_regions(self):
        frame=np.zeros((800,800),np.uint8)
        row=np.array([[.1,.2,.3,.25,.9],[0,0,.02,.02,.05]],dtype='f')
        patch,boxes,ids=sample_regions(frame,row)
        self.assertEqual(len(ids),0)
        self.assertEqual(tuple(boxes.shape),(0,4))
        self.assertEqual(tuple(patch.shape),(0,96,96))
        np.testing.assert_array_equal(refine(None,[frame],[row],{})[0],row)
        empty=np.empty((0,5),dtype='f')
        self.assertEqual(refine(None,[frame],[empty],{})[0].shape,(0,5))

    def test_clipping(self):
        row=torch.tensor([[0.,0.,.01,.01,.75]])
        out=torch.tensor([[-1.,-2.,1.,2.,1.,1.,1.,1.]])
        new=apply(row,torch.tensor([0]),out,1.,snap=True)
        np.testing.assert_allclose(new,np.array([[0.,0.,9/800,10/800,.75]]))

    def test_per_iou(self):
        gt=[np.array([[0.,0.,.1,.1]],dtype='f')]
        pred=[np.array([[0.,0.,.062,.1,.8]],dtype='f')]
        m=yolo(gt,pred,800,by_iou=True)
        curve=m.pop('ap_by_iou')
        self.assertEqual(m,yolo(gt,pred,800))
        self.assertEqual(len(curve),10)
        self.assertAlmostEqual(m['map50_95'],np.mean(list(curve.values())))
        self.assertGreater(curve['0.60'],.9)
        self.assertEqual(curve['0.65'],0.)
