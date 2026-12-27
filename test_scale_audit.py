"""Synthetic checks for the reporting protocol in scale_audit.py."""
import unittest
from scale_audit import measure


class ScaleTests(unittest.TestCase):
    def test_area_only_changes_bins(self):
        ref=dict(info={},images=[dict(id=0,width=800,height=800)],
                 categories=[dict(id=1,name='ship')],
                 annotations=[dict(id=1,image_id=0,category_id=1,iscrowd=0,
                                   bbox=[10,10,60,60],area=900)])
        pred=[dict(image_id=0,category_id=1,bbox=[10,10,60,60],score=.65),
              dict(image_id=0,category_id=1,bbox=[150,100,35,20],score=.24)]
        a=measure(ref,pred,True)
        b=measure(ref,pred,False)
        self.assertAlmostEqual(a['ap'],1.)
        self.assertEqual(a['ap'],b['ap'])
        self.assertEqual(a['area_bins_strict'],[0,1,0])
        self.assertEqual(b['area_bins_strict'],[1,0,0])
        self.assertEqual(a['tp25'],1)
        self.assertEqual(a['fp25'],0)
        self.assertEqual(a['ap_small'],-1.)
        self.assertAlmostEqual(b['ap_small'],1.)

    def test_coco_cap(self):
        ref=dict(info={},images=[dict(id=0,width=800,height=800)],
                 categories=[dict(id=1,name='ship')],
                 annotations=[dict(id=1,image_id=0,category_id=1,iscrowd=0,
                                   bbox=[10,10,60,60],area=3600)])
        pred=[dict(image_id=0,category_id=1,bbox=[100,100,30,30],score=.90) for _ in range(100)]
        pred.append(dict(image_id=0,category_id=1,bbox=[10,10,60,60],score=.8))
        m=measure(ref,pred,True)
        self.assertEqual(m['tp25'],0)
        self.assertEqual(m['fp25'],100)
        self.assertEqual(m['ap'],0.)


if __name__=='__main__':
    unittest.main()
