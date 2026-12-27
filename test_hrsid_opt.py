"""CPU regression tests for the HRSID fine-tuning path."""
import unittest
import numpy as np
import torch

from hrsid_opt import Batches, OptimizedSFGD, match, quality_loss, transform


class TestOptimization(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(21)

    def test_low_resolution_assignment(self):
        # A subcell object between 4 locations must receive a foreground match.
        axis = (torch.arange(8)+.5)/8
        grid = torch.stack(torch.meshgrid(axis, axis, indexing='xy'), -1).reshape(-1, 2)
        stride = torch.full((64, 1), 1/8)
        boxes = torch.cat((grid, stride.repeat(1, 2)), -1).repeat(2, 1, 1)
        scores = torch.zeros(2, 64)
        gt = torch.zeros(2, 1, 4)
        gt[0, 0] = torch.tensor([.5, .5, .02, .01])
        target, positive = match(gt, grid, stride, boxes, scores)
        self.assertEqual(int(positive[0].sum()), 4)
        self.assertFalse(positive[1].any())
        cls, reg = quality_loss(boxes, scores, target, positive)
        self.assertTrue(torch.isfinite(cls+reg))

    def test_transformed_box(self):
        x = np.zeros((800, 800), np.uint8)
        x[210:290, 360:440] = 255
        b = np.array([[.5, .3125, .1, .1]], dtype='f')
        for seed in range(20):
            img, label = transform(x, b, 320, np.random.default_rng(seed), seed % 2 == 0)
            if len(label):
                y, xidx = np.nonzero(img[0].numpy() > 100)
                center = np.array([xidx.mean()+.5, y.mean()+.5])
                np.testing.assert_allclose(center, label[0, :2].numpy()*320, atol=2)

    def test_epoch_replay(self):
        batches = Batches(3096, 48, 101, 50)
        batches.epoch = 48
        first = list(batches)
        self.assertEqual(first, list(batches))
        indices = [i for batch in first for i, *_ in batch]
        self.assertEqual(len(indices), len(set(indices)))
        self.assertGreaterEqual(len(indices), 3095)
        self.assertTrue(any(batch[0][3] for batch in first))

    def test_model_compatibility(self):
        net = OptimizedSFGD(False, n=24)
        image = torch.rand(2, 1, 96, 96)
        gt = torch.tensor([[[.48, .44, .24, .22]], [[0., 0., 0., 0.]]])
        loss = net(image, gt)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        for layer in (net.tower[-1], net.dim.out, net.dim.kernel):
            self.assertGreater(layer.weight.grad.abs().sum(), 0)
        net.eval()
        boxes, scores = net.sample(image)
        self.assertEqual(boxes.shape, (2, 24, 4))
        self.assertTrue(torch.isfinite(scores).all())


if __name__ == '__main__':
    unittest.main()
