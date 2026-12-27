import unittest
import torch
from select_inference import candidates, vote, sample_view, read_plan, view_list


class TestVoting(unittest.TestCase):
    def test_reverse_transforms(self):
        class Stub:
            def sample(self, x, steps):
                self.image = x
                return torch.tensor([[[.125, .25, .50, .625]]]), torch.tensor([[.75]])
        x = torch.arange(9).view(1, 1, 3, 3)
        model = Stub()
        flip = sample_view(model, x, 'flip')
        torch.testing.assert_close(model.image, x.flip(3))
        torch.testing.assert_close(flip, torch.tensor([[[.5, .25, .875, .625, .75]]]))
        transposed = sample_view(model, x, 'transpose')
        torch.testing.assert_close(model.image, x.transpose(2, 3))
        torch.testing.assert_close(transposed, torch.tensor([[[.25, .125, .625, .5, .75]]]))

    def test_checkpoint_binding(self):
        import tempfile
        from pathlib import Path
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(checkpoint='a', views=view_list(640))
            (root/'selection.json').write_text(json.dumps(plan))
            self.assertEqual(read_plan(root, 'a', 640), plan)
            with self.assertRaises(ValueError):
                read_plan(root, 'b', 640)
            with self.assertRaises(ValueError):
                read_plan(root, 'a', 512)

    def test_single_object(self):
        one = torch.tensor([[.1, .1, .3, .3, .90]])
        two = torch.tensor([[.12, .1, .32, .3, .60]])
        output = vote([one, two, torch.empty((0,5))])
        torch.testing.assert_close(output, torch.tensor([[.108, .1, .308, .3, .50]]))

    def test_empty_and_nearby(self):
        empty = torch.empty((0,5))
        self.assertEqual(vote([empty, empty]).shape, (0,5))
        boxes = torch.tensor([[.1, .1, .2, .25], [.1, .1, .2, .25], [.2, .1, .31, .25]])
        scores = torch.tensor([.7, .5, .6])
        one = candidates(boxes, scores, .65)
        self.assertEqual(len(one), 2)
        torch.testing.assert_close(vote([one, one]), one)


if __name__ == '__main__':
    unittest.main()
