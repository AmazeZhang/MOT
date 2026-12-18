"""CPU fixtures for S50. Only the synthetic tests require torch."""
import unittest
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from scripts.s50_source import ARMS, SourceHead, Twins, intervention_loss, make_twins


@unittest.skipUnless(torch is not None, "requires PyTorch")
class SourceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.twins = make_twins(torch.eye(5), 73, 1, 6, 17)

    def test_exact_sources(self):
        t = self.twins
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(t, make_twins(torch.eye(5), 73, 1, 6, 17))))
        self.assertIsNone(make_twins(torch.eye(2), 73, 1, 6, 17))
        self.assertIsNone(make_twins([[1,1,0], [0,1,0], [0,0,1]], 73, 1, 6, 17))
        x = torch.arange(5)[:, None, None].expand(-1, 49, 1)
        views = t.mixed(x).reshape(4, 2, 49)
        for i, (host, a, b) in enumerate(t.indices):
            self.assertEqual(len({int(host), int(a), int(b)}), 3)
            for v, donor in enumerate((a, b)):
                self.assertTrue((views[i, v, t.mask[i]] == donor).all())
                self.assertTrue((views[i, v, ~t.mask[i]] == host).all())
        self.assertTrue(((t.mask.sum(1)>=4) & (t.mask.sum(1)<=16)).all())

    def test_balanced_response(self):
        t = self.twins
        truth = t.mixed(torch.eye(5)[:, None, :].expand(-1, 49, -1)).reshape(4, 2, 49, 5)
        loss = lambda p: intervention_loss(p, t.targets, t.mask).item()
        self.assertEqual(loss(truth), 0)
        self.assertEqual(loss(truth.flip(1)), 2)
        self.assertEqual(loss(torch.zeros_like(truth)), .5)
        self.assertGreaterEqual(loss(truth[:, :, :1].expand_as(truth)), .5)

    def test_shape_permutation_and_gradients(self):
        x = torch.randn(5, 49, 128)
        mem = torch.randn(5, 128)
        vis = torch.randn(5, 49)
        pool = x.mean(1)
        perm = [3, 1, 0, 4, 2]
        t = self.twins
        for arm in ARMS:
            head = SourceHead(arm)
            self.assertEqual(sum(p.numel() for p in head.parameters()), 16384)
            score = head(x, pool, vis, mem)
            torch.testing.assert_close(score[:, perm], head(x, pool, vis, mem[perm]))
            self.assertLessEqual(float(score.detach().abs().max()), .15)
            self.assertLess(float(score.detach().sum(1).abs().max()), 1e-6)
            for n in [0, 1]:
                self.assertEqual(head(x, pool, vis, mem[:n]).abs().sum().item(), 0)
            self.assertEqual(head(x[:0], pool[:0], vis[:0], mem).shape, (0, 5))
            aug = t.mixed(x)
            aux = head.auxiliary(aug, aug.mean(1), mem, t)
            rev = Twins(t.indices[:, [0, 2, 1]], t.targets[:, [0, 2, 1]], t.mask)
            alt = rev.mixed(x)
            torch.testing.assert_close(aux, head.auxiliary(alt, alt.mean(1), mem, rev))
            (score.square().mean() + aux).backward()
            for p in head.parameters():
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm()>0)

    def test_synthetic_fit(self):
        head = SourceHead("FULL")
        opt = torch.optim.AdamW(head.parameters(), lr=.003)
        x = torch.randn(5, 128)
        t = self.twins
        aug = t.mixed(x[:, None, :].expand(-1, 49, -1).clone())
        values = []
        for _ in range(20):
            opt.zero_grad()
            loss = head.auxiliary(aug, aug.mean(1), x, t)
            values.append(loss.item())
            loss.backward()
            opt.step()
        self.assertLess(values[-1], .1*values[0])

    def test_real_b2_core(self):
        # Load only the existing numeric definitions. Importing the full trainer
        # requires the server's detector environment and absolute paths.
        import ast
        from pathlib import Path
        from scripts.s50_source import encode_spatial, paired_training_loss
        namespace = dict(torch=torch, nn=torch.nn, F=torch.nn.functional,
                         NEIGHBORS=3, WIDTH=128, GRID=7, HISTORY=4, MAX_GAP=12, MAX_AGE=30)
        for file, names in [('s22_model.py', ('box_centers', 'box_sizes', 'box_iou')),
                            ('s26_trackers.py', ('TemporalAssociation',))]:
            path = Path(__file__).resolve().parents[1] / 'scripts' / file
            tree = ast.parse(path.read_text())
            tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                         and node.name in names]
            exec(compile(tree, str(path), 'exec'), namespace)
        b2 = namespace['TemporalAssociation'](256, True)
        self.assertEqual(sum(p.numel() for p in b2.parameters()), 356482)
        head = SourceHead("FULL")
        x = torch.randn(10, 49, 256)
        boxes = torch.tensor([[i, 1., i+3., 6.] for i in range(5)] * 2)
        group = torch.arange(2).repeat_interleave(5)
        z, f, vis = encode_spatial(b2, x, boxes, group)
        for a, b in zip((f, vis), b2.encode(x, boxes, group)[:2]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertFalse(b2.output_norm._forward_hooks)
        mem = b2.combine(f[:5, None], torch.ones(5, 1, dtype=torch.bool),
                         torch.ones(5, 1), b2.quality(vis[:5])[:, None])
        delta = head(z[5:], f[5:], vis[5:], mem)
        aux = paired_training_loss(head, b2, x[5:], boxes[5:], mem, self.twins)
        base = b2.logits(f[5:], mem, boxes[5:], boxes[:5], torch.ones(5),
                         b2.quality(vis[5:]), torch.ones(5))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            8*(.15*base.tanh()+delta), torch.eye(5)) + aux
        loss.backward()
        for p in (head.key.weight, head.query.weight, b2.visibility.weight, b2.project[1].weight,
                  b2.temporal.linear1.weight, b2.pair[-1].weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm()>0)

    def test_area_vs_position_controls(self):
        t = make_twins(torch.eye(3), 73, 1, 6, 17)
        x = torch.eye(128)[:3]
        aug = t.mixed(x[:, None, :].expand(-1, 49, -1))
        # Permuting cells leaves the mean posterior unchanged but destroys the source map.
        for arm in ("BAG", "LOCAL", "FULL"):
            head = SourceHead(arm)
            with torch.no_grad():
                head.query.weight.copy_(torch.eye(128)[:64])
                head.key.weight.copy_(head.query.weight)
            correct = head.auxiliary(aug, aug.mean(1), x, t)
            displaced = head.auxiliary(aug.roll(3, 1), aug.mean(1), x, t)
            if arm == "BAG":
                torch.testing.assert_close(correct, displaced)
            else:
                self.assertLess(correct, displaced)
