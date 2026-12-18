"""Pure CPU fixtures using only the numerical classes from the locked S26 sources."""
import ast
from pathlib import Path
import types
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from scripts.s52_neighbor import ARMS, build_model, outside_weights, pool_delta


def numerical_parent():
    ns = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, NEIGHBORS=3, WIDTH=128,
              GRID=7, HISTORY=4, MAX_GAP=12, MAX_AGE=30)
    for file, names in [('s22_model.py', ('box_centers', 'box_sizes', 'box_iou')),
                        ('s26_trackers.py', ('TemporalAssociation',))]:
        path = Path(__file__).resolve().parents[1] / 'scripts' / file
        tree = ast.parse(path.read_text())
        tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                     and node.name in names]
        exec(compile(tree, str(path), 'exec'), ns)
    return types.SimpleNamespace(**ns)


@unittest.skipUnless(torch is not None, "A0 must have PyTorch")
class NeighborTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = numerical_parent()

    def setUp(self):
        self.models = {}
        for arm in ARMS:
            torch.manual_seed(73)
            self.models[arm] = build_model(self.native, arm)
        self.b = torch.tensor([[0., 0., 7., 7.], [2., 2., 9., 9.], [4., 0., 11., 7.],
                               [0., 0., 7., 7.], [2., 2., 9., 9.]])
        self.x = torch.randn(5, 49, 256)
        self.g = torch.tensor([0, 0, 0, 1, 1])

    def test_frozen_shape_and_init(self):
        state = self.models['BASE'].state_dict()
        for m in self.models.values():
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad), 356482)
            self.assertEqual(state.keys(), m.state_dict().keys())
            self.assertTrue(all(torch.equal(state[k], v) for k, v in m.state_dict().items()))
            m.load_state_dict(state, strict=True)
        with self.assertRaises(ValueError):
            build_model(self.native, 'other')

    def test_reference_pool(self):
        m = self.models['V_OUT']
        # Non-square boxes, half-open center boundaries, fully enclosed and padded pairs.
        b = torch.tensor([[1., 2., 11., 18.], [0., 0., 14., 28.], [4., 4., 5., 5.],
                          [3., 1., 6., 9.], [18., 14., 23., 29.]])
        idx = torch.tensor([[1,2,4],[0,3,1],[0,1,3],[1,2,4],[3,2,0]])
        valid = torch.ones_like(idx, dtype=torch.bool)
        valid[1, 2] = False
        x = torch.randn(5, 49, 6, requires_grad=True)
        for rotate in [False, True]:
            w,n = outside_weights(b,idx,valid,m.grid_xy,m.bin_ids,rotate)
            delta = pool_delta(x,idx,w,m.bin_ids)
            ref = torch.zeros_like(delta)
            for i, box in enumerate(b.tolist()):
                for k,j in enumerate(idx[i].tolist()):
                    l,t,r,d = b[j].tolist()
                    for q,(y0,x0) in enumerate([(0,0),(0,3),(3,0),(3,3)]):
                        ids, keep = [], []
                        for y in range(y0,y0+4):
                            for col in range(x0,x0+4):
                                px,py = l+(r-l)*(col+.5)/7, t+(d-t)*(y+.5)/7
                                ids.append(7*y+col)
                                keep.append(not (box[0]<=px<box[2] and box[1]<=py<box[3]))
                        self.assertEqual(n[i,k,q].item(),sum(keep))
                        if valid[i,k] and 0<sum(keep)<16:
                            sel = keep[::-1] if rotate else keep
                            v = x[j,ids]
                            ref[i,k,q] = v[sel].mean(0)-v.mean(0)
            torch.testing.assert_close(delta,ref,atol=1e-6,rtol=0)
            self.assertGreater(float(ref.detach().abs().max()),0)
            for y in (delta,ref):
                grad, = torch.autograd.grad(y.square().sum(),x)
                if y is delta:
                    expected = grad
                else:
                    torch.testing.assert_close(grad,expected,atol=1e-6,rtol=0)

    def test_attention_wiring(self):
        captured = {}
        for arm,m in self.models.items():
            handle = m.spatial_attention.register_forward_pre_hook(
                lambda _, args: captured.update({arm: tuple(a.detach() for a in args)}))
            try:
                with torch.no_grad():
                    m.encode(self.x, self.b, self.g)
            finally:
                handle.remove()
        q,k,v = captured["BASE"]
        for a,(query,key,value) in captured.items():
            self.assertTrue(torch.equal(q,query))
            self.assertTrue(torch.equal(k[:,:4],key[:,:4]) and torch.equal(v[:,:4],value[:,:4]))
            self.assertEqual(torch.equal(key,k),a not in ("K_OUT","KV_OUT"))
            self.assertEqual(torch.equal(value,v),a in ("BASE","K_OUT"))
        torch.testing.assert_close(captured["K_OUT"][1],captured["V_OUT"][2])
        torch.testing.assert_close(captured["KV_OUT"][1],captured["KV_OUT"][2])
        torch.testing.assert_close(captured["V_HALF"][2],(v+captured["V_OUT"][2])/2)
        self.assertFalse(torch.equal(captured["V_ROT"][2],captured["V_OUT"][2]))

    def test_empty_and_fallback(self):
        for b in [self.b[:0],self.b[:1],self.b[:1].repeat(5,1),
                  self.b+torch.arange(5)[:,None]*20]:
            args = self.x[:len(b)], b, self.g[:len(b)]
            truth = self.models['BASE'].encode(*args)
            for m in self.models.values():
                torch.testing.assert_close(m.encode(*args),truth,atol=1e-5,rtol=0,check_dtype=True)

    def test_isolation_and_updates(self):
        for arm,m in self.models.items():
            x = self.x.clone().requires_grad_()
            original = {k:v.clone() for k,v in m.state_dict().items()}
            opt = torch.optim.AdamW(m.parameters(),lr=3e-4)
            f,l,_ = m.encode(x,self.b,self.g)
            loss = (f[:3,0].square().sum()+l[:3].square().mean())
            loss.backward()
            self.assertEqual(x.grad[3:].count_nonzero().item(),0)
            for p in [m.project[1].weight,m.position,m.context_geometry[0].weight,m.spatial_attention.in_proj_weight]:
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm()>0)
            opt.step()
            self.assertFalse(torch.equal(m.project[1].weight,original['project.1.weight']))


if __name__ == '__main__':
    unittest.main()
