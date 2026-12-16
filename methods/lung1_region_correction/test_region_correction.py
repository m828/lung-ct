import unittest
import torch
from torch import nn
from region_correction import (RegionCorrection, Scores, amounts, as_logits,
    capacities, capture, inference, losses, new_optimizer, pool, readout,
    route, spread, train_step)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.do_ds = False
        self.encoder1 = nn.Conv3d(1, 16, 1)
        self.decoder3 = nn.Module()
        self.decoder3.transp_conv = nn.Conv3d(1, 32, 1)
        self.out1 = nn.Conv3d(16, 2, 1)

    def forward(self, x):
        skip = self.encoder1(x)
        sem = self.decoder3.transp_conv(pool(x))
        return self.out1(skip + spread(sem[:, :16]))


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1337)
        self.p = torch.rand(2, 1, 3, 12, 16)
        self.y = (torch.rand_like(self.p) < 0.3).float()
        self.net = Tiny().eval().requires_grad_(False)
        self.head = RegionCorrection()

    def test_targets(self):
        b = amounts(self.p, self.y)
        self.assertTrue(torch.all(b >= 0))
        self.assertTrue(torch.all(b <= pool(capacities(self.p)) + 1e-6))
        torch.testing.assert_close(b[:, :1] - b[:, 1:], pool(self.y - self.p),
                                   rtol=0, atol=3e-7)

    def test_saturated_and_random(self):
        cases = [torch.zeros_like(self.p), torch.ones_like(self.p),
                 self.p, (self.p > 0.85).float(), self.p * 1e-8]
        for p in cases:
            w = capacities(p)
            for t in (torch.rand_like(w), torch.zeros_like(w), torch.ones_like(w)):
                for a in (torch.rand_like(pool(w)), torch.ones_like(pool(w)),
                          torch.zeros_like(pool(w))):
                    r = route(w, t, a, "projected")
                    self.assertTrue(((0 <= r) & (r <= 1)).all())
                    torch.testing.assert_close(pool(w*r), pool(w)*a, atol=5e-7, rtol=0)

    def test_monotone(self):
        w = torch.rand(4, 2, 1, 4, 4)
        t = torch.linspace(0.0, 1.0, 16).view(1, 1, 1, 4, 4).expand_as(w)
        r = route(w, t, torch.rand_like(pool(w)), "projected").flatten(3)
        self.assertTrue((r[..., 1:] >= r[..., :-1]).all())

    def test_mass_does_not_guarantee_location(self):
        # Identical requested amount, perfect or entirely wrong spatial ordering.
        p = torch.zeros(1, 1, 1, 4, 4)
        y = p.clone()
        y[..., 0, 0] = 1
        a = amounts(p, y)
        def projected(s):
            t = torch.cat((s, 1 - s), 1)
            return route(capacities(p), t, a, "projected")[:, :1]
        self.assertTrue(torch.equal(projected(y), y))
        wrong = projected(y.roll(1, dims=-1))
        self.assertEqual(wrong.sum().item(), 1)
        self.assertEqual((wrong * y).sum().item(), 0)
        flat = projected(torch.full_like(p, 0.5))
        self.assertTrue((flat == 1/16).all())
        self.assertFalse((flat > 0.5).any())

    def test_plain_and_projected(self):
        p = self.p
        a_logit = torch.randn_like(pool(capacities(p)))
        h = torch.randn_like(p)
        u = a_logit.sigmoid()
        coarse = (1 - p) * spread(u[:, :1]) + p * (1 - spread(u[:, 1:]))
        expected = 0.5 * (coarse + h.sigmoid())
        scores = Scores(p, a_logit, h)
        torch.testing.assert_close(readout(scores, "plain"), expected, atol=2e-7, rtol=0)
        out = readout(scores, "projected")
        torch.testing.assert_close(pool(out), pool(coarse), atol=5e-7, rtol=0)
        self.assertFalse(torch.allclose(out, expected))
        for q in (out, torch.zeros_like(p), torch.ones_like(p)):
            self.assertTrue(torch.isfinite(as_logits(q)).all())
            torch.testing.assert_close(as_logits(q).softmax(1)[:, 1:], q, atol=2e-7, rtol=0)

    def test_extreme_losses(self):
        for p in (torch.zeros_like(self.p), torch.ones_like(self.p)):
            for y in (torch.zeros_like(p), torch.ones_like(p)):
                z = (1000 * torch.randn_like(pool(capacities(p)))).requires_grad_(True)
                h = (1000 * torch.randn_like(p)).requires_grad_(True)
                total = sum(losses(Scores(p, z, h), y))
                total.backward()
                self.assertTrue(all(torch.isfinite(v).all() for v in (total, z.grad, h.grad)))

    def test_hook_train_step(self):
        net, head = self.net, self.head
        before = {k: v.clone() for k, v in net.state_dict().items()}
        opt = new_optimizer(head)
        train_step(net, head, opt, self.p, [self.y])
        for sub in (head.regional, head.offset):
            self.assertGreater(sum(float(q.grad.abs().sum()) for q in sub.parameters()), 0.)
        reloaded = RegionCorrection().eval()
        reloaded.load_state_dict(head.state_dict(), strict=True)
        orig = net(self.p)
        tap = capture(net, self.p)
        for mode in ("plain", "projected"):
            expected = as_logits(readout(reloaded(tap), mode))
            with inference(net, reloaded, mode):
                for i in range(2):
                    self.assertTrue(torch.equal(net(self.p), expected))
        with inference(net, reloaded, "bypass"):
            self.assertTrue(torch.equal(net(self.p), orig))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in net.state_dict().items()))
        self.assertTrue(all(v.grad is None for v in net.parameters()))

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            amounts(self.p, self.y - 1)
        with self.assertRaises(ValueError):
            pool(self.p[..., :-1])
        with self.assertRaises(ValueError):
            capture(self.net.train(), self.p)
        with self.assertRaises(ValueError):
            capture(self.net.eval().requires_grad_(True), self.p)
        self.net.requires_grad_(False)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with inference(self.net, self.head.eval(), "plain"):
                raise RuntimeError("interrupted")
        self.assertFalse(any(m._forward_hooks for m in self.net.modules()))
        with self.assertRaisesRegex(RuntimeError, "No tile"):
            with inference(self.net, self.head.eval(), "projected"):
                pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
