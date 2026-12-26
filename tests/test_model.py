"""Numerical checks for the steady-flow model on small independent CPU clouds."""

import unittest

import torch

from model import JacobiLayer, PointResKAN, jacobi_basis


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(173)
        self.x = torch.randn(2, 13, 3)
        self.inlet = torch.randn(2, 7, 7)

    def test_jacobi_against_recurrence(self):
        # Eq. (11) evaluated independently of the closed form in model.py.
        z = torch.linspace(-1, 1, 41, dtype=torch.float64)
        a = b = 1
        m = 2
        k = 2 * m + a + b
        denom = 2 * m * (m + a + b)
        A = (k - 1) * k / denom
        B = (k - 1) * (a*a - b*b) / (denom * (k - 2))
        C = -2 * (m + a - 1) * (m + b - 1) * k / (denom * (k - 2))
        j0 = torch.ones_like(z)
        j1 = ((a + b + 2) * z + a - b) / 2
        j2 = (A * z + B) * j1 + C * j0
        torch.testing.assert_close(jacobi_basis(z), torch.cat((j0, j1, j2)))

    def test_affine_branch_uses_raw_input(self):
        x = torch.tensor([[[3., -4.]]])
        layer = JacobiLayer(2, 3)
        with torch.no_grad():
            layer.polynomial.weight.zero_()
            layer.skip.weight.fill_(2.)
            layer.skip.bias.fill_(1.)
        torch.testing.assert_close(layer(x), torch.full((1, 1, 3), -1.))
        plain = JacobiLayer(2, 3, residual=False)
        self.assertIsNone(plain.skip)

    def test_model_size_and_gradients(self):
        for residual, size in [(True, 1_420_228), (False, 1_236_740)]:
            with self.subTest(residual=residual):
                net = PointResKAN(residual=residual)
                self.assertEqual(sum(p.numel() for p in net.parameters()), size)
                x, inlet = self.x.clone().requires_grad_(), self.inlet.clone().requires_grad_()
                y = net(x, inlet)
                self.assertEqual(y.shape, (2, 13, 4))
                y.square().mean().backward()
                for param in (x, inlet, *net.parameters()):
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(param.grad.abs().max().item(), 0)

    def test_permutation_and_case_independence(self):
        net = PointResKAN().eval()
        ix, iz = torch.randperm(13), torch.randperm(7)
        reference = net(self.x, self.inlet)
        shuffled = net(self.x[:, ix], self.inlet[:, iz])
        torch.testing.assert_close(shuffled, reference[:, ix])
        torch.testing.assert_close(net(self.x[:1], self.inlet[:1]), reference[:1])

    def test_two_pass_inference_and_frozen_context(self):
        net = PointResKAN().double().eval()
        x, inlet = self.x.double(), self.inlet.double()
        expected = net(x, inlet)
        for chunk in (1, 4, 13, 20):
            output = net.forward_chunked(x, inlet, chunk)
            self.assertFalse(output.requires_grad)
            torch.testing.assert_close(output, expected, rtol=1e-10, atol=1e-12)
        context = net.encode_context(x, inlet, 4)
        self.assertEqual(context.shape, (2, 768))
        self.assertFalse(context.requires_grad)
        query = x[:, :3].clone().requires_grad_()
        pred = net.decode_queries(query, context)
        torch.testing.assert_close(pred, expected[:, :3])
        grad, = torch.autograd.grad(pred.sum(), query, create_graph=True)
        second, = torch.autograd.grad(grad.sum(), query)
        self.assertTrue(torch.isfinite(second).all())
        self.assertGreater(second.abs().max().item(), 0)

    def test_invalid_inputs(self):
        net = PointResKAN()
        for x, z in ((self.x[:, :0], self.inlet), (self.x, self.inlet[:, :0]),
                     (self.x, self.inlet[:1]), (self.x, self.inlet[:, :, :6])):
            with self.assertRaises(ValueError):
                net(x, z)
        with self.assertRaises(ValueError):
            net.forward_chunked(self.x, self.inlet, 0)


if __name__ == "__main__":
    unittest.main()
