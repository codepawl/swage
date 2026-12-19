import copy
import sys
import unittest
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from swage import Loop, Replay, save_step, restore_step


class TestLoop(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(7, 8)
        self.y = torch.randn(7, 1)

    @staticmethod
    def objective(model):
        return lambda pair: (model(pair[0]) - pair[1]).square().mean()

    def test_doctor(self):
        from swage.__main__ import doctor
        self.assertTrue(doctor()["cpu_update"])

    def test_ragged_accumulation(self):
        a = torch.nn.Linear(8, 1)
        b = copy.deepcopy(a)
        plain, split = [Loop(self.objective(m), torch.optim.SGD(m.parameters(), lr=0.2), clip=1.)
                        for m in (a, b)]
        batch = (self.x, self.y)
        full = plain.step(batch)
        micro = split.accumulate(list(zip(self.x.split(5), self.y.split(5))), weights=[5, 2])
        torch.testing.assert_close(full, micro)
        torch.testing.assert_close(a.state_dict(), b.state_dict())
        torch.testing.assert_close(plain.grad_norm, split.grad_norm)
        self.assertEqual(split.steps, 1)
        for weights in ([1, 2], [0], [-1]):
            with self.assertRaises(ValueError):
                split.accumulate([batch], weights=weights)

    def test_frozen_and_guard(self):
        m = torch.nn.Linear(8, 1)
        m.weight.requires_grad_(False)
        before = copy.deepcopy(m.state_dict())
        opt = torch.optim.AdamW([m.bias])
        loop = Loop(self.objective(m), opt, clip=1.)
        with self.assertRaises(RuntimeError):
            loop.step((self.x, self.y * float("nan")))
        self.assertEqual(loop.steps, 0)
        torch.testing.assert_close(before, m.state_dict())
        self.assertFalse(loop.step((self.x, self.y)).requires_grad)
        self.assertTrue(torch.equal(before["weight"], m.weight))
        self.assertFalse(torch.equal(before["bias"], m.bias))
        with self.assertRaises(ValueError):
            Replay(self.objective(m), opt)

    def test_restart_with_buffers(self):
        m = torch.nn.Sequential(torch.nn.BatchNorm1d(8), torch.nn.Dropout(.2), torch.nn.Linear(8, 1))
        opt = torch.optim.AdamW(m.parameters())
        loop = Loop(self.objective(m), opt)
        params = m.state_dict(keep_vars=True)
        loop.step((self.x, self.y))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "step.pt"
            save_step(path, "seed42", params, opt, loop.steps, {"epoch": 1})
            expected = loop.step((self.x, self.y))
            after = copy.deepcopy(m.state_dict())
            reversed_opt = torch.optim.AdamW(reversed(list(m.parameters())))
            with self.assertRaises(ValueError):
                restore_step(path, "seed42", params, reversed_opt)
            with self.assertRaises(ValueError):
                restore_step(path, "wrong", params, opt)
            self.assertEqual(restore_step(path, "seed42", params, opt), (1, {"epoch": 1}))
            observed = Loop(self.objective(m), opt).step((self.x, self.y))
            self.assertTrue(torch.equal(observed, expected))
            torch.testing.assert_close(m.state_dict(), after, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_weighted_replay(self):
        a = torch.nn.Linear(8, 1).cuda()
        b = copy.deepcopy(a)
        def make(cls, m):
            return cls(self.objective(m), torch.optim.AdamW(m.parameters(), fused=True, capturable=True))
        eager, graph = make(Loop, a), make(Replay, b)
        windows = [list(zip((self.x.cuda() + i).split(5), self.y.cuda().split(5))) for i in range(9)]
        expected = torch.stack([eager.accumulate(w, weights=[5, 2]) for w in windows])
        actual = torch.stack([graph.accumulate(w, weights=[5, 2]) for w in windows])
        self.assertTrue(torch.equal(expected, actual))
        for bad in ([2, 5], [1], [0, 1]):
            with self.assertRaises(ValueError):
                graph.accumulate(windows[-1], weights=bad)
        with self.assertRaises(ValueError):
            graph.step(windows[-1][0])
        with self.assertRaises(ValueError):
            graph.accumulate(windows[-1][::-1], weights=[5, 2])
        self.assertEqual(graph.steps, len(windows))
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(eager.optimizer.state_dict(), graph.optimizer.state_dict(), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_replay(self):
        base = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1)).cuda()
        batches = [(self.x.cuda() + i, self.y.cuda()) for i in range(10)]
        for bf16 in (False, True):
            a, b = copy.deepcopy(base), copy.deepcopy(base)
            def make(cls, m):
                opt = torch.optim.AdamW(m.parameters(), fused=True, capturable=True)
                return cls(self.objective(m), opt, bf16=bf16)
            eager, graph = make(Loop, a), make(Replay, b)
            y = torch.stack([eager.step(batch) for batch in batches])
            z = torch.stack([graph.step(batch) for batch in batches])
            self.assertEqual(graph.steps, len(batches))
            self.assertTrue(torch.equal(y, z))
            torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(eager.optimizer.state_dict(), graph.optimizer.state_dict(), rtol=0, atol=0)
            with self.assertRaises(ValueError):
                graph.step(tuple(x[:2] for x in batches[0]))
            graph.optimizer.param_groups[0]["lr"] = 0.1
            with self.assertRaises(ValueError):
                graph.step(batches[0])


if __name__ == "__main__":
    unittest.main()
