"""Run on a CUDA machine with NumPy and the compiled engine."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import train
from swage_native import Trainer, initial_state, layers, logits


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(11).normal(size=(83, 7)).astype("f")
        self.y = (self.x[:, 0] > self.x[:, 1]).astype("i")
        self.dims = (7, 19, 13, 2)

    def test_gradient_and_adam(self):
        # Central differences in float64, independent of autograd and CUDA.
        dims = (7, 5, 3)
        w = initial_state(dims)[0].astype("d")
        x = self.x[:11].astype("d")
        y = self.y[:11]
        def loss():
            scores = logits(dims, w, x)
            return np.mean(np.log(np.exp(scores).sum(1)) - scores[np.arange(len(y)), y])

        grad = np.empty_like(w)
        for i, value in enumerate(w.copy()):
            w[i] = value + 1e-6
            high = loss()
            w[i] = value - 1e-6
            grad[i] = (high - loss()) / 2e-6
            w[i] = value
        with Trainer(dims, batch=len(y)) as engine:
            self.assertAlmostEqual(engine.train_epoch(x, y), loss(), places=5)
            updated, m, v = engine.state()
        np.testing.assert_allclose(m, 0.1 * grad, atol=1e-7)
        np.testing.assert_allclose(v, 0.001 * grad**2, atol=1e-8)
        expected = w * (1 - 0.001 * 0.01) - 0.001 * grad / (np.abs(grad) + 1e-8)
        np.testing.assert_allclose(updated, expected, atol=1e-6)

    def test_tail_replay_and_cache(self):
        dims = (7, 19, 13, 37)
        y = np.arange(len(self.x)) % 37
        state = initial_state(dims)
        for head, cache in [(False, False), (True, True)]:
            with Trainer(dims, 17, head_only=head, graph=False) as control, \
                 Trainer(dims, 17, head_only=head, cache_body=cache) as run:
                run.upload(self.x, y)
                for _ in range(2):
                    self.assertAlmostEqual(control.train_epoch(self.x, y), run.train_epoch(), places=6)
                np.testing.assert_array_equal(run.state(), control.state())
                self.assertEqual(run.step, 10)
                if head:
                    frozen = sum(w.size + b.size for w, b in list(layers(dims, state[0]))[:-1])
                    np.testing.assert_array_equal(run.state()[:, :frozen], state[:, :frozen])
                    self.assertFalse(np.array_equal(run.state()[0, frozen:], state[0, frozen:]))
                    self.assertAlmostEqual(control.train_epoch(self.x[::-1], y[::-1]),
                                           run.train_epoch(self.x[::-1], y[::-1]), places=6)

    def test_invalid_input(self):
        with Trainer(self.dims, 4) as engine:
            for x, y in [(self.x, self.y - 1), (self.x * np.nan, self.y),
                         (self.x[:0], self.y[:0]), (self.x, self.y.astype(float))]:
                with self.assertRaises(ValueError):
                    engine.train_epoch(x, y)
            with self.assertRaises(ValueError):
                engine.train_epoch()
        with self.assertRaises(RuntimeError):
            engine.state()

    def test_csv_restart_and_transfer(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            header = "a,b,c,d,e,f,g,label"
            for i, name in enumerate(("train", "valid")):
                np.savetxt(folder / name, np.column_stack([self.x[i::2], self.y[i::2]]),
                           header=header, comments="", delimiter=",", fmt=["%.9g"] * 7 + ["%d"])

            def fit(name, epochs, *more):
                argv = ["train.py", str(folder / "train"), str(folder / "valid"), str(folder / name),
                        "--classes", "2", "--hidden", "19", "13", "--batch", "8",
                        "--epochs", str(epochs), *more]
                with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    train.main()
                with np.load(folder / name / "checkpoint.npz") as ck:
                    return ck["state"], ck["best"]

            fit("part", 2)
            resumed, best = fit("part", 5, "--resume")
            full, expected = fit("full", 5)
            np.testing.assert_array_equal(resumed, full)
            np.testing.assert_array_equal(best, expected)
            tuned, _ = fit("tuned", 2, "--head-only", "--fixed-order", "--init-from", str(folder / "part/model.npz"))
            np.testing.assert_array_equal(tuned[0, :-28], best[:-28])
            with self.assertRaises(ValueError):
                fit("full", 6, "--resume", "--lr", "0.1")


if __name__ == "__main__":
    unittest.main()
