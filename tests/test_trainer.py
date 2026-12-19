import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from torch import nn
from torch.utils.data import TensorDataset
from swage import Config, Trainer, seed_all
from swage.recipes import demo, predict, train_recipe
from swage.language import collate, target_count


class TestTrainer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        torch.set_num_threads(1)
        seed_all(57)
        self.dataset = TensorDataset(torch.randn(17, 4), torch.randint(2, (17,)))

    def test_exact_resume_and_remainder(self):
        def create():
            seed_all(57)
            net = nn.Sequential(nn.Linear(4, 6), nn.Dropout(.2), nn.Linear(6, 2))
            return Trainer(net, Config(device="cpu", epochs=3, batch_size=4,
                                       accumulation=2, schedule="cosine"))
        def run(directory, **kw):
            return create().fit(self.dataset, self.dataset, self.path / directory, **kw)
        full = run("full")
        self.assertEqual(run("split", until_epoch=1)["phase"], "paused")
        again = run("split", resume=True)
        self.assertEqual(again["steps"], 9)
        for x, y in zip(again["history"], full["history"]):
            for k in ("lr", "train_loss", "validation"):
                self.assertEqual(x[k], y[k])
        def last(name):
            return torch.load(self.path / name / "last.pt", weights_only=True)
        for field in ("weights", "optimizer"):
            torch.testing.assert_close(last("split")[field], last("full")[field], rtol=0, atol=0)
        with self.assertRaises(FileExistsError):
            run("full")

    def test_demo_and_finetune(self):
        path = demo(self.path, "cpu")
        events = []
        run = train_recipe(path, callbacks=[events.append])
        self.assertEqual(len(events), 4)
        self.assertEqual(run["phase"], "complete")
        model = self.path / "run/model.pt"
        result = predict(model, [1., 0., 1., 0.])
        self.assertAlmostEqual(sum(result["probabilities"]), 1., places=5)
        tuned = train_recipe(self.path / "tune.json")
        self.assertLess(tuned["trainable"], run["trainable"])
        base = torch.load(model, weights_only=True)["weights"]
        fine = torch.load(self.path / "tuned/model.pt", weights_only=True)["weights"]
        for name in ("body.0.weight", "body.0.bias"):
            self.assertTrue(torch.equal(base[name], fine[name]))
        self.assertFalse(torch.equal(base["head.weight"], fine["head.weight"]))

    def test_drift_blocks_resume(self):
        path = demo(self.path, "cpu")
        train_recipe(path, until_epoch=1)
        with (self.path / "train.csv").open("a") as f:
            f.write("1,2,3,4,1\n")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            train_recipe(path, resume=True)

    def test_early_stop_and_validation_mode(self):
        loss = lambda m, b: m(b[0]).sum() * 0 + 1
        trainer = Trainer(nn.Linear(4, 2), Config(epochs=5, patience=1, device="cpu"), loss_fn=loss)
        result = trainer.fit(self.dataset, self.dataset, self.path)
        self.assertEqual(result["phase"], "early_stop")
        self.assertEqual(result["epochs"], 2)
        self.assertTrue(trainer.model.training)
        self.assertEqual(trainer.evaluate(self.dataset)["loss"], 1.)

    def test_token_weights_ignore_padding_and_shift(self):
        batch = collate([(torch.arange(3), torch.tensor([-100, 1, 2])),
                         (torch.arange(2), torch.tensor([2, 1]))], pad=0)
        self.assertEqual(target_count(batch), 3)
        self.assertEqual(batch["labels"][1, 2].item(), -100)

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            Config(accumulation=0)
        path = demo(self.path, "cpu")
        cfg = json.loads(path.read_text())
        cfg["valid"] = cfg["train"]
        path.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "separate"):
            train_recipe(path)


if __name__ == "__main__":
    unittest.main()
