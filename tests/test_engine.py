from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from engine import evaluate, restore, snapshot, train, relative, references


class Mini:
    """Three disjoint synthetic directed pairs."""
    digest = "sim"
    publication_ready = False

    def split(self, name):
        return [dict(id=name+d, geometry=name, direction=d, cells=12)
                for d in ("forward","reverse")]

    def read(self, row, boundary=False):
        rng = np.random.default_rng(sum(map(ord,row["id"])))
        def sample(n, d=3):
            return rng.normal(size=(n,d)).astype("f")
        return dict(x=sample(12), v=sample(12), p=sample(12,1), inlet_x=sample(8),
                    inlet_v=sample(8), length_m=.01, area_m2=.01, vin=1.,
                    wall_x=sample(7), wall_normal=sample(7), wall_area=np.full(7,.1),
                    inlet_area=np.full(8,.01), inlet_normal=sample(8))


class PipelineTests(unittest.TestCase):
    def test_article_reference_csv(self):
        header = "model,split,case,direction,n,pin,vin_max\n"
        line = "FT,train,0018_H_AO_COA/1_1,forward,104996,-3,0.5\n"
        row = dict(id="x", geometry="0018_H_AO_COA/1_1.stl", direction="forward",
                   split="train", cells=104996)
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/"cases.csv"
            f.write_text(header + line + line.replace("FT", "SUP"), encoding="utf-8-sig")
            self.assertEqual(references(f, [row]), {"x": (0.5, 3.0)})
            for bad in (line + line, line.replace("104996","4"), line.replace("-3","0"),
                        line.replace("0.5","-1"), line.replace("-3","nan"),
                        line.replace("forward","reverse"), line.replace("train","test"),
                        line.replace("0018_H_AO_COA/", "")):
                f.write_text(header + bad, encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    references(f, [row])

    def test_loss(self):
        y = torch.tensor([[[3., 0.], [4., 1.]]])
        torch.testing.assert_close(relative(y * torch.tensor([3., 4.]), y),
                                   torch.tensor([[2., 3.]]))

    def test_resume_and_evaluation(self):
        data = Mini()
        cfg = dict(micro=1, seed=3, residual=True, val_every=1, nodes=7, inlet_nodes=3)
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            direct = train(data, a, cfg, 2, "cpu", 10)
            train(data, b, cfg, 1, "cpu", 10)
            resumed = train(data, b, cfg, 2, "cpu", 10, True)
            self.assertEqual(direct, resumed)
            model, scale, state = restore(b/"last.pt", data)
            self.assertEqual(state["best"], min(r["val"] for r in direct))
            self.assertEqual(restore(b/"best.pt", data)[2]["epoch"], state["best_epoch"])
            other = restore(a/"last.pt", data)[0]
            for p, q in zip(model.parameters(), other.parameters()):
                self.assertTrue(torch.equal(p, q))
            refs = {r["id"]: (2., 4.) for r in data.split("test")}
            report = evaluate(model, data, scale, "test", "cpu", 5, refs, b)
            self.assertEqual(len(report["records"]), 2)
            m = report["mean"]
            self.assertAlmostEqual(m["p_pct"], 25*m["p_mae_pa"])
            self.assertAlmostEqual(m["v_pct"], 50*m["v_mae_m_s"])
            self.assertGreaterEqual(m["wall_exchange_ratio"], 0)
            with np.load(b/"testforward.npz") as z:
                self.assertEqual(z["v_m_s"].shape, (12,3))
            data.digest = "mismatch"
            with self.assertRaises(ValueError):
                restore(b/"best.pt", data)


class TinyModel(torch.nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.output = torch.nn.Linear(3, 4)

    def forward(self, x, inlet):
        return self.output(x)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.data = Mini()
        self.cfg = dict(micro=1, seed=3, residual=True, val_every=2, nodes=7, inlet_nodes=3)
        model = patch("engine.PointResKAN", TinyModel)
        model.start()
        self.addCleanup(model.stop)
        validation = patch("engine.evaluate", return_value={"mean": {"score": 10.}})
        self.validate = validation.start()
        self.addCleanup(validation.stop)

    def test_legacy_baseline_resume_at_drop(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "baseline"
            train(self.data, out, self.cfg, 1, "cpu", 10)
            _, _, state = restore(out / "last.pt", self.data)
            self.assertEqual(state["cfg"], self.cfg)
            self.assertNotIn("scheduler", state)
            # Simulate the shape of a pre-schedule checkpoint at epoch 2499.
            state["epoch"] = state["best_epoch"] = 2499
            state["history"] = [{"epoch": 2499, "train": 12., "val": 10., "lr": 4e-4}]
            for name in ("last.pt", "best.pt"):
                snapshot(out / name, state)
            history = train(self.data, out, self.cfg, 2501, "cpu", 10, resume=True)
            self.assertEqual(history[0], state["history"][0])
            self.assertEqual([row["lr"] for row in history], [4e-4, 4e-4, 1e-4])
            self.assertEqual(history[-1]["lr_schedule"], "baseline")

    def test_fixed_drop_and_resume_config(self):
        cfg = dict(self.cfg, lr_schedule="fixed", lr_drop_after=2)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "fixed"
            train(self.data, out, cfg, 2, "cpu", 10)
            for different in (self.cfg, dict(cfg, lr_drop_after=3),
                              dict(self.cfg, lr_schedule="plateau")):
                with self.assertRaisesRegex(ValueError, "identical configuration"):
                    train(self.data, out, different, 3, "cpu", 10, resume=True)
            history = train(self.data, out, cfg, 3, "cpu", 10, resume=True)
            self.assertEqual([row["lr"] for row in history], [4e-4, 4e-4, 1e-4])
            self.assertTrue(all(row["lr_schedule"] == "fixed" for row in history))

    def test_plateau_resume_on_both_sides_of_drop(self):
        cfg = dict(self.cfg, lr_schedule="plateau")
        with TemporaryDirectory() as tmp:
            direct, resumed = Path(tmp) / "direct", Path(tmp) / "resumed"
            history = train(self.data, direct, cfg, 18, "cpu", 10)
            train(self.data, resumed, cfg, 1, "cpu", 10)
            state = restore(resumed / "last.pt", self.data)[2]
            self.assertEqual(state["scheduler"]["last_epoch"], 0)
            train(self.data, resumed, cfg, 9, "cpu", 10, resume=True)
            state = restore(resumed / "last.pt", self.data)[2]
            self.assertEqual(state["scheduler"]["num_bad_epochs"], 3)
            train(self.data, resumed, cfg, 14, "cpu", 10, resume=True)
            state = restore(resumed / "last.pt", self.data)[2]
            self.assertEqual(state["history"][-1]["lr"], 4e-4)
            self.assertEqual(state["optimizer"]["param_groups"][0]["lr"], 1e-4)
            self.assertEqual(state["scheduler"]["last_epoch"], 7)
            after = train(self.data, resumed, cfg, 18, "cpu", 10, resume=True)
            self.assertEqual([row["lr"] for row in after], [4e-4] * 14 + [1e-4] * 4)
            self.assertTrue(all(row["lr_schedule"] == "plateau" for row in after))
            for epoch in (1, 9):
                self.assertEqual(after[epoch - 1].pop("val"), 10.)
            self.assertEqual(after, history)
            a = restore(direct / "last.pt", self.data)[2]
            b = restore(resumed / "last.pt", self.data)[2]
            self.assertEqual(a["scheduler"], b["scheduler"])
            for name in a["model"]:
                self.assertTrue(torch.equal(a["model"][name], b["model"][name]))
            best = restore(resumed / "best.pt", self.data)[2]
            self.assertEqual(best["epoch"], 1)  # Extra validation can select best.pt.
            self.assertEqual(best["scheduler"]["last_epoch"], 0)
            self.assertTrue(all(call.args[3] == "val" for call in self.validate.call_args_list))
