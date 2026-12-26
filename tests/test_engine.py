from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from engine import evaluate, restore, train, relative, references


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
