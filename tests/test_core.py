import unittest

from core import experiments
from core.nn import TinyMLP, make_data


class TestCore(unittest.TestCase):
    def test_forward_shapes(self):
        net = TinyMLP(4, 8, 1, seed=1)
        y, cache = net.forward([0.1, -0.2, 0.3, 0.4])
        self.assertEqual(len(y), 1)
        self.assertEqual(len(cache["a1"]), 8)
        self.assertEqual(net.param_count(), 4 * 8 + 8 + 8 + 1)

    def test_training_improves_accuracy(self):
        res = experiments.train_one_config(
            {"epochs": 140, "lr": 0.01, "optimizer": "adam", "seed": 7},
            label="test:baseline",
        )
        self.assertGreater(res["accuracy"], 0.65, f"accuracy={res['accuracy']}")
        self.assertLess(res["loss"], 0.7, f"loss={res['loss']}")
        self.assertTrue(res["history"])

    def test_optimizer_lab_compares_three(self):
        rows = experiments.optimizer_lab({"epochs": 60})
        self.assertEqual(len(rows), 3)
        self.assertEqual({r["config"]["optimizer"] for r in rows}, {"sgd", "momentum", "adam"})

    def test_architecture_lab_has_variants(self):
        rows = experiments.architecture_lab({"epochs": 40})
        self.assertGreaterEqual(len(rows), 6)

    def test_evolution_returns_best(self):
        result = experiments.evolve(generations=1, population=2, base={"epochs": 40})
        self.assertIn("best", result)
        self.assertGreaterEqual(result["evaluated"], 3)

    def test_report(self):
        text = experiments.make_report()
        self.assertIn("NN進化ラボ 実験レポート", text)

    def test_magic_presets_are_valid(self):
        for norm in ("none", "rms"):
            for prec in ("fp32", "fp16", "int8"):
                net = TinyMLP(4, 6, 1, seed=0, norm=norm, precision=prec, sparsity=0.2)
                y, _ = net.forward([0.0, 1.0, -1.0, 0.5])
                self.assertGreaterEqual(y[0], 0.0)
                self.assertLessEqual(y[0], 1.0)
        self.assertEqual(len(make_data(10, seed=0)[0]), 10)


if __name__ == "__main__":
    unittest.main()
