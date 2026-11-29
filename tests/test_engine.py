import json
import random
import unittest
from pathlib import Path

from engine.colab import make_05b_notebook
from engine.config import EvolutionConfig, estimate_vram, mutate, scale_plan
from engine.environment import check


class TestEngine(unittest.TestCase):
    def test_default_fits_8gb_by_plan(self):
        cfg = EvolutionConfig()
        est = estimate_vram(cfg)
        self.assertIn("total_gb", est)
        self.assertGreater(est["total_gb"], 0)
        self.assertTrue(all(k in est for k in ("weights_gb", "grads_gb", "optimizer_gb", "activations_gb")))
        plan = scale_plan(0.5, 8.0)
        self.assertTrue(plan)
        self.assertIn("0.5B", plan[-1])

    def test_8bit_reduces_memory(self):
        a = estimate_vram(EvolutionConfig(optimizer="adamw"))
        b = estimate_vram(EvolutionConfig(optimizer="adamw8bit"))
        self.assertLess(b["optimizer_gb"], a["optimizer_gb"])
        self.assertLess(b["total_gb"], a["total_gb"])

    def test_checkpointing_reduces_activations(self):
        a = estimate_vram(EvolutionConfig(checkpointing=False))
        b = estimate_vram(EvolutionConfig(checkpointing=True))
        self.assertLess(b["activations_gb"], a["activations_gb"])

    def test_mutate_changes_one_knob(self):
        cfg = EvolutionConfig()
        rng = random.Random(1)
        for _ in range(20):
            m = mutate(cfg, rng)
            diffs = [
                k
                for k in ("lr", "weight_decay", "grad_clip", "norm", "activation", "sparsity", "attention", "seq_len")
                if getattr(cfg, k) != getattr(m, k)
            ]
            self.assertEqual(len(diffs), 1, diffs)

    def test_notebook(self):
        nb = make_05b_notebook()
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreater(len(nb["cells"]), 8)
        source = "".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("evolve", source)
        self.assertIn("bitsandbytes", source)

    def test_config_roundtrip(self):
        cfg = EvolutionConfig(lr=2e-5, sparsity=0.2, tags=["test"])
        other = EvolutionConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
        self.assertEqual(other.lr, 2e-5)
        self.assertEqual(other.sparsity, 0.2)

    def test_environment_check_is_safe(self):
        info = check()
        for key in ("torch_available", "cuda_available", "fp16_supported", "bf16_supported"):
            self.assertIn(key, info)

    def test_fp16_and_logits_estimate(self):
        cfg = EvolutionConfig()
        self.assertEqual(cfg.dtype, "fp16")
        est = estimate_vram(cfg)
        self.assertIn("logits_gb", est)
        self.assertGreater(est["logits_gb"], 0)
        bigger = estimate_vram(EvolutionConfig(micro_bs=8, fp32_master=True))
        self.assertGreater(bigger["logits_gb"], est["logits_gb"])
        self.assertGreater(bigger["fp32_master_gb"], 0)

    def test_baseline_notebook(self):
        path = Path(__file__).resolve().parents[1] / "colab" / "00_baseline.ipynb"
        nb = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)
        source = "".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("run_baseline", source)
        self.assertIn("7.2", source)


if __name__ == "__main__":
    unittest.main()
