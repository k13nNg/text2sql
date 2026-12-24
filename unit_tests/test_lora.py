import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

# Ensure repository root is importable when running this file directly
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lora import LoRALinear, inject_lora, load_lora, merge_lora, save_lora


class TestLoRALinear(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_init_shapes_dtypes_and_freezing(self):
        in_features, out_features, r = 16, 32, 4
        base = nn.Linear(in_features, out_features, bias=True)
        lora = LoRALinear(base, r=r, alpha=16.0, dropout_rate=0.0)

        # Base layer parameters must be frozen
        self.assertFalse(lora.base_layer.weight.requires_grad)
        self.assertFalse(lora.base_layer.bias.requires_grad)

        # LoRA parameters must be trainable fp32 with expected shapes
        self.assertEqual(lora.A.shape, (r, in_features))
        self.assertEqual(lora.B.shape, (out_features, r))
        self.assertEqual(lora.A.dtype, torch.float32)
        self.assertEqual(lora.B.dtype, torch.float32)
        self.assertTrue(lora.A.requires_grad)
        self.assertTrue(lora.B.requires_grad)

        # B starts at zero; A is non-zero Gaussian initialized
        self.assertTrue(torch.all(lora.B == 0))
        self.assertGreater(lora.A.abs().sum().item(), 0.0)

        # Identity dropout when dropout_rate == 0.0
        self.assertIsInstance(lora.dropout, nn.Identity)

    def test_init_without_bias_and_with_dropout(self):
        base = nn.Linear(8, 12, bias=False)
        lora = LoRALinear(base, r=4, alpha=8.0, dropout_rate=0.1)

        self.assertIsNone(lora.base_layer.bias)
        self.assertFalse(lora.base_layer.weight.requires_grad)
        self.assertIsInstance(lora.dropout, nn.Dropout)
        self.assertAlmostEqual(lora.dropout.p, 0.1)

    def test_init_a_distribution(self):
        in_features, out_features, r = 256, 64, 64
        base = nn.Linear(in_features, out_features)
        lora = LoRALinear(base, r=r)

        expected_std = 1.0 / math.sqrt(in_features)
        self.assertAlmostEqual(lora.A.mean().item(), 0.0, delta=0.02)
        self.assertAlmostEqual(lora.A.std().item(), expected_std, delta=0.01)

    def test_forward_matches_base_at_initialization(self):
        for bias in (True, False):
            base = nn.Linear(16, 24, bias=bias)
            lora = LoRALinear(base, r=8, alpha=16.0)

            for shape in ((4, 16), (2, 5, 16)):
                x = torch.randn(*shape)
                expected = base(x)
                actual = lora(x)
                self.assertEqual(actual.shape, expected.shape)
                self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_forward_math_and_scaling(self):
        in_features, out_features, r, alpha = 8, 12, 4, 10.0
        base = nn.Linear(in_features, out_features)
        lora = LoRALinear(base, r=r, alpha=alpha, dropout_rate=0.0)

        with torch.no_grad():
            lora.A.copy_(torch.randn_like(lora.A))
            lora.B.copy_(torch.randn_like(lora.B))

        x = torch.randn(3, 5, in_features)
        expected = base(x) + (alpha / r) * (x @ lora.A.T @ lora.B.T)
        actual = lora(x)

        self.assertTrue(torch.allclose(actual, expected, atol=1e-5))

    def test_mixed_precision_forward(self):
        for dtype in (torch.bfloat16, torch.float16):
            base = nn.Linear(16, 20).to(dtype)
            lora = LoRALinear(base, r=4, alpha=8.0)

            with torch.no_grad():
                lora.B.normal_(mean=0.0, std=0.1)

            # Adapters stay fp32 regardless of base_layer dtype
            self.assertEqual(lora.A.dtype, torch.float32)
            self.assertEqual(lora.B.dtype, torch.float32)

            x = torch.randn(2, 16, dtype=dtype)
            out = lora(x)
            self.assertEqual(out.dtype, dtype)

            expected = base(x) + (
                (x.float() @ lora.A.T @ lora.B.T) * (lora.alpha / lora.r)
            ).to(dtype)
            self.assertTrue(torch.allclose(out, expected, atol=1e-3, rtol=1e-2))

    def test_dropout_train_vs_eval(self):
        base = nn.Linear(16, 16)
        lora = LoRALinear(base, r=4, alpha=8.0, dropout_rate=1.0)

        with torch.no_grad():
            lora.B.normal_(mean=0.0, std=0.5)

        x = torch.randn(4, 16)

        # In train mode with p=1.0, adapter path is zeroed out -> matches base_layer
        lora.train()
        out_train = lora(x)
        self.assertTrue(torch.allclose(out_train, base(x), atol=1e-6))

        # In eval mode, dropout is disabled -> adapter path contributes
        lora.eval()
        out_eval = lora(x)
        expected_eval = base(x) + (lora.alpha / lora.r) * (x @ lora.A.T @ lora.B.T)
        self.assertTrue(torch.allclose(out_eval, expected_eval, atol=1e-5))
        self.assertFalse(torch.allclose(out_eval, base(x), atol=1e-3))

    def test_gradients_and_optimizer_step(self):
        base = nn.Linear(10, 6)
        orig_weight = base.weight.detach().clone()
        orig_bias = base.bias.detach().clone()

        lora = LoRALinear(base, r=4, alpha=8.0)
        with torch.no_grad():
            lora.B.normal_(mean=0.0, std=0.1)

        optimizer = torch.optim.SGD(
            [p for p in lora.parameters() if p.requires_grad], lr=0.1
        )

        x = torch.randn(4, 10)
        loss = lora(x).pow(2).mean()
        loss.backward()

        # Gradients exist only for A and B
        self.assertIsNone(lora.base_layer.weight.grad)
        self.assertIsNone(lora.base_layer.bias.grad)
        self.assertIsNotNone(lora.A.grad)
        self.assertIsNotNone(lora.B.grad)
        self.assertGreater(lora.A.grad.abs().sum().item(), 0.0)
        self.assertGreater(lora.B.grad.abs().sum().item(), 0.0)

        a_before = lora.A.detach().clone()
        b_before = lora.B.detach().clone()
        optimizer.step()

        # Base layer unchanged; A and B updated
        self.assertTrue(torch.equal(lora.base_layer.weight, orig_weight))
        self.assertTrue(torch.equal(lora.base_layer.bias, orig_bias))
        self.assertFalse(torch.equal(lora.A, a_before))
        self.assertFalse(torch.equal(lora.B, b_before))

    def test_merge_preserves_outputs(self):
        base = nn.Linear(12, 18)
        orig_weight = base.weight.detach().clone()

        lora = LoRALinear(base, r=4, alpha=12.0, dropout_rate=0.2)
        with torch.no_grad():
            lora.A.normal_(mean=0.0, std=0.2)
            lora.B.normal_(mean=0.0, std=0.2)

        lora.eval()
        x = torch.randn(3, 7, 12)
        with torch.no_grad():
            out_before_merge = lora(x)

        expected_weight = orig_weight + (lora.alpha / lora.r) * (lora.B @ lora.A)
        merged = lora.merge()

        self.assertIs(merged, base)
        self.assertFalse(merged.weight.requires_grad)
        self.assertTrue(torch.allclose(merged.weight, expected_weight, atol=1e-6))

        with torch.no_grad():
            out_after_merge = merged(x)
        self.assertTrue(torch.allclose(out_before_merge, out_after_merge, atol=1e-5))

    def test_merge_mixed_precision(self):
        base = nn.Linear(12, 16).to(torch.bfloat16)
        lora = LoRALinear(base, r=4, alpha=8.0)

        with torch.no_grad():
            lora.A.normal_(mean=0.0, std=0.1)
            lora.B.normal_(mean=0.0, std=0.1)

        x = torch.randn(2, 12, dtype=torch.bfloat16)
        with torch.no_grad():
            out_before = lora(x)

        merged = lora.merge()
        self.assertEqual(merged.weight.dtype, torch.bfloat16)

        with torch.no_grad():
            out_after = merged(x)
        self.assertTrue(torch.allclose(out_before, out_after, atol=2e-2, rtol=2e-2))


class _TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.q_proj(x) + self.v_proj(x)
        return self.norm(self.out_proj(h))


class _TinyModel(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.block1 = _TinyBlock(dim)
        self.block2 = _TinyBlock(dim)
        self.lm_head = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.block2(self.block1(x)))


class TestLoRAUtilities(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_inject_lora_wraps_targets_and_freezes_rest(self):
        model = _TinyModel(dim=16)
        inject_lora(
            model,
            target_modules=["q_proj", "v_proj"],
            r=4,
            alpha=8.0,
            dropout_rate=0.1,
        )

        for block in (model.block1, model.block2):
            self.assertIsInstance(block.q_proj, LoRALinear)
            self.assertIsInstance(block.v_proj, LoRALinear)
            self.assertIsInstance(block.out_proj, nn.Linear)
            self.assertIsInstance(block.norm, nn.LayerNorm)

        self.assertIsInstance(model.lm_head, nn.Linear)

        # Only LoRA A and B parameters should be trainable
        trainable_names = {
            name for name, p in model.named_parameters() if p.requires_grad
        }
        expected_trainable = {
            "block1.q_proj.A",
            "block1.q_proj.B",
            "block1.v_proj.A",
            "block1.v_proj.B",
            "block2.q_proj.A",
            "block2.q_proj.B",
            "block2.v_proj.A",
            "block2.v_proj.B",
        }
        self.assertEqual(trainable_names, expected_trainable)

        self.assertEqual(
            model.lora_config,
            {
                "target_modules": ["q_proj", "v_proj"],
                "r": 4,
                "alpha": 8.0,
                "dropout_rate": 0.1,
            },
        )

    def test_save_lora_raises_without_adapters(self):
        model = _TinyModel(dim=8)
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(RuntimeError):
                save_lora(model, Path(tmpdir) / "adapter.pt")

    def test_save_and_load_lora_into_fresh_model(self):
        torch.manual_seed(0)
        base_model = _TinyModel(dim=16)
        base_state = {k: v.clone() for k, v in base_model.state_dict().items()}

        inject_lora(
            base_model,
            target_modules=["q_proj", "v_proj"],
            r=4,
            alpha=12.0,
            dropout_rate=0.0,
        )
        with torch.no_grad():
            for m in base_model.modules():
                if isinstance(m, LoRALinear):
                    m.A.normal_(mean=0.0, std=0.2)
                    m.B.normal_(mean=0.0, std=0.2)

        x = torch.randn(2, 5, 16)
        base_model.eval()
        with torch.no_grad():
            expected_out = base_model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "nested" / "lora.pt"
            returned_path = save_lora(base_model, ckpt_path)
            self.assertEqual(returned_path, ckpt_path)
            self.assertTrue(ckpt_path.exists())

            # Fresh model with identical base weights (no inject_lora called yet)
            fresh_model = _TinyModel(dim=16)
            fresh_model.load_state_dict(base_state)
            load_lora(fresh_model, ckpt_path)

            self.assertIsInstance(fresh_model.block1.q_proj, LoRALinear)
            self.assertEqual(fresh_model.lora_config, base_model.lora_config)

            fresh_model.eval()
            with torch.no_grad():
                loaded_out = fresh_model(x)
            self.assertTrue(torch.allclose(loaded_out, expected_out, atol=1e-6))

    def test_load_lora_into_pre_injected_model(self):
        model_a = _TinyModel(dim=12)
        base_state = {k: v.clone() for k, v in model_a.state_dict().items()}

        inject_lora(model_a, ["q_proj"], r=2, alpha=4.0, dropout_rate=0.0)
        with torch.no_grad():
            model_a.block1.q_proj.A.fill_(0.5)
            model_a.block1.q_proj.B.fill_(0.25)
            model_a.block2.q_proj.A.fill_(-0.3)
            model_a.block2.q_proj.B.fill_(0.4)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "lora.pt"
            save_lora(model_a, ckpt_path)

            model_b = _TinyModel(dim=12)
            model_b.load_state_dict(base_state)
            inject_lora(model_b, ["q_proj"], r=2, alpha=4.0, dropout_rate=0.0)
            load_lora(model_b, ckpt_path)

            self.assertTrue(
                torch.equal(model_b.block1.q_proj.A, model_a.block1.q_proj.A)
            )
            self.assertTrue(
                torch.equal(model_b.block1.q_proj.B, model_a.block1.q_proj.B)
            )
            self.assertTrue(
                torch.equal(model_b.block2.q_proj.A, model_a.block2.q_proj.A)
            )
            self.assertTrue(
                torch.equal(model_b.block2.q_proj.B, model_a.block2.q_proj.B)
            )

    def test_load_lora_error_cases(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Missing config when model has no LoRA layers
            no_cfg_path = Path(tmpdir) / "no_cfg.pt"
            torch.save({"config": None, "state_dict": {}}, no_cfg_path)
            with self.assertRaises(ValueError):
                load_lora(_TinyModel(dim=8), no_cfg_path)

            # Mismatched keys when model already has different target modules
            model_src = _TinyModel(dim=8)
            inject_lora(model_src, ["q_proj"], r=2, alpha=4.0, dropout_rate=0.0)
            ckpt_path = Path(tmpdir) / "q_only.pt"
            save_lora(model_src, ckpt_path)

            model_dst = _TinyModel(dim=8)
            inject_lora(model_dst, ["v_proj"], r=2, alpha=4.0, dropout_rate=0.0)
            with self.assertRaises(RuntimeError):
                load_lora(model_dst, ckpt_path)

    def test_merge_lora_replaces_modules_and_preserves_outputs(self):
        model = _TinyModel(dim=16)
        inject_lora(
            model,
            target_modules=["q_proj", "v_proj"],
            r=4,
            alpha=8.0,
            dropout_rate=0.2,
        )
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, LoRALinear):
                    m.A.normal_(mean=0.0, std=0.2)
                    m.B.normal_(mean=0.0, std=0.2)

        model.eval()
        x = torch.randn(3, 4, 16)
        with torch.no_grad():
            out_before = model(x)

        merged = merge_lora(model)
        self.assertIs(merged, model)
        self.assertFalse(hasattr(merged, "lora_config"))

        # No LoRALinear modules remain
        for m in merged.modules():
            self.assertNotIsInstance(m, LoRALinear)

        for block in (merged.block1, merged.block2):
            self.assertIsInstance(block.q_proj, nn.Linear)
            self.assertIsInstance(block.v_proj, nn.Linear)

        with torch.no_grad():
            out_after = merged(x)
        self.assertTrue(torch.allclose(out_before, out_after, atol=1e-5))

        # Saving after merge should fail since no adapters remain
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(RuntimeError):
                save_lora(merged, Path(tmpdir) / "should_fail.pt")

    def test_merge_lora_standalone_module(self):
        base = nn.Linear(8, 10)
        lora = LoRALinear(base, r=2, alpha=6.0)
        with torch.no_grad():
            lora.A.normal_(mean=0.0, std=0.2)
            lora.B.normal_(mean=0.0, std=0.2)

        x = torch.randn(2, 8)
        with torch.no_grad():
            out_before = lora(x)

        merged = merge_lora(lora)
        self.assertIs(merged, base)
        with torch.no_grad():
            out_after = merged(x)
        self.assertTrue(torch.allclose(out_before, out_after, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
