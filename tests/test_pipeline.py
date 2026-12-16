import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from retainedit.artifacts import bind, complete, completed, load_cases, save
from retainedit.model.controller import match_budget
from retainedit.model.features import raw_features
from retainedit.model.wavelets import dwt, idwt, modify
from retainedit.qwen.latents import pack, unpack_like
from retainedit.qwen.sampling import SamplingHook, cfg


class ReuseTests(unittest.TestCase):
    def test_transforms_and_source_mixing(self):
        source = torch.randn(1, 16, 1, 96, 96)
        torch.testing.assert_close(unpack_like(pack(source), source), source)
        source = source.squeeze(2)
        edit = torch.randn_like(source)
        torch.testing.assert_close(idwt(dwt(source)), source)
        weights = {"H1": 0.25, "H2": 0.25, "L2": 0.25}
        torch.testing.assert_close(modify(edit, source, weights), edit * 0.75 + source * 0.25)

    def test_budget_projection_matches_each_image(self):
        raw = torch.tensor([[[[1.0, 0.001]]], [[[0.1, 0.9]]]])
        target = torch.tensor([[[[0.6, 0.6]]], [[[0.0, 0.0]]]])
        result = match_budget(raw, target)
        torch.testing.assert_close(result.mean((-1, -2)), target.mean((-1, -2)))
        self.assertLessEqual(float(result.max()), 0.75)

    def test_feature_order_matches_existing_checkpoints(self):
        source = torch.ones(1, 16, 96, 96)
        features = raw_features(source, source * 8, source * 2, source * 5, 0.5)
        self.assertEqual(features.shape, (1, 74, 48, 48))
        self.assertEqual(features[0, [0, 16, 32, 48, 73], 0, 0].tolist(), [1, 6, 3, 1, 0.5])


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.source = torch.zeros(1, 16, 1, 96, 96)
        self.noisy = pack(self.source)
        self.scheduler = SimpleNamespace(
            step=Mock(side_effect=lambda velocity, *args: velocity),
            step_index=None,
            timesteps=torch.arange(50, 0, -1),
            sigmas=torch.linspace(1, 0.02, 50),
        )
        self.pipe = SimpleNamespace(scheduler=self.scheduler, transformer=ConstantTransformer())
        self.text = {
            key: (torch.tensor(value), torch.ones(1, 1))
            for key, value in {"E": 1.0, "K": 2.0, "K2": 3.0, "N": 0.0}.items()
        }
        ones = torch.ones_like(self.noisy)
        self.velocity = cfg(ones, torch.zeros_like(ones))

    def run_steps(self, controller=None):
        original = self.scheduler.step
        with SamplingHook(self.pipe, self.source, self.source, self.text, "E", controller) as hook:
            for timestep in self.scheduler.timesteps:
                velocity = self.scheduler.step(self.velocity, timestep, self.noisy)
                self.assertIs(velocity, self.velocity)
        self.assertIs(self.scheduler.step, original)
        self.assertEqual(original.call_count, 50)
        self.assertEqual(list(hook.snapshots), ["16", "21", "26"])
        return hook

    def test_cache_passes_native_velocity_and_saves_conditions(self):
        hook = self.run_steps()
        self.assertEqual(set(hook.snapshots["16"]["clean"]), {"E", "K", "K2"})
        self.assertEqual(set(hook.snapshots["16"]["fields"]), {"R", "N", "B"})

    def test_reuse_refreshes_three_times_and_zero_weights_bypass_correction(self):
        controller = Mock(
            return_value=(None, {"H1": torch.zeros(1), "H2": torch.zeros(1), "L2": torch.zeros(1)})
        )
        hook = self.run_steps(controller)
        self.assertEqual(controller.call_count, 3)
        active = [r["step"] for r in hook.records if r.get("zero_weight_exact_bypass")]
        self.assertEqual(active, list(range(16, 31)))


class ConstantTransformer(torch.nn.Module):
    def forward(self, hidden_states, encoder_hidden_states, **kwargs):
        return (torch.ones_like(hidden_states) * encoder_hidden_states,)


class ArtifactTests(unittest.TestCase):
    def test_inference_uses_source_only_and_rejects_changed_artifacts(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.png"
            source.write_bytes(b"source")
            record = {"id": "sample", "source": source.name, "prompt": "Edit", "seed": 10}
            manifest = root / "test.json"
            save(manifest, [record])
            cases = load_cases(manifest)
            self.assertNotIn("reference", cases[0])
            bind(root / "run.json", cases)
            complete(root, source.name)
            self.assertTrue(completed(root))
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                completed(root)
            with self.assertRaises(ValueError):
                bind(root / "run.json", load_cases(manifest))
