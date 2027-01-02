"""PRISM motion138 regression tests and a tiny randomly initialized causal VAE."""
import json
import unittest
from types import SimpleNamespace

import torch

from motius.models.prism.autoencoder_kl_2d import AutoencoderKLPrism2DTK
from motius.models.prism.gaussian_distribution import DiagonalGaussianDistributionNd
from motius.models.prism.temporal import (
    aligned_prefix_frames,
    covered_latents,
    encode_vae_batch,
    encode_vae_prefix,
    latent_stats,
    prepare_motion138,
)
from motius.motion.representation.prism import PRISMMotionProcessor
from motius.trainers.prism.prism_trainer import PrismTrainer


class Processor:
    """An invertible fixture with a nonzero displacement mean."""

    def __init__(self):
        self.mean = torch.linspace(-0.1, 0.4, 138)
        self.std = torch.linspace(0.2, 1.0, 138)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean

    def inv_convert_transl(self, x, mode):
        assert mode == "xz_rollout_y_absolute"
        result = torch.cat((x[:, :1, :3], x[:, 1:, 3:]), dim=1).cumsum(1)
        result[..., 1] = x[..., 1]
        return result


class CausalEncoder:
    """Pack moments with a known first-frame and stride-four reduction."""

    def __init__(self):
        self.config = SimpleNamespace(
            z_dim=6, scale_factor_temporal=4,
            latents_mean=[0.23] * 6, latents_std=[0.5] * 6,
        )

    def encode(self, x):
        assert x.dtype == torch.float32 and x.size(1) % 4 == 1
        self.x = x
        first = x[:, :1]
        rest = x[:, 1:].reshape(x.size(0), -1, 4, 23, 6).mean(2)
        mu = torch.cat((first, rest), dim=1).permute(0, 3, 1, 2)
        return torch.cat((mu, torch.full_like(mu, 12.0)), dim=1)


class TestTemporal(unittest.TestCase):
    def setUp(self):
        self.vae = CausalEncoder()
        self.proc = Processor()
        self.lengths = torch.tensor(list(range(1, 11)) + [102, 136, 193, 298])
        self.x = torch.randn(len(self.lengths), 298, 138, generator=torch.Generator().manual_seed(9))
        self.x[..., :3] = 0.04 * torch.arange(298).view(1, 298, 1)
        self.x[..., 3:6] = 0.04
        self.x[:, 0, 3:6] = -150  # Leak from a frame before the crop.
        self.x[torch.arange(298) >= self.lengths[:, None]] = float("nan")

    def test_all_lengths(self):
        for scale in [1, 2, 4, 8]:
            t = torch.arange(1, 302)
            covered = 1 + (covered_latents(t, scale) - 1) * scale
            observed = torch.tensor([aligned_prefix_frames(i, scale) for i in t.tolist()])
            self.assertTrue(((t <= covered) & (covered < t + scale)).all())
            self.assertTrue(((observed <= t) & (t < observed + scale)).all())
            self.assertTrue((covered % scale == 1 % scale).all())
            self.assertTrue((observed % scale == 1 % scale).all())
        self.assertEqual(covered_latents(torch.tensor([0]), 4).item(), 0)

    def test_velocity_continues_only_to_causal_boundary(self):
        before = self.x.clone()
        padded = prepare_motion138(self.x, self.lengths, 4)
        self.assertEqual(padded.shape, (len(self.x), 301, 138))
        self.assertTrue(torch.isfinite(padded).all())
        expected = torch.diff(padded[..., :3], dim=1, prepend=padded[:, :1, :3])
        torch.testing.assert_close(padded[..., 3:6], expected, rtol=0, atol=0)
        for i, t in enumerate(self.lengths.tolist()):
            stop = t + (1 - t) % 4
            speed = self.x[i, t-1, :3] - self.x[i, max(0,t-2), :3]
            torch.testing.assert_close(padded[i, t:stop, 3:6], speed.expand(stop-t, 3),
                                       rtol=1e-5, atol=2e-6)
            self.assertTrue((padded[i, stop:, 3:6] == 0).all())
            self.assertTrue((padded[i, t:, 6:] == self.x[i, t-1, 6:]).all())
        torch.testing.assert_close(self.x, before, equal_nan=True)

    def test_independent_and_batched_encoding(self):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z, valid = encode_vae_batch(self.vae, self.proc, self.x, self.lengths)
        self.assertEqual(z.dtype, torch.float32)
        self.assertEqual(valid.dtype, torch.bool)
        self.assertEqual(z.shape, (len(self.x), 6, 76, 23))
        self.assertTrue(torch.isfinite(z).all())
        self.assertEqual(valid.shape, (len(self.x), 76, 23))
        self.assertTrue((valid == valid[..., :1]).all())
        stats = latent_stats(self.vae, "cpu")
        for i, n in enumerate(self.lengths.tolist()):
            v, mask = encode_vae_batch(self.vae, self.proc, self.x[i, :n], stats=stats)
            l = 1 + (n + 2) // 4
            self.assertEqual(valid[i, :, 0].sum().item(), l)
            self.assertTrue(mask.all())
            torch.testing.assert_close(z[i, :, :l], v[0])
        self.assertLess(z.abs().max().item(), 150.0)

    def test_prefix_does_not_include_future_or_first_displacement(self):
        x = self.x[-1:, :18]
        z, _ = encode_vae_batch(self.vae, self.proc, x)
        mean, std = latent_stats(self.vae, "cpu")
        for n in [1, 5, 9, 13, 17]:
            normalized = self.proc.normalize(x[:, :n]).reshape(1, n, 23, 6)
            saved = normalized.clone()
            raw = encode_vae_prefix(self.vae, self.proc, normalized)
            torch.testing.assert_close((raw - mean) / std, z[:, :, :1 + n // 4], atol=2e-6, rtol=1e-6)
            torch.testing.assert_close(saved, normalized)
            physical = self.proc.denormalize(self.vae.x.flatten(2))
            self.assertLess(physical[0, 0, 3:6].abs().max().item(), 1e-7)
        with self.assertRaises(ValueError):
            encode_vae_prefix(self.vae, self.proc, normalized[:, :8])

    def test_ar_uses_exported_translation(self):
        x = self.x[-1:, :9].clone()
        x[:, 1:, 0] += 20
        x[:, 1:, 2] -= 12
        x[:, 1:, 4] += 5
        normalized = self.proc.normalize(x).reshape(1, 9, 23, 6)
        encode_vae_prefix(self.vae, self.proc, normalized)
        physical = self.proc.denormalize(self.vae.x.flatten(2))
        torch.testing.assert_close(physical[..., :3], self.x[-1:, :9, :3])
        torch.testing.assert_close(physical[:, 1:, 3:6], self.x[-1:, 1:9, 3:6])

    def test_invalid_lengths_and_stats(self):
        for n in [[0], [-1], [299], [2, 3], [1.5]]:
            with self.assertRaises(ValueError):
                encode_vae_batch(self.vae, self.proc, self.x[-1:], n)
        for bad in [0, -1, float("nan"), float("inf")]:
            self.vae.config.latents_std[-1] = bad
            with self.assertRaises(ValueError):
                latent_stats(self.vae, "cpu")


def _processor(tmp_path):
    def block(n):
        return dict(mean=[0.01] * n, std=[0.5] * n)

    stats = dict(transl=block(3), transl_vel=block(3), global_orient=dict(rotation_6d=block(6)),
                 body_pose=dict(rotation_6d=block(126)))
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(stats))
    return PRISMMotionProcessor(path)


def test_tiny_vae_chunking_and_training_match_calibration(tmp_path, monkeypatch):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(4317)
            _verify_model(tmp_path, monkeypatch)
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def _verify_model(tmp_path, monkeypatch):
    monkeypatch.setenv("PRISM_VAE_2D_CHUNKED_ENCODE", "1")
    monkeypatch.setenv("PRISM_VAE_2D_ENCODE_CHUNK_FRAMES", "4")
    vae = AutoencoderKLPrism2DTK(
        base_dim=8, z_dim=16, num_res_blocks=1,
        latents_mean=[0.2] * 16, latents_std=[0.75] * 16,
    ).eval()
    proc = _processor(tmp_path)
    mean, std = latent_stats(vae, "cpu")
    lengths = torch.arange(1, 19)
    x = torch.randn(len(lengths), 18, 138)
    x[..., :3] *= 0.05
    x[torch.arange(18) >= lengths[:, None]] = float("nan")
    z, valid = encode_vae_batch(vae, proc, x, lengths)
    assert torch.isfinite(z).all()
    assert z.shape == (18, 16, 6, 23)
    assert torch.equal(valid[:, :, 0].sum(-1), (lengths + 2)//4 + 1)
    packed = prepare_motion138(x, lengths, 4)
    ref = DiagonalGaussianDistributionNd(vae.encode(proc.normalize(packed).reshape(18, 21, 23, 6))).mode()
    torch.testing.assert_close(z, (ref - mean) / std, rtol=0, atol=0)
    decoded = vae.decode(z * std + mean)
    assert decoded.shape == (18, 21, 23, 6)
    errors = {"batch_single": 0., "prefix": 0., "batch_decode": 0., "chunk": 0.}

    def check(key, a, b):
        errors[key] = max(errors[key], (a-b).abs().max().item())
        torch.testing.assert_close(a, b, rtol=5e-5, atol=2e-5)

    for i, n in enumerate(lengths.tolist()):
        solo, _ = encode_vae_batch(vae, proc, x[i, :n])
        check("batch_single", solo, z[i:i+1, :, :solo.shape[2]])
        check("batch_decode", vae.decode(solo * std + mean)[:, :n], decoded[i:i+1, :n])
    for t in [1, 5, 9, 13, 17]:
        prefix = proc.normalize(packed[-1:, :t]).reshape(1, t, 23, 6)
        mode = encode_vae_prefix(vae, proc, prefix)
        check("prefix", (mode - mean)/std, z[-1:, :, :1 + t // 4])
    for chunk in [8, 16]:
        monkeypatch.setenv("PRISM_VAE_2D_ENCODE_CHUNK_FRAMES", str(chunk))
        z2, _ = encode_vae_batch(vae, proc, x, lengths)
        check("chunk", z2, z)
    trainer = object.__new__(PrismTrainer)
    torch.nn.Module.__init__(trainer)
    trainer.bundle = SimpleNamespace(vae=vae, latent_sample_method="mode", load_model=lambda: None)
    trainer.processor, trainer.latents_mean, trainer.latents_std = proc, mean, std
    check("chunk", trainer.encode_motion(x, lengths), z)
    for k in range(1, 19):
        mask = trainer.create_condition_mask(z, 1.0, k, lengths)
        target = valid & mask[:, 0]
        assert target.any((1, 2)).all()
        expected = torch.minimum(valid[:, :, 0].sum(-1)-1, torch.tensor(1 + (k-1)//4))
        assert torch.equal((~mask[:, 0, :, 0]).sum(-1), expected)
    # Check the train_step path including the optional auxiliary loss.
    trainer.bundle.transformer = torch.nn.Linear(1, 1)
    trainer.bundle.transformer.config = SimpleNamespace(patch_size=(1, 1))
    trainer.scheduler = SimpleNamespace(timesteps=torch.ones(1))
    trainer.condition_num_frames = 5
    trainer.frame_condition_rate = 1.
    trainer.prompt_drop_rate = 0.
    trainer.use_fp16_autocast = trainer.log_channel_loss = False
    trainer.translation_loss_weight = 0.5
    trainer.add_flow_noise = lambda latent, ts: (latent, torch.ones_like(latent))
    with torch.enable_grad():
        pred = torch.zeros_like(z, requires_grad=True)
        trainer.bundle.predict_flow = lambda **kw: pred
        active = valid & trainer.create_condition_mask(z, 1., 5, lengths)[:, 0]

        def auxiliary(out, latent, noisy, prediction, full_mask, counts):
            torch.testing.assert_close(counts, lengths)
            check("train_vs_calibration", latent, z2)
            assert torch.equal(full_mask.bool(), active[:, None].expand_as(full_mask))
            out["loss"] = out["loss"] + ((prediction - 1).square() * full_mask).sum() / full_mask.sum()
            out["aux_called"] = True

        errors["train_vs_calibration"] = 0.
        trainer.auxiliary_loss = auxiliary
        result = trainer.train_step(dict(
            motion=x, num_frames=lengths, t5_text_embeds=torch.ones(len(x), 3, 4),
            t5_text_mask=torch.ones(len(x), 3),
        ))
        assert result["aux_called"]
        result["loss"].backward()
        assert torch.equal(pred.grad.ne(0), active[:, None].expand_as(pred))
    assert errors["train_vs_calibration"] == 0.0
