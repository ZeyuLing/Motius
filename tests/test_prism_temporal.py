"""Regression tests for a causal VAE with one initial frame and 4-frame groups."""
from types import SimpleNamespace
import torch

from motius.models.prism.temporal import covered_latents, pad_to_chunks
from motius.trainers.prism import PrismTrainer


def test_coverage_at_every_tail_length():
    lengths = torch.arange(602)
    for scale in (1, 2, 4, 8):
        counts = covered_latents(lengths, scale)
        assert counts[0].item() == 0
        decoded = 1 + (counts[1:] - 1) * scale
        assert (decoded >= lengths[1:]).all()
        assert (decoded - lengths[1:] < scale).all()


def test_partial_chunk_has_training_target_and_no_padding_leak():
    sample = torch.arange(12).float().view(1, 12, 1).expand(4, -1, 138)
    lengths = torch.tensor([9, 10, 11, 12])
    out = pad_to_chunks(sample, lengths, 4)
    assert out.shape == (4, 13, 138)
    assert torch.equal(out[:, -1, 0], lengths - 1)
    assert torch.equal(out[0, 9:], out[0, 8].expand(4, -1))
    obj = SimpleNamespace(bundle=SimpleNamespace(
        vae=SimpleNamespace(config=SimpleNamespace(scale_factor_temporal=4))))
    mask = PrismTrainer.create_padding_mask(obj, lengths, 4, 4, 23, 'cpu')
    assert mask[:, :, 0].sum(-1).tolist() == [3, 4, 4, 4]
    assert mask[:, -1, :].sum(-1).tolist() == [0, 23, 23, 23]


def test_training_loss_reaches_only_real_chunks_after_prefix():
    from diffusers import FlowMatchEulerDiscreteScheduler

    lengths = torch.tensor([9, 10, 11, 12, 13])
    motion = torch.ones(5, 13, 138)
    motion[torch.arange(13)[None] >= lengths[:, None]] = torch.nan
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(patch_size=(1, 1))
    predictions = torch.zeros(5, 16, 4, 23, requires_grad=True)

    def encode(x):
        # Keep the production encoder path through motion138 preparation,
        # normalization, posterior mode and the valid-token mask.
        assert x.isfinite().all()
        assert x.shape == (5, 13, 23, 6)
        assert not x[..., 0, 3:6].any()
        return torch.zeros(5, 32, 4, 23)

    def predict(**kwargs):
        mask = kwargs['hidden_states_mask']
        assert mask[:, :, 0].sum(1).tolist() == [3, 4, 4, 4, 4]
        return predictions

    trainer = object.__new__(PrismTrainer)
    trainer.bundle = SimpleNamespace(
        transformer=model, predict_flow=predict,
        vae=SimpleNamespace(config=SimpleNamespace(scale_factor_temporal=4, z_dim=16), encode=encode),
        load_model=lambda: None, latent_sample_method="mode",
    )
    trainer.scheduler = FlowMatchEulerDiscreteScheduler()
    trainer.scheduler.set_timesteps(1000)
    trainer.condition_num_frames = 5
    trainer.frame_condition_rate = 1.
    trainer.prompt_drop_rate = 0.
    trainer.use_fp16_autocast = trainer.log_channel_loss = False
    trainer.translation_loss_weight = .5
    trainer.processor = SimpleNamespace(normalize=lambda x: x)
    trainer.latents_mean = torch.zeros(1, 16, 1, 1)
    trainer.latents_std = torch.ones(1, 16, 1, 1)
    trainer.add_flow_noise = lambda z, t: (z, torch.ones_like(z))
    out = trainer.train_step(dict(
        motion=motion, num_frames=lengths, t5_text_embeds=torch.ones(5, 4, 64),
        t5_text_mask=torch.ones(5, 4),
    ))
    out["loss"].backward()
    active = predictions.grad.ne(0)
    assert not active[:, :, :2].any()
    assert active[:, :, 2].all()
    assert not active[0, :, 3].any()
    assert active[1:, :, 3].all()


def test_batched_padding_matches_single_clip_with_garbage_after_endpoint():
    lengths = torch.tensor([1, 2, 5, 6, 101, 102, 103, 104, 105])
    x = torch.arange(105).float().view(1, -1, 1).expand(len(lengths), -1, 1).clone()
    x[torch.arange(105)[None] >= lengths[:, None]] = torch.nan
    padded = pad_to_chunks(x, lengths, 4)
    assert padded.isfinite().all()
    for i, n in enumerate(lengths.tolist()):
        solo = pad_to_chunks(x[i:i + 1, :n], None, 4)
        torch.testing.assert_close(padded[i:i + 1, :solo.shape[1]], solo)
