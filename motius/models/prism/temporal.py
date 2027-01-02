"""PRISM causal VAE time axis and motion138 encoding shared by training and audits."""

from __future__ import annotations

import math

import torch


def covered_latents(lengths: torch.Tensor, scale: int) -> torch.Tensor:
    """Valid targets include an incomplete final group, padded on the right."""
    if scale < 1:
        raise ValueError("Temporal scale must be positive")
    return torch.where(lengths > 0, 1 + (lengths + scale - 2) // scale, 0)


def aligned_prefix_frames(frames: int, scale: int) -> int:
    """Number of observed frames ending at a complete latent boundary."""
    if frames < 1 or scale < 1:
        raise ValueError("Prefix length and temporal scale must be positive")
    return 1 + scale * ((frames - 1) // scale)


def _lengths(lengths, batch: int, frames: int, device) -> torch.Tensor:
    if lengths is None:
        return torch.full((batch,), frames, device=device, dtype=torch.long)
    n = torch.as_tensor(lengths, device=device).reshape(-1)
    if n.numel() != batch or n.dtype == torch.bool or n.is_floating_point() or n.is_complex():
        raise ValueError("Expected one integer frame count per batch element")
    if ((n < 1) | (n > frames)).any():
        raise ValueError(f"Frame counts must be in [1, {frames}]")
    return n.long()


def pad_to_chunks(motion: torch.Tensor, lengths, scale: int) -> torch.Tensor:
    """Right-pad arbitrary feature sequences. Motion138 additionally needs fresh deltas."""
    batch, frames, channels = motion.shape
    if min(batch, frames, scale) < 1:
        raise ValueError("Batch, motion length and temporal scale must be positive")
    canvas = 1 + ((frames + scale - 2) // scale) * scale
    if lengths is None and frames == canvas:
        return motion.clone()
    n = _lengths(lengths, batch, frames, motion.device)
    positions = torch.arange(canvas, device=motion.device).minimum(n[:, None] - 1)
    return motion.gather(1, positions.unsqueeze(-1).expand(-1, -1, channels))


def prepare_motion138(motion: torch.Tensor, lengths, scale: int) -> torch.Tensor:
    """Continue the terminal displacement only to the end of its causal group.

    The VAE sees both absolute positions and finite differences. Hold the last
    pose, use zero velocity for single-frame clips, and keep fully masked groups
    stationary. Never use an observation beyond the true end of a clip.
    """
    if motion.ndim != 3 or motion.shape[-1] != 138 or not motion.is_floating_point():
        raise ValueError("Expected unnormalized floating point motion138 [B,T,138]")
    x = pad_to_chunks(motion.float(), lengths, scale)
    n = _lengths(lengths, motion.shape[0], motion.shape[1], motion.device)
    batch = torch.arange(len(n), device=x.device)
    velocity = x[batch, n - 1, :3] - x[batch, (n - 2).clamp_min(0), :3]
    missing = (1 - n).remainder(scale)
    extra = (torch.arange(x.shape[1], device=x.device) + 1 - n[:, None]).clamp_min(0)
    x[..., :3] += extra.minimum(missing[:, None])[..., None] * velocity[:, None]
    x[:, 0, 3:6] = 0
    x[:, 1:, 3:6] = x[:, 1:, :3] - x[:, :-1, :3]
    return x


def latent_stats(vae, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain the normalization paired with the frozen decoder and Transformer."""
    config = vae.config
    mean, std = config.latents_mean, config.latents_std
    dim = int(config.z_dim)
    if (len(mean) != dim or len(std) != dim
            or not all(math.isfinite(x) for x in mean)
            or not all(math.isfinite(x) and x > 0 for x in std)):
        raise ValueError(f"Invalid PRISM latent statistics for {dim} channels")
    return tuple(torch.as_tensor(values, dtype=torch.float32, device=device).view(1, dim, 1, 1)
                 for values in (mean, std))


def _posterior(vae, processor, x: torch.Tensor, method: str) -> torch.Tensor:
    batch, frames, _ = x.shape
    normalized = processor.normalize(x).reshape(batch, frames, 23, 6)
    params = vae.encode(normalized)
    expected = (batch, 2 * int(vae.config.z_dim),
                1 + (frames - 1) // int(vae.config.scale_factor_temporal), 23)
    if tuple(params.shape) != expected:
        raise ValueError(f"Unexpected PRISM VAE output {tuple(params.shape)}, expected {expected}")
    # DiagonalGaussianDistributionNd packs [mean, logvar] along channels.
    if method == "mode":
        return params.chunk(2, dim=1)[0].float()
    if method == "sample":
        from motius.models.prism.gaussian_distribution import DiagonalGaussianDistributionNd
        return DiagonalGaussianDistributionNd(params).sample().float()
    raise ValueError(f"Unknown PRISM latent sample method {method!r}")


@torch.no_grad()
def encode_vae_batch(vae, processor, motion: torch.Tensor, lengths=None, *,
                     stats=None, method: str = "mode") -> tuple[torch.Tensor, torch.Tensor]:
    """Encode raw [B,T,138] to normalized [B,C,L,23] and bool valid [B,L,23].

    The returned mask includes the last partially filled latent, but excludes
    extra groups contributed only by longer clips in the batch. Use this mask
    before reducing statistics. Inputs and outputs stay on the motion device.
    """
    if motion.ndim == 2:
        motion = motion.unsqueeze(0)
    scale = int(vae.config.scale_factor_temporal)
    with torch.autocast(motion.device.type, enabled=False):
        x = prepare_motion138(motion, lengths, scale)
        z = _posterior(vae, processor, x, method)
        mean, std = latent_stats(vae, z.device) if stats is None else stats
        z = (z - mean.to(z)) / std.to(z)
    n = (torch.full((z.size(0),), motion.size(1), device=z.device, dtype=torch.long)
         if lengths is None else torch.as_tensor(lengths, device=z.device).long().reshape(-1))
    valid = torch.arange(z.size(2), device=z.device) < covered_latents(n, scale)[:, None]
    return z, valid.unsqueeze(-1).expand(-1, -1, z.size(3))


@torch.no_grad()
def encode_vae_prefix(vae, processor, normalized_motion: torch.Tensor) -> torch.Tensor:
    """Encode an aligned, already-normalized [B,T,23,6] prefix to raw posterior mode.

    AR carry-over comes from the decoder. Use the same XZ rollout and absolute
    height as motion export, then clear the inherited first displacement. The
    caller applies checkpoint latent statistics once, as for an external prefix.
    """
    if normalized_motion.ndim != 4 or normalized_motion.shape[-2:] != (23, 6):
        raise ValueError("Expected normalized PRISM prefix [B,T,23,6]")
    scale = int(vae.config.scale_factor_temporal)
    frames = normalized_motion.size(1)
    if aligned_prefix_frames(frames, scale) != frames:
        raise ValueError(f"Prefix length {frames} must equal 1 + k*{scale} before encoding")
    with torch.autocast(normalized_motion.device.type, enabled=False):
        x = processor.denormalize(normalized_motion.float().flatten(2))
        x[..., :3] = processor.inv_convert_transl(x[..., :6], "xz_rollout_y_absolute")
        x = prepare_motion138(x, None, scale)
        return _posterior(vae, processor, x, "mode")
