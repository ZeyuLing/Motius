from diffusers import DiffusionPipeline
from einops import rearrange
import numpy as np
import torch
from transformers import PreTrainedTokenizer, UMT5EncoderModel
from motius.models.prism.autoencoder_kl_2d import AutoencoderKLPrism2DTK
from motius.motion.representation.prism import PRISMMotionProcessor
from motius.models.prism.network import PrismTransformerMotionModel
from motius.models.prism.temporal import (
    aligned_prefix_frames,
    covered_latents,
    encode_vae_prefix,
)
from diffusers.schedulers import (
    FlowMatchEulerDiscreteScheduler,
)
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from mmengine import print_log
from diffusers.utils.torch_utils import randn_tensor
from motius.motion.representation.rotation import (
    matrix_to_quaternion,
    quaternion_to_axis_angle,
    rotation_6d_to_matrix,
)


def _guidance_steps(
    guidance_scale: float,
    guidance_schedule: Optional[Sequence[float]],
    num_steps: int,
) -> Tuple[float, ...]:
    """Explicit scales are indexed by solver step. Scalar calls retain Wan's CFG switch."""
    if num_steps < 1:
        raise ValueError("num_inference_steps must be positive")
    if guidance_schedule is None:
        if not np.isfinite(guidance_scale):
            raise ValueError("guidance_scale must be finite")
        return (max(float(guidance_scale), 1.0),) * num_steps
    steps = tuple(float(x) for x in guidance_schedule)
    if len(steps) != num_steps or not all(np.isfinite(x) and x >= 0 for x in steps):
        raise ValueError("guidance_schedule needs one finite nonnegative scale per step")
    return steps


def rotation_6d_to_axis_angle(value):
    matrix = rotation_6d_to_matrix(value, convention="column")
    return quaternion_to_axis_angle(matrix_to_quaternion(matrix))


def _blend_boundaries(motion, boundaries, protected_frames=0, width=5):
    """Centered, tapered smoothing using real context on both sides of a join."""
    # Use the original samples for every window, including overlapping joins.
    frames = motion.shape[1]
    if frames < 3 or width < 1:
        return motion
    device = motion.device
    t = torch.arange(frames, device=device)
    strength = torch.zeros(frames, device=device)
    for boundary in boundaries:
        distance = (t + 0.5 - int(boundary)).abs()
        strength = torch.maximum(strength, (1 - distance / width).clamp_min(0))
    strength[:protected_frames] = 0
    where = torch.nonzero(strength > 0).flatten()
    if not len(where):
        return motion
    offsets = torch.arange(-width, width + 1, device=device)
    # Shrink symmetrically at clip edges to preserve constants and ramps.
    radius = torch.minimum(where, frames - 1 - where)
    weights = torch.exp(-2 * (offsets.float() / width).square())
    weights = weights * (offsets.abs() <= radius[:, None])
    weights /= weights.sum(dim=1, keepdim=True)
    indices = (where[:, None] + offsets).clamp(0, frames - 1)
    center = motion[:, where].float()
    delta = motion[:, indices].float() - center.unsqueeze(2)
    filtered = (delta * weights[None, :, :, None, None]).sum(2)
    out = motion.clone()
    out[:, where] = (center + strength[None, where, None, None] * filtered).to(motion.dtype)
    return out


class PrismARPipeline(DiffusionPipeline):
    """Autoregressive Text-to-Motion Pipeline.

    This pipeline generates long motion sequences by autoregressively generating
    multiple segments. Each segment uses the last frame of the previous segment
    as the first frame condition for the next segment.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        text_encoder: UMT5EncoderModel,
        vae: AutoencoderKLPrism2DTK,
        scheduler: FlowMatchEulerDiscreteScheduler,
        smpl_processor: PRISMMotionProcessor,
        transformer: PrismTransformerMotionModel,
        expand_timesteps: bool = True,
        is_causal: bool = False,
        dtype: Optional[torch.dtype] = None,
    ):
        device = next(transformer.parameters()).device
        super().__init__()

        def _module_dtype(module, fallback: torch.dtype = torch.float32) -> torch.dtype:
            if module is None:
                return fallback
            try:
                return next(module.parameters()).dtype
            except StopIteration:
                return fallback

        if dtype is None:
            vae_dtype = _module_dtype(vae)
            text_dtype = _module_dtype(text_encoder, vae_dtype)
            transformer_dtype = _module_dtype(transformer, vae_dtype)
            processor_dtype = _module_dtype(smpl_processor, torch.float32)
        else:
            vae_dtype = text_dtype = transformer_dtype = processor_dtype = dtype

        self.register_modules(
            vae=vae.to(device, vae_dtype),
            text_encoder=text_encoder.to(device, text_dtype),
            tokenizer=tokenizer,
            transformer=transformer.to(device, transformer_dtype),
            scheduler=scheduler,
        )

        self.register_to_config(
            expand_timesteps=expand_timesteps,
            is_causal=is_causal,
        )

        # ========== SPECTRAL KT-RoPE CONFIG VERIFICATION ==========
        # Verify that spectral RoPE parameters are preserved in transformer config
        if hasattr(transformer, 'config'):
            joint_pos_mode = getattr(transformer.config, 'joint_pos_mode', 'sequential')
            print_log(f"[PRISM Pipeline] Loaded transformer with joint_pos_mode='{joint_pos_mode}'")

            if joint_pos_mode in {"spectral", "spectral_unified"}:
                num_spectral_modes = getattr(transformer.config, 'num_spectral_modes', 4)
                spectral_scale = getattr(transformer.config, 'spectral_scale', None)
                print_log(f"  ├─ num_spectral_modes={num_spectral_modes}")
                print_log(f"  └─ spectral_scale={spectral_scale}")
                print_log(
                    f"[PRISM Pipeline] {joint_pos_mode} KT-RoPE mode ACTIVE - "
                    "inference will use kinematic tree embeddings"
                )
            elif joint_pos_mode == "dfs":
                print_log(f"[PRISM Pipeline] DFS mode ACTIVE - inference will use depth-first-search joint ordering")
            else:
                print_log(f"[PRISM Pipeline] Sequential mode (default) - inference will use standard sequential indices")
        else:
            print_log("[PRISM Pipeline] Warning: transformer has no config - cannot verify RoPE mode")
        # ============================================================

        self.smpl_processor: PRISMMotionProcessor = smpl_processor.to(device, processor_dtype)

        self.latents_mean = torch.tensor(
            vae.config.latents_mean, dtype=vae_dtype, device=device
        ).view(1, self.vae.config.z_dim, 1, 1)

        self.latents_std = torch.tensor(
            vae.config.latents_std, dtype=vae_dtype, device=device
        ).view(1, self.vae.config.z_dim, 1, 1)

        self.vae_scale_factor_temporal = vae.config.scale_factor_temporal

        # KAFS-Inference: Per-joint adaptive timestep scaling
        # Shape: [num_joints] with values in range [0.85, 1.15] based on kinematic depth
        self._kafs_alpha_map = None
        self._kafs_mode = "none"  # Tracks which KAFS mode is active

    def prepare_latents(
        self,
        batch_size: int,
        num_channels_latents: int = 16,
        num_frames: int = 81,
        num_joints: int = 23,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        first_frame_latents: Optional[torch.Tensor] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare latents for denoising with optional prefix-frame conditioning.

        Args:
            batch_size: Number of samples in the batch.
            num_channels_latents: Number of latent channels.
            num_frames: Number of motion frames.
            num_joints: Number of joints.
            dtype: Data type for tensors.
            device: Device to place tensors on.
            first_frame_latents: Optional encoded condition latents [B, C, T_cond, J].

        Returns:
            latents: Random noise tensor [B, C, T_latent, J].
            condition: Condition tensor with prefix frames encoded [B, C, T_latent, J].
            first_frame_mask: Mask indicating which positions to denoise [B, C, T_latent, J].
                0 for condition positions, 1 for positions to denoise.
        """
        scale = int(self.vae_scale_factor_temporal)
        num_latent_frames = 1 + (num_frames + scale - 2) // scale
        shape = (
            batch_size,
            num_channels_latents,
            num_latent_frames,
            num_joints,
        )

        # Keep the original seeded draw, including its dtype. Only the network
        # input is rounded again on later steps. The ODE state stays in FP32.
        latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype).float()

        # Create condition tensor and mask
        condition = torch.zeros_like(latents)
        first_frame_mask = torch.ones_like(latents, dtype=torch.bool)

        if first_frame_latents is not None:
            # first_frame_latents: [B, C, T_cond, J] or [1, C, T_cond, J]
            # Expand batch dimension if needed
            if first_frame_latents.shape[0] == 1 and batch_size > 1:
                first_frame_latents = first_frame_latents.expand(batch_size, -1, -1, -1)
            if first_frame_latents.shape[0] != batch_size:
                raise ValueError("Expected one shared prefix or one per prompt")
            cond_latent_frames = min(first_frame_latents.shape[2], num_latent_frames)
            condition[:, :, :cond_latent_frames, :] = first_frame_latents[:, :, :cond_latent_frames, :]
            first_frame_mask[:, :, :cond_latent_frames, :] = False

        return latents, condition, first_frame_mask


    def set_kafs_alpha(self, mode="none", alpha_vals=None, device=None):
        """Set the backend default. Per-call overrides leave this state alone."""
        self._kafs_alpha_map = self._kafs_coefficients(
            mode, self.vae.device if device is None else device, alpha_vals
        )
        self._kafs_mode = mode

    @staticmethod
    def _kafs_coefficients(mode, device, alpha_vals=None):
        if mode in ("none", "uniform"):
            return None  # Exactly the same scheduler labels and Euler updates.
        if mode == "depth_driven":
            # Published manual bands retained for existing checkpoints.
            alpha_vals = torch.tensor([
                1.000,         # Translation (global trajectory) -> baseline schedule
                1.000,         # Pelvis (root) -> baseline schedule
                0.975, 0.975,  # L_Hip, R_Hip
                0.975,         # Spine1
                0.950, 0.950,  # L_Knee, R_Knee
                0.950,         # Spine2
                0.925, 0.925,  # L_Ankle, R_Ankle
                0.925,         # Spine3
                0.900, 0.900,  # L_Foot, R_Foot
                0.950,         # Neck
                0.925, 0.925,  # L_Collar, R_Collar
                0.925,         # Head
                0.900, 0.900,  # L_Shoulder, R_Shoulder
                0.875, 0.875,  # L_Elbow, R_Elbow
                0.850, 0.850,  # L_Wrist, R_Wrist (deepest -> most low-noise refinement)
            ], dtype=torch.float32, device=device)

        elif mode == "tree_depth":
            from motius.models.prism.network.motion_rope import SMPL_22_PARENTS
            depth = [0]  # translation
            for parent in SMPL_22_PARENTS:
                depth.append(0 if parent < 0 else depth[parent + 1] + 1)
            alpha_vals = 1 - 0.15 * torch.tensor(depth, device=device).float() / max(depth)
        elif mode == "random":
            generator = torch.Generator(device=device).manual_seed(42)
            alpha_vals = torch.rand(23, generator=generator, device=device,
                                    dtype=torch.float32) * 0.30 + 0.85
        elif mode == "custom" and alpha_vals is not None:
            alpha_vals = torch.as_tensor(alpha_vals, dtype=torch.float32, device=device)
            if (alpha_vals.numel() != 23 or alpha_vals.shape[-1] != 23
                    or not torch.isfinite(alpha_vals).all() or (alpha_vals <= 0).any()):
                raise ValueError("KAFS requires 23 finite positive coefficients")
            if torch.all(alpha_vals == 1):
                return None
        else:
            raise ValueError(f"Invalid KAFS mode or missing coefficients: {mode}")
        return alpha_vals.reshape(1, 1, 1, 23)


    @staticmethod
    def _load_condition_smplx_dict(motion_path: str) -> Dict[str, np.ndarray]:
        """Load a prefix-condition motion from SMPL-X npz or official 272 npy."""
        if str(motion_path).endswith(".npy"):
            motion_272 = np.load(motion_path)
            if motion_272.ndim != 2 or motion_272.shape[-1] != 272:
                raise ValueError(
                    f"Expected official MotionStreamer-272 array for {motion_path}, "
                    f"got shape={motion_272.shape}"
                )
            from motius.motion.representation.motion272 import motion272_to_motion135

            motion135 = motion272_to_motion135(motion_272)
            rot6d = motion135[:, 3:].reshape(-1, 22, 6)
            rot = rotation_6d_to_matrix(rot6d, convention="row")
            axis_angle = quaternion_to_axis_angle(matrix_to_quaternion(rot))
            root = motion135[:, :3]
            return {
                "transl": root.astype(np.float32),
                "global_orient": axis_angle[:, 0].astype(np.float32),
                "body_pose": axis_angle[:, 1:].reshape(rot.shape[0], -1).astype(np.float32),
                "mocap_framerate": np.asarray(30.0, dtype=np.float32),
            }
        return dict(np.load(motion_path))

    def load_condition_pose(self, motion_path: str, condition_num_frames: int = 1) -> torch.Tensor:
        """Load and process a condition pose from SMPL-X npz or official 272 npy.

        Args:
            motion_path: Path to the motion file containing condition data.
            condition_num_frames: Number of observed prefix frames to use.

        Returns:
            Processed motion tensor of shape [1, T_cond, J, C] ready for VAE encoding.
            Where C=6 (6D rotation representation), J=num_joints.
            VAE expects [B, T, K, C] format.
        """
        condition_num_frames = max(1, int(condition_num_frames))
        device = self.vae.device
        dtype = self.vae.dtype

        smplx_dict = self._load_condition_smplx_dict(motion_path)
        # [T, D] where D = J * 6
        motion = (
            self.smpl_processor.smplx_dict_to_motion_vector(smplx_dict)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
        )

        # Normalize the raw motion vector to the VAE's training distribution.
        # PrismBundle.encode_motion (training) applies smpl_pose_processor.normalize
        # before VAE.encode, so the VAE operates in *normalized* motion space.
        # The pipeline's encode_motion does NOT normalize (it is also reused for the
        # already-normalized last-frame in autoregressive chaining), so the raw GT
        # prefix must be normalized HERE to stay train/inference consistent. Skipping
        # this makes the condition latents out-of-distribution, so the prefix/first
        # frame condition does not take effect (jitter + condition frames diverge
        # from the input).
        motion = self.smpl_processor.normalize(motion)

        # [B, T, D] -> [B, T, J, 6]
        motion = rearrange(motion, "b t (j d) -> b t j d", d=6)

        used_frames = aligned_prefix_frames(
            min(condition_num_frames, motion.shape[1]), self.vae_scale_factor_temporal
        )
        if used_frames != condition_num_frames:
            print_log(
                f"Condition pose requested {condition_num_frames} frames. "
                f"Using {used_frames} observed frames aligned to complete VAE groups."
            )
        motion = motion[:, :used_frames]

        # Return in VAE expected format: [B, T, J, C]
        return motion.to(device=device, dtype=dtype)

    def extract_last_frame_motion(self, motion_vec: torch.Tensor,
                                  num_frames: int = 1) -> torch.Tensor:
        """Extract the trailing frames from decoded motion for autoregressive
        conditioning.

        Conditioning the next segment on a single frame only pins position, so the
        model is free to pick an arbitrary starting velocity at the junction (a
        visible jerk between segments). Carrying several trailing frames conveys
        velocity/trajectory and matches the multi-frame prefix the model was
        trained with (TP2M cond 5/9), yielding a continuous transition.

        Args:
            motion_vec: Decoded motion tensor of shape [B, T, J, C] from VAE.
            num_frames: Number of trailing frames to carry over.

        Returns:
            Trailing motion tensor of shape [B, num_frames, J, C] ready for VAE
            encoding.
        """
        num_frames = aligned_prefix_frames(
            max(1, min(int(num_frames), motion_vec.shape[1])), self.vae_scale_factor_temporal
        )
        return motion_vec[:, -num_frames:, :, :]  # [B, k, J, C]

    @torch.no_grad()
    def encode_motion(
        self,
        motion: torch.Tensor,
    ) -> torch.Tensor:
        """Encode motion to VAE latent space.

        Args:
            motion: Motion tensor of shape [B, T, J, C] where C=6 (6D rotation).
                This is the format expected by VAE.encode().

        Returns:
            Latent tensor of shape [B, Z_dim, T_latent, J].
        """
        z = encode_vae_prefix(self.vae, self.smpl_processor, motion)
        return (z - self.latents_mean) / self.latents_std

    @torch.no_grad()
    def generate_single_segment(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        first_frame_motion: Optional[torch.Tensor] = None,
        num_frames: int = 129,
        valid_num_frames: Optional[Union[int, Sequence[int]]] = None,
        num_joints: int = 23,
        num_inference_steps: int = 50,
        guidance_scale: float = 2.0,
        max_sequence_length: int = 256,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        kafs_mode: Optional[str] = None,
        guidance_schedule: Optional[Sequence[float]] = None,
        legacy_fixed_canvas: bool = False,
    ) -> torch.Tensor:
        """Generate a single motion segment.

        Args:
            prompt: One prompt or an independent batch on a shared canvas.
            legacy_fixed_canvas: Preserve the historical floor-aligned capacity
                for fixed-canvas sequence benchmarks with explicit continuation.
            negative_prompt: Negative prompt for classifier-free guidance.
            first_frame_motion: First frame condition tensor [B, 1, J, C] or None.
            num_frames: Number of frames to generate.
            valid_num_frames: A scalar or one valid frame count per prompt. When set,
                self-attention masks out latent tokens beyond this length while
                still denoising the full generated latent canvas.
            num_joints: Number of joints.
            num_inference_steps: Number of denoising steps.
            guidance_scale: Classifier-free guidance scale.
            guidance_schedule: Optional per-step scales overriding guidance_scale,
                e.g. [1.] * 10 + [5.] * 40 for a 50-step run.
            max_sequence_length: Maximum sequence length for text encoding.
            attention_kwargs: Additional kwargs for attention.

        Returns:
            Decoded motion tensor of shape [B, T, J, C].
        """
        device = next(self.transformer.parameters()).device
        scales = _guidance_steps(guidance_scale, guidance_schedule, num_inference_steps)
        do_cfg = any(x != 1.0 for x in scales)
        prompt = [prompt] if isinstance(prompt, str) else list(prompt)
        batch_size = len(prompt)
        if not batch_size or num_frames < 1:
            raise ValueError("Expected at least one prompt and one motion frame")
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError("Expected one generator per prompt")
        if legacy_fixed_canvas:
            num_frames = aligned_prefix_frames(num_frames, self.vae_scale_factor_temporal)
        if valid_num_frames is None:
            valid_num_frames = num_frames
        lengths = torch.as_tensor(valid_num_frames, dtype=torch.long, device="cpu")
        if lengths.ndim == 0:
            lengths = lengths.expand(batch_size)
        if lengths.shape != (batch_size,) or (lengths < 1).any() or (lengths > num_frames).any():
            raise ValueError("Expected a valid length in [1, num_frames] per prompt")

        # Encode first frame if provided
        first_frame_latents = None
        if first_frame_motion is not None:
            first_frame_latents = self.encode_motion(first_frame_motion)

        # Encode prompt with attention masks
        prompt_embeds, negative_prompt_embeds, _, _ = self.encode_prompt_with_mask(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=do_cfg,
            num_motion_per_prompt=1,
            max_sequence_length=max_sequence_length,
            device=device,
        )

        transformer_dtype = self.transformer.dtype
        prompt_embeds = prompt_embeds.to(transformer_dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

        # Wan attends to a fixed-length zero-padded text sequence. Keep the
        # training convention for both prompt branches, including empty text.
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        sigmas = self.scheduler.sigmas.to(device=device, dtype=torch.float32)
        if len(timesteps) != len(scales) or len(sigmas) != len(scales) + 1:
            raise ValueError("PRISM requires a first-order flow scheduler with a terminal sigma")
        train_steps = float(self.scheduler.config.num_train_timesteps)
        alpha = (self._kafs_alpha_map if kafs_mode is None else
                 self._kafs_coefficients(kafs_mode, device))
        # [step, joint]. Both paths label the exact noise level integrated by
        # the solver. A 0-D timestep multiplied by a BF16 mask rounds to BF16.
        grid = sigmas[:, None]
        if alpha is not None:
            if not self.config.expand_timesteps or alpha.numel() != num_joints:
                raise ValueError("KAFS requires one coefficient and timestep per joint")
            grid = grid.pow(alpha.to(device=device, dtype=torch.float32).reshape(1, -1).reciprocal())
        labels = grid * train_steps
        increments = grid.diff(dim=0)

        # Prepare latents
        num_channels_latents = self.transformer.config.in_channels
        latents, condition, first_frame_mask = self.prepare_latents(
            batch_size=batch_size,
            num_channels_latents=num_channels_latents,
            num_joints=num_joints,
            num_frames=num_frames,
            dtype=transformer_dtype,
            device=device,
            first_frame_latents=first_frame_latents,
            generator=generator,
        )

        valid_latent_frames = covered_latents(
            lengths.to(device=device), int(self.vae_scale_factor_temporal)
        )
        frame_idx = torch.arange(latents.shape[2], device=device)
        valid = frame_idx[None] < valid_latent_frames[:, None]
        motion_mask = valid[:, :, None].expand(-1, -1, num_joints).float()
        latents = torch.where(first_frame_mask, latents, condition)

        for i, t in enumerate(timesteps):
            if self.config.expand_timesteps:
                timestep = torch.where(first_frame_mask[:, 0], labels[i], 0.0).flatten(1)
            else:
                timestep = labels[i].expand(batch_size)
            model_inputs = dict(
                hidden_states=latents.to(transformer_dtype),
                timestep=timestep,
                encoder_hidden_states_mask=None,
                attention_kwargs=attention_kwargs,
                is_causal=self.config.is_causal,
                hidden_states_mask=motion_mask,
            )
            scale = scales[i]
            velocity = self.transformer(
                encoder_hidden_states=prompt_embeds, **model_inputs
            ).float()
            if scale != 1.0:
                uncond = self.transformer(
                    encoder_hidden_states=negative_prompt_embeds, **model_inputs
                ).float()
                velocity = uncond + scale * (velocity - uncond)

            if alpha is None:
                latents = self.scheduler.step(velocity, t, latents, return_dict=False)[0]
            else:
                latents = latents + increments[i] * velocity
            if first_frame_latents is not None:
                latents = torch.where(first_frame_mask, latents, condition)

        # The final causal group may cover up to three extra frames.
        return self.decode_motion(latents)[:, :num_frames]

    @torch.no_grad()
    def __call__(
        self,
        prompts: Union[str, List[str]],
        negative_prompt: Optional[str] = None,
        first_frame_motion_path: Optional[str] = None,
        condition_num_frames: int = 1,
        num_frames_per_segment: Union[int, List[int]] = 129,
        num_joints: int = 23,
        num_inference_steps: int = 50,
        guidance_scale: float = 2.0,
        use_static: bool = False,
        use_smooth: bool = False,
        normalize: bool = True,
        use_blend: bool = True,
        mocap_framerate: float = 30.0,
        gender: str = "neutral",
        max_sequence_length: int = 256,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        overlap_frames: int = 1,
        ar_condition_frames: int = 5,
        use_rollout_trans: Union[bool, str] = "xz_rollout_y_absolute",
        preserve_segment_lengths: bool = False,
        generation_num_frames_per_segment: Optional[Union[int, List[int]]] = None,
        valid_num_frames_per_segment: Optional[Union[int, List[int]]] = None,
        allow_segment_padding: bool = True,
        align_generation_frames: bool = True,
        fixed_generation_canvas: bool = False,
        return_motion_vec: bool = False,
        seed: Optional[int] = None,
        kafs_mode: Optional[str] = None,
        guidance_schedule: Optional[Sequence[float]] = None,
    ) -> Dict:
        """Generate long motion autoregressively from multiple prompts.

        Args:
            guidance_schedule: Optional guidance scales replayed for each solver call.
            prompts: List of text prompts, one for each segment.
                If a single string is provided, it will be wrapped in a list.
            negative_prompt: Negative prompt for classifier-free guidance.
            first_frame_motion_path: Optional path to npz file for first segment's
                prefix-frame condition.
            condition_num_frames: Number of observed frames to condition on for the
                first segment. Values larger than 1 evaluate TP2M-style prefix conditioning.
            num_frames_per_segment: Number of frames per segment (int for all segments, or list of int per segment).
            num_joints: Number of joints in the output motion.
            num_inference_steps: Number of denoising steps per segment.
            guidance_scale: Classifier-free guidance scale.
            use_static: Whether to use static joint refinement.
            use_smooth: Whether to apply smoothing to output motion.
            normalize: Whether to normalize facing direction and ground plane.
            use_blend: Whether to apply segment boundary blending to smooth transitions.
            mocap_framerate: Frame rate of the output motion.
            gender: Gender for SMPL model ('neutral', 'male', 'female').
            max_sequence_length: Maximum sequence length for text encoding.
            attention_kwargs: Additional kwargs for attention.
            overlap_frames: Number of overlapping frames between segments (default 1).
                The last frame of previous segment becomes the first frame of next segment.
            preserve_segment_lengths: Generate enough VAE-aligned frames for each
                segment to survive autoregressive prefix removal, then trim each
                segment contribution back to its requested length.  Use this for
                fixed-boundary evaluation protocols.
            generation_num_frames_per_segment: Optional generation canvas length
                per segment. Defaults to ``num_frames_per_segment``. Benchmark
                runs use this to generate a 360-frame canvas and crop back to
                official lengths.
            valid_num_frames_per_segment: Optional valid length per segment for
                motion self-attention masking. Defaults to the generation length.
            allow_segment_padding: Whether ``preserve_segment_lengths`` may
                repeat the last generated frame when a segment decodes shorter
                than requested. Benchmark protocols should set this false so
                length bugs fail visibly.
            align_generation_frames: Pre-align preserved segment lengths before
                generation. Each solver call internally covers its entire canvas.
            fixed_generation_canvas: Keep every autoregressive model call on the
                requested generation canvas. If the decoded canvas cannot hold
                the requested contribution after removing the carried prefix,
                continue with another call using the same prompt and canvas.
            return_motion_vec: When true, return both the SMPL-X dictionary and
                the decoded normalized motion tensor before translation
                post-processing. This is used by decode-only ablations so the
                same sampled motion can be converted with multiple translation
                policies.

        Returns:
            smplx_dict: Dictionary containing SMPL-X parameters for the full motion.
        """
        generator = None
        if seed is not None:
            device = next(self.transformer.parameters()).device
            generator = torch.Generator(device=device).manual_seed(int(seed))
        # Convert single prompt to list
        if isinstance(prompts, str):
            prompts = [prompts]

        num_segments = len(prompts)
        print_log(f"Generating {num_segments} motion segments autoregressively...")

        # Per-segment frame counts.
        scale = self.vae_scale_factor_temporal

        def _ceil_frames(n: int) -> int:
            n = max(1, int(n))
            if (n - 1) % scale == 0:
                return n
            return ((n - 1 + scale - 1) // scale) * scale + 1

        def _as_segment_list(v: Union[int, List[int]]) -> List[int]:
            if isinstance(v, list):
                if len(v) != num_segments:
                    print_log(
                        f"num_frames_per_segment list length {len(v)} != num_segments {num_segments}; using first value for all."
                    )
                    first = int(v[0] if v else 129)
                    return [first] * num_segments
                return [int(n) for n in v]
            return [int(v)] * num_segments

        requested_segment_lengths = _as_segment_list(num_frames_per_segment)
        generation_requested_lengths = _as_segment_list(
            generation_num_frames_per_segment
            if generation_num_frames_per_segment is not None
            else num_frames_per_segment
        )
        if valid_num_frames_per_segment is None:
            valid_requested_lengths = generation_requested_lengths
        else:
            valid_requested_lengths = _as_segment_list(valid_num_frames_per_segment)

        # Number of trailing frames carried across the autoregressive boundary.
        # Snap to scale*n+1 so the VAE encode/decode of the carried clip is exact
        # (the conditioned region in the next segment is then exactly k frames).
        k_carry = max(1, int(ar_condition_frames))
        k_carry = ((k_carry - 1) // scale) * scale + 1

        if preserve_segment_lengths and not fixed_generation_canvas:
            num_frames_per_segment_list = [
                int(n) + (k_carry if i > 0 else 0)
                for i, n in enumerate(generation_requested_lengths)
            ]
        else:
            num_frames_per_segment_list = [int(n) for n in generation_requested_lengths]
        if align_generation_frames and preserve_segment_lengths:
            num_frames_per_segment_list = [
                _ceil_frames(n) for n in num_frames_per_segment_list
            ]

        if fixed_generation_canvas:
            valid_num_frames_list = [int(n) for n in valid_requested_lengths]
        else:
            valid_num_frames_list = [
                int(n) + (k_carry if preserve_segment_lengths and i > 0 else 0)
                for i, n in enumerate(valid_requested_lengths)
            ]

        # Load first frame condition if provided
        first_frame_motion = None
        if first_frame_motion_path is not None:
            first_frame_motion = self.load_condition_pose(
                first_frame_motion_path,
                condition_num_frames=condition_num_frames,
            )

        # Store all motion segments
        all_motion_segments = []
        raw_decoded_segment_lengths = []
        pretrim_segment_lengths = []
        generation_chunk_frames = []
        valid_chunk_frames = []
        generation_chunk_segment_indices = []
        has_external_prefix = first_frame_motion is not None
        protected_frames = first_frame_motion.shape[1] if has_external_prefix else 0

        # Generate each segment
        with self.progress_bar(total=num_segments) as progress_bar:
            for seg_idx, prompt in enumerate(prompts):
                print_log(
                    f"Generating segment {seg_idx + 1}/{num_segments}: {prompt[:50]}..."
                )

                num_frames_this = num_frames_per_segment_list[seg_idx]
                valid_num_frames_this = valid_num_frames_list[seg_idx]

                if fixed_generation_canvas:
                    target_len = int(requested_segment_lengths[seg_idx])
                    remaining = target_len
                    segment_pieces = []
                    segment_raw_decoded = 0

                    while remaining > 0:
                        prefix_len = (
                            int(first_frame_motion.shape[1])
                            if first_frame_motion is not None
                            else 0
                        )
                        include_external_prefix = (
                            seg_idx == 0
                            and not segment_pieces
                            and has_external_prefix
                        )
                        skip = 0 if include_external_prefix else prefix_len
                        decoded_capacity = aligned_prefix_frames(int(num_frames_this), scale)
                        contribution_capacity = decoded_capacity - skip
                        if contribution_capacity <= 0:
                            raise ValueError(
                                "PRISM fixed generation canvas cannot retain any "
                                f"new frames: canvas={num_frames_this}, "
                                f"prefix={prefix_len}, scale={scale}"
                            )

                        planned_contribution = min(remaining, contribution_capacity)
                        valid_num_frames_this = skip + planned_contribution
                        motion_vec = self.generate_single_segment(
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            first_frame_motion=first_frame_motion,
                            num_frames=num_frames_this,
                            valid_num_frames=valid_num_frames_this,
                            num_joints=num_joints,
                            num_inference_steps=num_inference_steps,
                            guidance_scale=guidance_scale,
                            max_sequence_length=max_sequence_length,
                            generator=generator, kafs_mode=kafs_mode,
                            guidance_schedule=guidance_schedule,
                            legacy_fixed_canvas=True,
                            attention_kwargs=attention_kwargs,
                        )
                        raw_len = int(motion_vec.shape[1])
                        segment_raw_decoded += raw_len
                        generation_chunk_frames.append(int(num_frames_this))
                        valid_chunk_frames.append(int(valid_num_frames_this))
                        generation_chunk_segment_indices.append(seg_idx)

                        actual_skip = min(skip, max(0, raw_len - 1))
                        candidate = motion_vec[:, actual_skip:]
                        take = min(planned_contribution, int(candidate.shape[1]))
                        if take <= 0:
                            raise ValueError(
                                "PRISM fixed generation canvas decoded no usable "
                                f"frames: segment={seg_idx}, canvas={num_frames_this}, "
                                f"decoded={raw_len}, prefix={actual_skip}"
                            )
                        contribution = candidate[:, :take]
                        segment_pieces.append(contribution)
                        remaining -= take

                        retained = motion_vec[:, : actual_skip + take]
                        first_frame_motion = self.extract_last_frame_motion(
                            retained, k_carry
                        )

                    segment_motion = torch.cat(segment_pieces, dim=1)
                    if int(segment_motion.shape[1]) != target_len:
                        raise AssertionError(
                            "PRISM fixed-canvas chunking changed the requested "
                            f"segment length: segment={seg_idx}, "
                            f"requested={target_len}, actual={segment_motion.shape[1]}"
                        )
                    all_motion_segments.append(segment_motion)
                    raw_decoded_segment_lengths.append(segment_raw_decoded)
                    pretrim_segment_lengths.append(int(segment_motion.shape[1]))
                    progress_bar.update()
                    continue

                # Legacy variable-canvas path.
                motion_vec = self.generate_single_segment(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    first_frame_motion=first_frame_motion,
                    num_frames=num_frames_this,
                    valid_num_frames=valid_num_frames_this,
                    num_joints=num_joints,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    max_sequence_length=max_sequence_length,
                    generator=generator, kafs_mode=kafs_mode,
                    guidance_schedule=guidance_schedule,
                    attention_kwargs=attention_kwargs,
                )
                raw_decoded_segment_lengths.append(int(motion_vec.shape[1]))
                generation_chunk_frames.append(int(num_frames_this))
                valid_chunk_frames.append(int(valid_num_frames_this))
                generation_chunk_segment_indices.append(seg_idx)

                # Store segment. For seg>0 the first k_carry frames reproduce the
                # carried tail of the previous segment (the prefix condition), so
                # drop them to avoid duplication.
                if seg_idx == 0:
                    contrib = motion_vec
                else:
                    skip = min(first_frame_motion.shape[1], motion_vec.shape[1] - 1)
                    contrib = motion_vec[:, skip:]
                pretrim_segment_lengths.append(int(contrib.shape[1]))

                if preserve_segment_lengths:
                    target_len = int(requested_segment_lengths[seg_idx])
                    if contrib.shape[1] >= target_len:
                        contrib = contrib[:, :target_len]
                    else:
                        pad_n = target_len - int(contrib.shape[1])
                        if not allow_segment_padding:
                            raise ValueError(
                                f"Decoded segment shorter than target: "
                                f"segment={seg_idx}, decoded={contrib.shape[1]}, "
                                f"target={target_len}, generation_frames={num_frames_this}"
                            )
                        pad = contrib[:, -1:].repeat(1, pad_n, 1, 1)
                        contrib = torch.cat([contrib, pad], dim=1)
                all_motion_segments.append(contrib)

                # Carry the trailing k_carry frames from the actually retained
                # contribution.  When preserve_segment_lengths=True we may have
                # generated a few extra VAE-aligned frames; conditioning on those
                # discarded frames would silently shift the next boundary.
                first_frame_motion = self.extract_last_frame_motion(contrib, k_carry)

                progress_bar.update()

        # Concatenate all segments along time dimension
        # motion_vec shape: [B, T, J, C]
        full_motion = torch.cat(all_motion_segments, dim=1)
        # Apply segment boundary blending if requested
        if use_blend and len(all_motion_segments) > 1:
            boundaries = np.cumsum([part.shape[1] for part in all_motion_segments[:-1]])
            full_motion = _blend_boundaries(full_motion, boundaries, protected_frames)

        print_log(f"Total motion frames: {full_motion.shape[1]}")

        # Post-process to SMPL-X format
        smplx_dict = self.post_process_motion(
            full_motion,
            use_static=use_static,
            use_smooth=use_smooth,
            normalize=normalize,
            mocap_framerate=mocap_framerate,
            gender=gender,
            use_rollout_trans=use_rollout_trans,
        )

        smplx_dict["_prism_requested_num_frames"] = np.asarray(
            requested_segment_lengths, dtype=np.int32
        )
        smplx_dict["_prism_generation_num_frames"] = np.asarray(
            num_frames_per_segment_list, dtype=np.int32
        )
        smplx_dict["_prism_valid_num_frames"] = np.asarray(
            valid_num_frames_list, dtype=np.int32
        )
        smplx_dict["_prism_generation_chunk_num_frames"] = np.asarray(
            generation_chunk_frames, dtype=np.int32
        )
        smplx_dict["_prism_generation_chunk_valid_num_frames"] = np.asarray(
            valid_chunk_frames, dtype=np.int32
        )
        smplx_dict["_prism_generation_chunk_segment_indices"] = np.asarray(
            generation_chunk_segment_indices, dtype=np.int32
        )
        smplx_dict["_prism_raw_decoded_num_frames"] = np.asarray(
            raw_decoded_segment_lengths, dtype=np.int32
        )
        smplx_dict["_prism_pretrim_num_frames"] = np.asarray(
            pretrim_segment_lengths, dtype=np.int32
        )
        smplx_dict["_prism_final_num_frames"] = np.asarray(
            [smplx_dict["transl"].shape[0]], dtype=np.int32
        )

        if return_motion_vec:
            return {
                "smplx_dict": smplx_dict,
                "motion_vec": full_motion.detach().cpu(),
            }

        return smplx_dict

    def decode_motion(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents to motion.

        Args:
            latents: Latent tensor of shape [B, C, T_latent, J].

        Returns:
            Motion tensor of shape [B, T, J, C].
        """
        latents = latents * self.latents_std.to(latents.device) + self.latents_mean.to(latents.device)
        # VAE must run in fp32 — override any global AMP autocast.
        device_type = latents.device.type
        with torch.autocast(device_type, enabled=False):
            motion = self.vae.decode(latents.float())

        return motion

    def post_process_motion(
        self,
        x_dec: torch.Tensor,
        use_static: bool = False,
        use_smooth: bool = False,
        normalize: bool = True,
        mocap_framerate: float = 30.0,
        gender: str = "neutral",
        use_rollout_trans: Union[bool, str] = "xz_rollout_y_absolute",
    ) -> Dict:
        """Post-process decoded motion to SMPL-X format.

        Args:
            x_dec: Decoded motion tensor of shape [B, T, J, C].
            use_static: Whether to use post-hoc static joint refinement.
            use_smooth: Whether to apply smoothing.
            normalize: Whether to normalize facing direction and ground plane.
            mocap_framerate: Frame rate of the motion.
            gender: Gender for SMPL model.
            use_rollout_trans: For ``abs_rel`` translation, reconstruct x/z by
                cumulative relative deltas and y from the decoded absolute
                channel by default. Passing true uses full rollout; passing
                false uses decoded absolute translation directly.

        Returns:
            Dictionary containing SMPL-X parameters.
        """
        x_dec = rearrange(x_dec, "b t j d -> b t (j d)")
        x_dec = self.smpl_processor.denormalize(x_dec)
        transl_abs_rel = x_dec[..., :6]
        transl = self.smpl_processor.inv_convert_transl(
            transl_abs_rel,
            use_rollout=use_rollout_trans,
        )
        pred_poses = x_dec[..., 6:]

        pred_poses = rearrange(pred_poses, "b t (j d)-> (b t) j d", d=6)
        # Training data already uses column-major 6D convention [R00,R10,R20,R01,R11,R21]
        # (matrix_to_rotation_6d uses _stack_cols01 → columns of rotation matrix).
        # rotation_6d_to_axis_angle expects column-major input — no permutation needed.
        pred_poses = rotation_6d_to_axis_angle(pred_poses)
        pred_poses = rearrange(pred_poses, "(b t) j d -> b t (j d)", b=1)

        if use_static:
            pred_poses = self.smpl_processor.post_hoc_static_refine(
                transl, pred_poses, rot_type="axis_angle"
            )

        pred_smplx_dict = self.smpl_processor.transl_pose_to_smplx_dict(
            transl.squeeze(0),
            pred_poses.squeeze(0),
            mocap_framerate=mocap_framerate,
            gender=gender,
            rot_type="axis_angle",
        )

        if use_smooth:
            pred_smplx_dict = self.smpl_processor.smooth_smplx_dict(pred_smplx_dict)

        if normalize:
            pred_smplx_dict = self.smpl_processor.normalize_smplx_dict(pred_smplx_dict)

        return pred_smplx_dict

    @torch.no_grad()
    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        do_classifier_free_guidance: bool = True,
        num_motion_per_prompt: int = 1,
        max_sequence_length: int = 256,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        """Encodes the prompt into text encoder hidden states."""
        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = 1

        prompt_embeds = self._get_t5_prompt_embeds(
            prompt=prompt,
            num_motion_per_prompt=num_motion_per_prompt,
            max_sequence_length=max_sequence_length,
            device=device,
            dtype=dtype,
        )
        negative_prompt_embeds = None

        if do_classifier_free_guidance:
            negative_prompt = negative_prompt or ""
            negative_prompt = (
                batch_size * [negative_prompt]
                if isinstance(negative_prompt, str)
                else negative_prompt
            )

            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}."
                )
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )

            negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                num_motion_per_prompt=num_motion_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        return prompt_embeds, negative_prompt_embeds

    @torch.no_grad()
    def _get_t5_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        num_motion_per_prompt: int = 1,
        max_sequence_length: int = 256,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.text_encoder(
            text_input_ids.to(device), mask.to(device)
        ).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [
                torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
                for u in prompt_embeds
            ],
            dim=0,
        )

        # duplicate text embeddings for each generation per prompt
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_motion_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(
            batch_size * num_motion_per_prompt, seq_len, -1
        )

        return prompt_embeds
    @torch.no_grad()
    def _get_t5_prompt_embeds_with_mask(
        self,
        prompt: Union[str, List[str]] = None,
        num_motion_per_prompt: int = 1,
        max_sequence_length: int = 256,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        """Get T5 prompt embeddings with attention mask.

        Returns:
            Tuple of:
                - prompt_embeds: Text embeddings [B*num_motion, max_seq_len, hidden_dim]
                - prompt_mask: Attention mask [B*num_motion, max_seq_len] (1 for valid, 0 for padding)
        """
        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.text_encoder(
            text_input_ids.to(device), mask.to(device)
        ).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [
                torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
                for u in prompt_embeds
            ],
            dim=0,
        )

        # Create attention mask: 1 for valid tokens, 0 for padding
        encoder_hidden_states_mask = torch.zeros(
            batch_size, max_sequence_length, dtype=torch.long, device=device
        )
        for i, seq_len in enumerate(seq_lens):
            encoder_hidden_states_mask[i, :seq_len] = 1

        # duplicate text embeddings and mask for each generation per prompt
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_motion_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(
            batch_size * num_motion_per_prompt, seq_len, -1
        )

        # Repeat mask as well
        encoder_hidden_states_mask = encoder_hidden_states_mask.repeat_interleave(num_motion_per_prompt, dim=0)

        return prompt_embeds, encoder_hidden_states_mask

    def encode_prompt_with_mask(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        do_classifier_free_guidance: bool = True,
        num_motion_per_prompt: int = 1,
        max_sequence_length: int = 256,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        """Encodes the prompt into text encoder hidden states with attention masks."""
        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = 1

        prompt_embeds, prompt_mask = self._get_t5_prompt_embeds_with_mask(
            prompt=prompt,
            num_motion_per_prompt=num_motion_per_prompt,
            max_sequence_length=max_sequence_length,
            device=device,
            dtype=dtype,
        )
        negative_prompt_embeds = None
        negative_prompt_mask = None

        if do_classifier_free_guidance:
            negative_prompt = negative_prompt or ""
            negative_prompt = (
                batch_size * [negative_prompt]
                if isinstance(negative_prompt, str)
                else negative_prompt
            )

            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}."
                )
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )

            negative_prompt_embeds, negative_prompt_mask = self._get_t5_prompt_embeds_with_mask(
                prompt=negative_prompt,
                num_motion_per_prompt=num_motion_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        return prompt_embeds, negative_prompt_embeds, prompt_mask, negative_prompt_mask
