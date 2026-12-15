"""Deploy MorphMimic using its canonical G1 joint order and raw history."""
import numpy as np

from motius.pipelines.base_pipeline import BasePipeline
from motius.registry import PIPELINES


@PIPELINES.register_module()
class MorphMimicPipeline(BasePipeline):
    BUNDLE_CLS = "motius.models.morphmimic.MorphMimicBundle"

    def infer_motion_tracking(self, obs_history, *, goal_motion=None, goal_human=None,
                              human_point_mask=None, human_frame_mask=None,
                              human_heading=None, human_heading_mask=None):
        """Return [B,29] normalized actions, not joint targets or torques."""
        obs = np.asarray(obs_history, dtype=np.float32)
        if obs.ndim != 2 or obs.shape[1] != 930 or not len(obs) or not np.isfinite(obs).all():
            raise ValueError("Expected finite [B,930] observation history")
        if (goal_motion is None) == (goal_human is None):
            raise ValueError("Provide exactly one goal")
        human = goal_human is not None
        if not human and any(x is not None for x in
                             (human_point_mask, human_frame_mask, human_heading, human_heading_mask)):
            raise ValueError("Human masks and heading require a human goal")
        if (human_heading is None) != (human_heading_mask is None):
            raise ValueError("Supply heading values and mask together")

        def array(value, shape, is_mask=False):
            size = (len(obs), *shape)
            dtype = np.bool_ if is_mask else np.float32
            if value is None:
                return np.zeros(size, dtype=dtype)
            data = np.asarray(value)
            if data.shape != size or (is_mask and data.dtype != np.bool_):
                raise ValueError(f"Expected {size} array with {'boolean' if is_mask else 'numeric'} values")
            data = np.asarray(data, dtype=dtype)
            if not np.isfinite(data).all():
                raise ValueError("Nonfinite policy input")
            return data

        if human and (human_point_mask is None or human_frame_mask is None):
            raise ValueError("Explicit point and frame masks are required")
        feed = dict(obs_history=obs, goal_motion=array(goal_motion, (670,)),
                    goal_human=array(goal_human, (2160,)),
                    human_point_mask=array(human_point_mask, (24,), True),
                    human_frame_mask=array(human_frame_mask, (10,), True),
                    human_heading=array(human_heading, (60,)),
                    human_heading_mask=array(human_heading_mask, (), True))
        actions = self.bundle(feed, "human" if human else "motion")
        if actions.shape != (len(obs), 29) or not np.isfinite(actions).all():
            raise ValueError("Invalid G1 actions")
        return actions

    __call__ = infer_motion_tracking
