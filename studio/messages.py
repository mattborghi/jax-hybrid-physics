"""Shared message definitions between sim_plugin.py and viewer_plugin.py."""

from __future__ import annotations

import dataclasses
from mujoco.studio import messages


SCENARIO_CHOICES = (
    ("arm_2dof", "1. 2-DOF Arm (Friction & Cable)"),
    ("quadrotor", "2. Quadrotor (Ground Effect & Drag)"),
    ("planar_push", "3. Planar Push (Anisotropic Friction)"),
    ("soft_terrain", "4. Soft Terrain (Bekker Sand Sinkage)"),
)


@dataclasses.dataclass(frozen=True)
class SimConfig(messages.Snapshot):
    """UI -> sim: active scenario, physics engine mode, and episode controls."""

    scenario: str = "arm_2dof"
    use_hybrid: bool = True
    show_ghost: bool = True
    episode_seed: int = 0
    loop_episode: bool = True


@dataclasses.dataclass(frozen=True)
class ResetEpisodeEvent(messages.Event):
    """UI -> sim: restart the current episode from t = 0."""


@dataclasses.dataclass(frozen=True)
class SimTelemetry(messages.Snapshot):
    """sim -> UI: live tracking error and residual force telemetry."""

    scenario: str = "arm_2dof"
    use_hybrid: bool = True
    sim_time: float = 0.0
    instant_error: float = 0.0
    mean_error: float = 0.0
    residual_norm: float = 0.0
    weights_loaded: bool = False
