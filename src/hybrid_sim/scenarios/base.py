"""Base scenario definition for hybrid physics benchmarks."""

from __future__ import annotations

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import numpy as np

from hybrid_sim.simulator import HybridMJXSimulator
from hybrid_sim.trainer import TrainConfig, TrajectoryBatch


class PhysicsScenario(ABC):
    """Defines an analytical MuJoCo model + hidden ground-truth physics."""

    name: str
    title: str
    short_title: str
    dof_labels: list[str]
    description: str

    @abstractmethod
    def build_xml(self) -> str:
        """Return MuJoCo MJCF XML for the analytical baseline."""

    @abstractmethod
    def true_residual_force(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        ctrl: jax.Array,
    ) -> jax.Array:
        """Hidden real-world physics force missing from the analytical baseline."""

    def baseline_force(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        ctrl: jax.Array,
    ) -> jax.Array | None:
        """Optional analytical force added to both baseline and hybrid sims."""
        return None

    @abstractmethod
    def sample_episodes(
        self,
        key: jax.Array,
        num_episodes: int,
        horizon: int,
        ood: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return (init_qpos, init_qvel, ctrl_seq) for train or OOD test episodes."""

    def train_config(self) -> TrainConfig:
        """Default training config (scenarios can override)."""
        return TrainConfig()

    def spatial_projection(
        self,
        qpos_true: np.ndarray,
        qpos_base: np.ndarray,
        qpos_hyb: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str] | None:
        """Optional 2D spatial (x, y) or (x, z) projection for plotting."""
        return None

    def generate_dataset(
        self,
        sim: HybridMJXSimulator,
        key: jax.Array,
        num_episodes: int,
        horizon: int,
        ood: bool = False,
    ) -> TrajectoryBatch:
        """Generate ground-truth trajectories using the hidden residual physics."""
        init_qpos, init_qvel, ctrl_seq = self.sample_episodes(
            key, num_episodes=num_episodes, horizon=horizon, ood=ood
        )

        @jax.jit
        def _rollout_batch(q0_b, v0_b, c_b):
            return jax.vmap(
                lambda q0, v0, c: sim.rollout(
                    q0, v0, c, force_fn=self.true_residual_force
                )
            )(q0_b, v0_b, c_b)

        res = _rollout_batch(init_qpos, init_qvel, ctrl_seq)
        return TrajectoryBatch(
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            ctrl=ctrl_seq,
            qpos=res.qpos,
            qvel=res.qvel,
            qfrc_true=res.qfrc_res,
        )
