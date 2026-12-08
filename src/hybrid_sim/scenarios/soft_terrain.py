"""Scenario 4: Hopper on Soft/Granular Terrain (Bekker Sinkage & Viscoelastic Drag)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hybrid_sim.scenarios.base import PhysicsScenario
from hybrid_sim.trainer import TrainConfig


class SoftTerrainScenario(PhysicsScenario):
    name = "soft_terrain"
    title = "Scenario 4: Hopper on Soft Terrain (Bekker Sand Sinkage & Granular Drag)"
    short_title = "4. Soft Terrain\n(Sand/Mud)"
    dof_labels = ["x (m)", "z (m)"]
    description = (
        "Analytical MuJoCo baseline models a rigid flat floor at z=0 with elastic bounce. "
        "Ground truth adds a 0.22m layer of granular sand/mud above bedrock: nonlinear "
        "Bekker sinkage support, viscoelastic energy dissipation, and lateral plowing drag."
    )

    SAND_SURFACE_Z = 0.22

    def build_xml(self) -> str:
        return """
        <mujoco model="soft_terrain_hopper">
          <option timestep="0.008" integrator="Euler" gravity="0 0 -9.81"/>
          <default>
            <geom contype="0" conaffinity="0"/>
          </default>
          <worldbody>
            <body name="foot" pos="0 0 0.05">
              <joint name="x" type="slide" axis="1 0 0" damping="0.05"/>
              <joint name="z" type="slide" axis="0 0 1" damping="0.05"/>
              <geom name="foot_geom" type="sphere" size="0.05" mass="1.5"/>
            </body>
          </worldbody>
          <actuator>
            <motor name="push_x" joint="x" gear="1"/>
            <motor name="hop_z" joint="z" gear="1"/>
          </actuator>
        </mujoco>
        """

    def baseline_force(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        ctrl: jax.Array,
    ) -> jax.Array:
        """Analytical baseline: differentiable rigid elastic floor at z = 0."""
        _, z = qpos[0], qpos[1]
        vx, vz = qvel[0], qvel[1]
        eps = 0.008
        pen = eps * jax.nn.softplus(-z / eps)
        in_ground = jax.nn.sigmoid(-z / eps)
        fz = 900.0 * pen - in_ground * 8.0 * vz
        fx = -in_ground * 4.0 * vx
        return jnp.array([fx, fz])

    def true_residual_force(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        ctrl: jax.Array,
    ) -> jax.Array:
        _, z = qpos[0], qpos[1]
        vx, vz = qvel[0], qvel[1]

        # Smooth penetration depth into the sand layer (z < SAND_SURFACE_Z)
        # Note: foot center is at z + 0.05; bottom of sphere is at z.
        eps = 0.015
        depth = eps * jax.nn.softplus((self.SAND_SURFACE_Z - z) / eps)
        in_sand = jax.nn.sigmoid((self.SAND_SURFACE_Z - z) / eps)

        # 1. Nonlinear Bekker normal support (k * depth^1.5)
        f_bekker = 420.0 * (depth**1.5)

        # 2. Viscoelastic + quadratic granular damping (high energy dissipation in sand)
        f_damp_z = -in_sand * (26.0 * (depth + 0.02) * vz + 18.0 * depth * jnp.abs(vz) * vz)

        # 3. Lateral granular plowing resistance (proportional to sinkage depth)
        f_plow_x = -in_sand * (45.0 * depth * vx + 6.0 * depth * jnp.tanh(vx / 0.12))

        return jnp.array([f_plow_x, f_bekker + f_damp_z])

    def sample_episodes(
        self,
        key: jax.Array,
        num_episodes: int,
        horizon: int,
        ood: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        x0 = jax.random.uniform(k1, (num_episodes,), minval=-0.2, maxval=0.2)
        z0 = jax.random.uniform(k2, (num_episodes,), minval=0.30, maxval=0.65 if ood else 0.55)
        init_qpos = jnp.stack([x0, z0], axis=-1)

        vx0 = jax.random.uniform(k3, (num_episodes,), minval=0.4, maxval=1.6 if ood else 1.3)
        vz0 = jax.random.uniform(k4, (num_episodes,), minval=-0.6, maxval=0.5)
        init_qvel = jnp.stack([vx0, vz0], axis=-1)

        t = jnp.arange(horizon, dtype=jnp.float32) * 0.008
        # Periodic hopping impulses + forward drive
        hop_amp = jax.random.uniform(k1, (num_episodes, 1), minval=8.0, maxval=16.0 if ood else 14.0)
        hop_freq = jax.random.uniform(k2, (num_episodes, 1), minval=3.0, maxval=5.5)
        phase = jax.random.uniform(k3, (num_episodes, 1), minval=0.0, maxval=2.0 * jnp.pi)
        drive_x = jax.random.uniform(k4, (num_episodes, 1), minval=0.5, maxval=2.5)

        fz = hop_amp * jnp.maximum(0.0, jnp.sin(hop_freq * t[None, :] + phase)) ** 2
        fx = drive_x * jnp.ones_like(fz)
        ctrl = jnp.stack([fx, fz], axis=-1)
        return init_qpos, init_qvel, ctrl

    def train_config(self) -> TrainConfig:
        return TrainConfig(
            hidden_dim=64,
            depth=3,
            max_force=60.0,
            use_ctrl=False,
            horizons=(10, 25),
            steps_per_stage=(220, 220),
            batch_size=32,
            learning_rate=3e-3,
        )

    def spatial_projection(
        self,
        qpos_true: np.ndarray,
        qpos_base: np.ndarray,
        qpos_hyb: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
        return (
            qpos_true[:, [0, 1]],
            qpos_base[:, [0, 1]],
            qpos_hyb[:, [0, 1]],
            "Forward X (m)",
            "Height Z (m)",
        )
