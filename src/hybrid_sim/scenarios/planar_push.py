"""Scenario 3: Planar Pushing with Spatially Varying Anisotropic Friction."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hybrid_sim.scenarios.base import PhysicsScenario
from hybrid_sim.trainer import TrainConfig


class PlanarPushScenario(PhysicsScenario):
    name = "planar_push"
    title = "Scenario 3: Planar Pushing (Anisotropic & Spatially Varying Friction)"
    short_title = "3. Planar Push\n(Aniso. Friction)"
    dof_labels = ["x (m)", "y (m)", "yaw (rad)"]
    description = (
        "Analytical MuJoCo baseline assumes uniform isotropic surface damping. "
        "Ground truth adds spatially varying surface roughness, anisotropic grain friction "
        "in the block's body frame, and asymmetric contact-patch swirl torque."
    )

    def build_xml(self) -> str:
        return """
        <mujoco model="planar_push">
          <option timestep="0.01" integrator="Euler" gravity="0 0 -9.81"/>
          <default>
            <geom contype="0" conaffinity="0"/>
          </default>
          <worldbody>
            <body name="slider" pos="0 0 0.05">
              <joint name="x" type="slide" axis="1 0 0" damping="0.55"/>
              <joint name="y" type="slide" axis="0 1 0" damping="0.55"/>
              <joint name="yaw" type="hinge" axis="0 0 1" damping="0.12"/>
              <geom type="box" size="0.14 0.09 0.04" mass="1.2"/>
            </body>
          </worldbody>
          <actuator>
            <motor name="push_x" joint="x" gear="1"/>
            <motor name="push_y" joint="y" gear="1"/>
            <motor name="push_yaw" joint="yaw" gear="1"/>
          </actuator>
        </mujoco>
        """

    def true_residual_force(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        ctrl: jax.Array,
    ) -> jax.Array:
        x, y, yaw = qpos[0], qpos[1], qpos[2]
        vx, vy, omega = qvel[0], qvel[1], qvel[2]

        # Transform world velocity into block body frame
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        v_long = c * vx + s * vy
        v_lat = -s * vx + c * vy

        # Spatially varying friction map across the table surface
        mu_surface = 1.0 + 0.65 * jnp.sin(1.8 * x) * jnp.cos(1.6 * y)

        # Anisotropic Stribeck-like friction (lateral sliding has ~2.2x higher resistance)
        f_long_body = -mu_surface * (1.1 * jnp.tanh(v_long / 0.08) + 0.35 * v_long)
        f_lat_body = -mu_surface * (2.4 * jnp.tanh(v_lat / 0.08) + 0.85 * v_lat)

        # Rotate friction force back to world frame
        fx = c * f_long_body - s * f_lat_body
        fy = s * f_long_body + c * f_lat_body

        # Asymmetric pressure distribution induces yaw swirl torque during sliding
        tau_swirl = (
            mu_surface * (0.45 * jnp.tanh(v_long / 0.12) - 0.30 * jnp.tanh(v_lat / 0.12))
            - 0.25 * jnp.tanh(omega / 0.10)
        )
        return jnp.array([fx, fy, tau_swirl])

    def sample_episodes(
        self,
        key: jax.Array,
        num_episodes: int,
        horizon: int,
        ood: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        pos_rng = 0.8 if ood else 0.6
        init_qpos = jnp.stack(
            [
                jax.random.uniform(k1, (num_episodes,), minval=-pos_rng, maxval=pos_rng),
                jax.random.uniform(k2, (num_episodes,), minval=-pos_rng, maxval=pos_rng),
                jax.random.uniform(k3, (num_episodes,), minval=-1.2, maxval=1.2),
            ],
            axis=-1,
        )
        init_qvel = jax.random.uniform(k4, (num_episodes, 3), minval=-0.3, maxval=0.3)

        t = jnp.arange(horizon, dtype=jnp.float32) * 0.01
        amp_x = jax.random.uniform(k1, (num_episodes, 1), minval=2.0, maxval=5.2 if ood else 4.5)
        amp_y = jax.random.uniform(k2, (num_episodes, 1), minval=-3.5, maxval=3.5)
        amp_yaw = jax.random.uniform(k3, (num_episodes, 1), minval=-0.6, maxval=0.6)
        freq = jax.random.uniform(k4, (num_episodes, 1), minval=0.8, maxval=2.5)
        phase = jax.random.uniform(k1, (num_episodes, 1), minval=0.0, maxval=2.0 * jnp.pi)

        fx = amp_x * jnp.cos(freq * t[None, :] + phase) + 0.5
        fy = amp_y * jnp.sin(1.3 * freq * t[None, :] + 0.5 * phase)
        tz = amp_yaw * jnp.sin(1.6 * freq * t[None, :])

        ctrl = jnp.stack([fx, fy, tz], axis=-1)
        return init_qpos, init_qvel, ctrl

    def train_config(self) -> TrainConfig:
        return TrainConfig(
            hidden_dim=96,
            depth=3,
            max_force=20.0,
            use_ctrl=False,  # Friction depends purely on state (x, y, yaw, vx, vy, omega)
            horizons=(10, 25),
            steps_per_stage=(350, 350),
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
            "Table X (m)",
            "Table Y (m)",
        )
