"""Scenario 2: Planar Quadrotor with Aerodynamic Drag & Proximity Ground Effect."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hybrid_sim.scenarios.base import PhysicsScenario
from hybrid_sim.trainer import TrainConfig


class QuadrotorScenario(PhysicsScenario):
    name = "quadrotor"
    title = "Scenario 2: Quadrotor Flight (Aerodynamic Drag & Ground Effect)"
    short_title = "2. Quadrotor\n(Ground Effect)"
    dof_labels = ["x (m)", "z (m)", "pitch (rad)"]
    description = (
        "Analytical MuJoCo baseline models rigid-body inertia, gravity, and ideal rotors. "
        "Ground truth adds Cheeseman-Bennett proximity ground effect near z=0, "
        "nonlinear quadratic aerodynamic drag, and blade-flapping pitch coupling."
    )

    def build_xml(self) -> str:
        return """
        <mujoco model="planar_quadrotor">
          <option timestep="0.01" integrator="Euler" gravity="0 0 -9.81"/>
          <default>
            <geom contype="0" conaffinity="0"/>
          </default>
          <worldbody>
            <body name="drone" pos="0 0 0">
              <joint name="x" type="slide" axis="1 0 0" damping="0.02"/>
              <joint name="z" type="slide" axis="0 0 1" damping="0.02"/>
              <joint name="pitch" type="hinge" axis="0 1 0" damping="0.01"/>
              <geom type="box" size="0.22 0.05 0.03" mass="1.0"/>
              <site name="left_rotor" pos="-0.20 0 0"/>
              <site name="right_rotor" pos="0.20 0 0"/>
            </body>
          </worldbody>
          <actuator>
            <general name="thrust_left" site="left_rotor" gear="0 0 1 0 0 0"/>
            <general name="thrust_right" site="right_rotor" gear="0 0 1 0 0 0"/>
          </actuator>
        </mujoco>
        """

    def true_residual_force(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        ctrl: jax.Array,
    ) -> jax.Array:
        _, z, theta = qpos[0], qpos[1], qpos[2]
        vx, vz, omega = qvel[0], qvel[1], qvel[2]
        total_thrust = jnp.maximum(ctrl[0] + ctrl[1], 0.0)

        # 1. Proximity ground effect (air cushion as z approaches 0)
        z_eff = jnp.maximum(z, 0.08)
        ground_factor = 0.42 / (1.0 + (z_eff / 0.38) ** 2)
        f_ge_mag = ground_factor * total_thrust
        # Ground effect pushes along the drone's local +Z axis: (sin(theta), cos(theta))
        f_ge_x = f_ge_mag * jnp.sin(theta)
        f_ge_z = f_ge_mag * jnp.cos(theta)

        # 2. Nonlinear quadratic aerodynamic drag (body + rotor induced drag)
        speed = jnp.sqrt(vx**2 + vz**2 + 1e-4)
        f_drag_x = -0.35 * speed * vx - 0.18 * vx
        f_drag_z = -0.45 * speed * vz - 0.20 * vz
        tau_drag = -0.06 * jnp.abs(omega) * omega - 0.04 * omega

        # 3. Blade-flapping / translational airflow pitch moment
        tau_flap = -0.08 * vx * (1.0 + 0.04 * total_thrust)

        return jnp.array([f_ge_x + f_drag_x, f_ge_z + f_drag_z, tau_drag + tau_flap])

    def sample_episodes(
        self,
        key: jax.Array,
        num_episodes: int,
        horizon: int,
        ood: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        # Start near low-to-mid altitude so ground effect & drag are strongly excited
        x0 = jax.random.uniform(k1, (num_episodes,), minval=-0.4, maxval=0.4)
        z0 = jax.random.uniform(k2, (num_episodes,), minval=0.25 if ood else 0.30, maxval=1.2)
        th0 = jax.random.uniform(k3, (num_episodes,), minval=-0.18, maxval=0.18)
        init_qpos = jnp.stack([x0, z0, th0], axis=-1)

        vx0 = jax.random.uniform(k4, (num_episodes,), minval=-0.8 if ood else -0.6, maxval=0.8 if ood else 0.6)
        vz0 = jax.random.uniform(k1, (num_episodes,), minval=-0.4, maxval=0.3)
        om0 = jax.random.uniform(k2, (num_episodes,), minval=-0.2, maxval=0.2)
        init_qvel = jnp.stack([vx0, vz0, om0], axis=-1)

        t = jnp.arange(horizon, dtype=jnp.float32) * 0.01
        # Hover thrust is mg/2 = 4.905 per rotor; modulate slightly for swoops/landings
        base_thrust = jax.random.uniform(k3, (num_episodes, 1), minval=4.2, maxval=5.1)
        osc_amp = jax.random.uniform(k4, (num_episodes, 1), minval=0.3, maxval=1.1 if ood else 0.9)
        osc_freq = jax.random.uniform(k1, (num_episodes, 1), minval=1.0, maxval=2.8)
        diff_amp = jax.random.uniform(k2, (num_episodes, 1), minval=-0.15, maxval=0.15)
        diff_freq = jax.random.uniform(k3, (num_episodes, 1), minval=1.2, maxval=3.0)

        collective = base_thrust + osc_amp * jnp.sin(osc_freq * t[None, :])
        differential = diff_amp * jnp.sin(diff_freq * t[None, :])

        t_left = jnp.clip(collective + differential, 1.0, 9.0)
        t_right = jnp.clip(collective - differential, 1.0, 9.0)
        ctrl = jnp.stack([t_left, t_right], axis=-1)
        return init_qpos, init_qvel, ctrl

    def train_config(self) -> TrainConfig:
        return TrainConfig(
            hidden_dim=64,
            depth=3,
            max_force=15.0,
            use_ctrl=True,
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
            "Horizontal X (m)",
            "Altitude Z (m)",
        )
