"""Scenario 1: 2-DOF Robot Arm with Stribeck Friction, Backlash & Cable Coupling."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hybrid_sim.scenarios.base import PhysicsScenario
from hybrid_sim.trainer import TrainConfig


class Arm2DOFScenario(PhysicsScenario):
    name = "arm_2dof"
    title = "Scenario 1: 2-DOF Robot Arm (Stribeck Friction & Cable Coupling)"
    short_title = "1. 2-DOF Arm\n(Friction/Cable)"
    dof_labels = ["q1 (rad)", "q2 (rad)"]
    description = (
        "Analytical MuJoCo baseline models ideal rigid-body dynamics with linear damping. "
        "Ground truth adds Stribeck stiction, asymmetric Coulomb friction, torque loss, "
        "and nonlinear cross-joint cable elasticity."
    )

    L1 = 0.40
    L2 = 0.35

    def build_xml(self) -> str:
        return """
        <mujoco model="arm_2dof">
          <option timestep="0.01" integrator="RK4" gravity="0 0 -9.81"/>
          <default>
            <geom contype="0" conaffinity="0"/>
          </default>
          <worldbody>
            <body name="link1" pos="0 0 1.0">
              <joint name="joint1" type="hinge" axis="0 1 0" damping="0.15"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.40" size="0.03" mass="1.4"/>
              <body name="link2" pos="0 0 -0.40">
                <joint name="joint2" type="hinge" axis="0 1 0" damping="0.10"/>
                <geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.025" mass="0.9"/>
              </body>
            </body>
          </worldbody>
          <actuator>
            <motor name="act1" joint="joint1" gear="1"/>
            <motor name="act2" joint="joint2" gear="1"/>
          </actuator>
        </mujoco>
        """

    def true_residual_force(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        ctrl: jax.Array,
    ) -> jax.Array:
        q1, q2 = qpos[0], qpos[1]
        v1, v2 = qvel[0], qvel[1]

        # 1. Stribeck + asymmetric Coulomb stiction
        s1 = jnp.tanh(v1 / 0.12)
        s2 = jnp.tanh(v2 / 0.12)
        stribeck1 = 1.6 + 1.4 * jnp.exp(-((v1 / 0.45) ** 2))
        stribeck2 = 0.9 + 0.8 * jnp.exp(-((v2 / 0.45) ** 2))
        asym1 = 1.0 + 0.25 * s1
        asym2 = 1.0 - 0.20 * s2
        f_fric1 = -s1 * stribeck1 * asym1 - 0.35 * v1 * jnp.abs(v1)
        f_fric2 = -s2 * stribeck2 * asym2 - 0.20 * v2 * jnp.abs(v2)

        # 2. Cross-joint elastic cable/tendon coupling
        cable_tau = 1.35 * jnp.sin(q1 - q2) + 0.25 * (q1 - q2)
        f_cable1 = -cable_tau
        f_cable2 = cable_tau

        # 3. Gearbox efficiency loss (nonlinear deadband/torque loss)
        f_gear1 = -0.16 * ctrl[0] * jnp.tanh(jnp.abs(ctrl[0]) / 2.0)
        f_gear2 = -0.14 * ctrl[1] * jnp.tanh(jnp.abs(ctrl[1]) / 1.5)

        return jnp.array([f_fric1 + f_cable1 + f_gear1, f_fric2 + f_cable2 + f_gear2])

    def sample_episodes(
        self,
        key: jax.Array,
        num_episodes: int,
        horizon: int,
        ood: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        q_range = 1.2 if ood else 0.9
        v_range = 0.8 if ood else 0.5
        init_qpos = jax.random.uniform(k1, (num_episodes, 2), minval=-q_range, maxval=q_range)
        init_qvel = jax.random.uniform(k2, (num_episodes, 2), minval=-v_range, maxval=v_range)

        t = jnp.arange(horizon, dtype=jnp.float32) * 0.01
        amp1 = jax.random.uniform(k3, (num_episodes, 2, 1), minval=2.5, maxval=6.5 if ood else 5.5)
        freq1 = jax.random.uniform(k4, (num_episodes, 2, 1), minval=0.8, maxval=3.2 if ood else 2.5)
        phase = jax.random.uniform(k1, (num_episodes, 2, 1), minval=0.0, maxval=2.0 * jnp.pi)

        ctrl = amp1 * jnp.sin(freq1 * t[None, None, :] + phase) + 0.4 * amp1 * jnp.cos(
            1.7 * freq1 * t[None, None, :] - 0.5 * phase
        )
        # Scale joint 2 torque down slightly since link 2 is lighter
        ctrl = ctrl.at[:, 1, :].multiply(0.55)
        ctrl = jnp.transpose(ctrl, (0, 2, 1))
        return init_qpos, init_qvel, ctrl

    def train_config(self) -> TrainConfig:
        return TrainConfig(
            hidden_dim=64,
            depth=3,
            max_force=25.0,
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
        def fk(q: np.ndarray) -> np.ndarray:
            q1, q2 = q[:, 0], q[:, 1]
            # MuJoCo hinge around +Y with link pointing -Z
            x = -self.L1 * np.sin(q1) - self.L2 * np.sin(q1 + q2)
            z = 1.0 - self.L1 * np.cos(q1) - self.L2 * np.cos(q1 + q2)
            return np.stack([x, z], axis=-1)

        return fk(qpos_true), fk(qpos_base), fk(qpos_hyb), "End-Effector X (m)", "End-Effector Z (m)"
