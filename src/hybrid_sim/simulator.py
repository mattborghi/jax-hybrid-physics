"""Differentiable Hybrid MuJoCo MJX + Residual Network simulator."""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

from hybrid_sim.residual import ResidualForceNet


ForceFn = Callable[[jax.Array, jax.Array, jax.Array], jax.Array]


class RolloutResult(NamedTuple):
    """Trajectory produced by rolling out an MJX simulator."""

    qpos: jax.Array  # (T, nq)
    qvel: jax.Array  # (T, nv)
    qfrc_res: jax.Array  # (T, nv)


class HybridMJXSimulator:
    """Wraps a MuJoCo model in MJX and injects generalized residual forces.

    The same simulator supports three modes via `force_fn`:
      1. Analytical baseline: `force_fn = None` (zero residual force)
      2. Ground truth ("real world"): `force_fn = scenario.true_residual_force`
      3. Learned hybrid model: `force_fn = residual_net`
    """

    def __init__(
        self,
        xml_string: str,
        baseline_force_fn: ForceFn | None = None,
    ) -> None:
        self.xml_string = xml_string
        self.baseline_force_fn = baseline_force_fn
        self.mj_model = mujoco.MjModel.from_xml_string(xml_string)
        self.mj_data = mujoco.MjData(self.mj_model)
        self.mjx_model = mjx.put_model(self.mj_model)
        self.template_data = mjx.put_data(self.mj_model, self.mj_data)

    @property
    def nq(self) -> int:
        return int(self.mj_model.nq)

    @property
    def nv(self) -> int:
        return int(self.mj_model.nv)

    @property
    def nu(self) -> int:
        return int(self.mj_model.nu)

    @property
    def dt(self) -> float:
        return float(self.mj_model.opt.timestep)

    def make_init_data(self, qpos: jax.Array, qvel: jax.Array) -> mjx.Data:
        """Create an `mjx.Data` initialized at `(qpos, qvel)`."""
        data = self.template_data.replace(
            qpos=jnp.asarray(qpos, dtype=jnp.float32),
            qvel=jnp.asarray(qvel, dtype=jnp.float32),
            ctrl=jnp.zeros((self.nu,), dtype=jnp.float32),
            qfrc_applied=jnp.zeros((self.nv,), dtype=jnp.float32),
        )
        return mjx.forward(self.mjx_model, data)

    def step(
        self,
        data: mjx.Data,
        ctrl: jax.Array,
        force_fn: ForceFn | ResidualForceNet | None = None,
    ) -> tuple[mjx.Data, jax.Array]:
        """Advance one physics timestep with optional residual generalized force."""
        if force_fn is None:
            qfrc_res = jnp.zeros((self.nv,), dtype=jnp.float32)
        else:
            qfrc_res = force_fn(data.qpos, data.qvel, ctrl)

        if self.baseline_force_fn is not None:
            qfrc_total = self.baseline_force_fn(data.qpos, data.qvel, ctrl) + qfrc_res
        else:
            qfrc_total = qfrc_res

        data = data.replace(ctrl=ctrl, qfrc_applied=qfrc_total)
        next_data = mjx.step(self.mjx_model, data)
        return next_data, qfrc_res

    def rollout(
        self,
        init_qpos: jax.Array,
        init_qvel: jax.Array,
        ctrl_seq: jax.Array,
        force_fn: ForceFn | ResidualForceNet | None = None,
    ) -> RolloutResult:
        """Differentiable multi-step rollout via `jax.lax.scan`."""
        init_data = self.make_init_data(init_qpos, init_qvel)

        def scan_body(carry_data: mjx.Data, ctrl: jax.Array):
            next_data, qfrc_res = self.step(carry_data, ctrl, force_fn=force_fn)
            return next_data, (next_data.qpos, next_data.qvel, qfrc_res)

        _, (qpos_traj, qvel_traj, qfrc_traj) = jax.lax.scan(
            scan_body, init_data, ctrl_seq
        )
        return RolloutResult(qpos=qpos_traj, qvel=qvel_traj, qfrc_res=qfrc_traj)
