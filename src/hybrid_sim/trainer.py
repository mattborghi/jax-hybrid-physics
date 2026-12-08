"""Multi-step differentiable rollout trainer for Hybrid MJX + Equinox models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from hybrid_sim.residual import ResidualForceNet
from hybrid_sim.simulator import HybridMJXSimulator


class TrajectoryBatch(NamedTuple):
    """Collection of trajectories (B, T, ...)."""

    init_qpos: jax.Array  # (B, nq)
    init_qvel: jax.Array  # (B, nv)
    ctrl: jax.Array  # (B, T, nu)
    qpos: jax.Array  # (B, T, nq)
    qvel: jax.Array  # (B, T, nv)
    qfrc_true: jax.Array  # (B, T, nv) - used ONLY for evaluation, never training


@dataclass
class TrainConfig:
    """Hyperparameters for multi-step hybrid physics training."""

    hidden_dim: int = 64
    depth: int = 3
    max_force: float = 50.0
    use_ctrl: bool = True
    horizons: tuple[int, ...] = (8, 20)
    steps_per_stage: tuple[int, ...] = (250, 250)
    batch_size: int = 32
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    vel_loss_weight: float = 0.25
    force_reg_weight: float = 1e-5
    grad_clip_norm: float = 2.0
    seed: int = 42


@dataclass
class TrainResult:
    """Trained residual model and training history."""

    model: ResidualForceNet
    loss_history: list[float] = field(default_factory=list)


def _extract_windows(
    batch: TrajectoryBatch,
    horizon: int,
    stride: int = 2,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Slice (B, T, ...) trajectories into training windows of length `horizon`."""
    num_traj, total_len, _ = batch.qpos.shape
    # Prepend initial state so window starting at t=0 uses (init_qpos, init_qvel)
    full_qpos = jnp.concatenate([batch.init_qpos[:, None, :], batch.qpos], axis=1)
    full_qvel = jnp.concatenate([batch.init_qvel[:, None, :], batch.qvel], axis=1)

    starts = list(range(0, total_len - horizon + 1, stride))
    w_q0, w_v0, w_ctrl, w_q_tgt, w_v_tgt = [], [], [], [], []
    for s in starts:
        w_q0.append(full_qpos[:, s, :])
        w_v0.append(full_qvel[:, s, :])
        w_ctrl.append(batch.ctrl[:, s : s + horizon, :])
        w_q_tgt.append(batch.qpos[:, s : s + horizon, :])
        w_v_tgt.append(batch.qvel[:, s : s + horizon, :])

    return (
        jnp.concatenate(w_q0, axis=0),
        jnp.concatenate(w_v0, axis=0),
        jnp.concatenate(w_ctrl, axis=0),
        jnp.concatenate(w_q_tgt, axis=0),
        jnp.concatenate(w_v_tgt, axis=0),
    )


def _compute_input_stats(
    batch: TrajectoryBatch,
    use_ctrl: bool,
) -> tuple[jax.Array, jax.Array]:
    if use_ctrl:
        feats = jnp.concatenate([batch.qpos, batch.qvel, batch.ctrl], axis=-1)
    else:
        feats = jnp.concatenate([batch.qpos, batch.qvel], axis=-1)
    flat = feats.reshape(-1, feats.shape[-1])
    mean = jnp.mean(flat, axis=0)
    std = jnp.maximum(jnp.std(flat, axis=0), 1e-2)
    return mean, std


def train_hybrid_model(
    sim: HybridMJXSimulator,
    train_data: TrajectoryBatch,
    config: TrainConfig,
    verbose: bool = True,
) -> TrainResult:
    """Train a ResidualForceNet purely from state trajectories through MJX."""
    key = jax.random.PRNGKey(config.seed)
    key, model_key = jax.random.split(key)

    in_dim = sim.nq + sim.nv + (sim.nu if config.use_ctrl else 0)
    mean, std = _compute_input_stats(train_data, config.use_ctrl)

    model = ResidualForceNet(
        in_dim=in_dim,
        out_dim=sim.nv,
        hidden_dim=config.hidden_dim,
        depth=config.depth,
        max_force=config.max_force,
        use_ctrl=config.use_ctrl,
        key=model_key,
        input_mean=mean,
        input_std=std,
    )

    # Only optimize trainable neural network parameters (layers); keep normalization fixed
    filter_spec = jax.tree_util.tree_map(lambda _: False, model)
    filter_spec = eqx.tree_at(
        lambda m: m.layers,
        filter_spec,
        replace=jax.tree_util.tree_map(eqx.is_inexact_array, model.layers),
    )

    total_steps = sum(config.steps_per_stage)
    schedule = optax.cosine_decay_schedule(
        init_value=config.learning_rate,
        decay_steps=max(total_steps, 1),
        alpha=0.05,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.grad_clip_norm),
        optax.adamw(learning_rate=schedule, weight_decay=config.weight_decay),
    )
    opt_state = optimizer.init(eqx.filter(model, filter_spec))

    loss_history: list[float] = []
    global_step = 0

    for stage_idx, (horizon, n_steps) in enumerate(
        zip(config.horizons, config.steps_per_stage)
    ):
        stride = max(1, horizon // 3)
        w_q0, w_v0, w_ctrl, w_q_tgt, w_v_tgt = _extract_windows(
            train_data, horizon=horizon, stride=stride
        )
        num_windows = int(w_q0.shape[0])
        batch_size = min(config.batch_size, num_windows)

        # Normalize pos & vel loss scales by target std so all DOFs contribute fairly
        q_scale = jnp.maximum(jnp.std(w_q_tgt.reshape(-1, sim.nq), axis=0), 0.1)
        v_scale = jnp.maximum(jnp.std(w_v_tgt.reshape(-1, sim.nv), axis=0), 0.1)

        def loss_fn(diff_model, static_model, q0_b, v0_b, ctrl_b, qt_b, vt_b):
            full_model = eqx.combine(diff_model, static_model)

            def single_rollout(q0, v0, c):
                return sim.rollout(q0, v0, c, force_fn=full_model)

            res = jax.vmap(single_rollout)(q0_b, v0_b, ctrl_b)
            pos_err = (res.qpos - qt_b) / q_scale
            vel_err = (res.qvel - vt_b) / v_scale
            pos_loss = jnp.mean(pos_err**2)
            vel_loss = jnp.mean(vel_err**2)
            reg_loss = jnp.mean(res.qfrc_res**2)
            return (
                pos_loss
                + config.vel_loss_weight * vel_loss
                + config.force_reg_weight * reg_loss
            )

        @jax.jit
        def train_step(model_cur, opt_state_cur, q0_b, v0_b, ctrl_b, qt_b, vt_b):
            diff_model, static_model = eqx.partition(model_cur, filter_spec)
            loss_val, grads = jax.value_and_grad(loss_fn)(
                diff_model, static_model, q0_b, v0_b, ctrl_b, qt_b, vt_b
            )
            # Guard against occasional NaN/Inf gradients through stiff contacts
            grads = jax.tree_util.tree_map(
                lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), grads
            )
            updates, next_opt_state = optimizer.update(
                grads, opt_state_cur, diff_model
            )
            next_diff = eqx.apply_updates(diff_model, updates)
            next_model = eqx.combine(next_diff, static_model)
            return next_model, next_opt_state, loss_val

        for step in range(n_steps):
            key, subkey = jax.random.split(key)
            idx = jax.random.randint(subkey, (batch_size,), 0, num_windows)
            model, opt_state, loss_val = train_step(
                model,
                opt_state,
                w_q0[idx],
                w_v0[idx],
                w_ctrl[idx],
                w_q_tgt[idx],
                w_v_tgt[idx],
            )
            loss_f = float(loss_val)
            loss_history.append(loss_f)
            global_step += 1

            if verbose and (step == 0 or (step + 1) % max(1, n_steps // 4) == 0):
                print(
                    f"  [Stage {stage_idx + 1}/{len(config.horizons)} | "
                    f"H={horizon:2d} | Step {step + 1:3d}/{n_steps}] "
                    f"loss={loss_f:.6f}"
                )

    return TrainResult(model=model, loss_history=loss_history)
