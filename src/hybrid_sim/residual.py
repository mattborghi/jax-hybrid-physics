"""Equinox neural network for learning residual generalized forces."""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


class ResidualForceNet(eqx.Module):
    """MLP predicting generalized residual forces qfrc_res(qpos, qvel, ctrl).

    Key design choices for stable hybrid physics:
    - Input standardization (stored as non-trainable arrays) so disparate state
      scales (angles, positions, velocities, torques) are well-conditioned.
    - Smooth SiLU/tanh activations to keep gradients well-behaved through
      multi-step ODE rollouts.
    - Near-zero output layer initialization so the hybrid simulator starts
      identical to the analytical MuJoCo baseline before training.
    - Soft output bounding via `max_force * tanh(raw / max_force)` to prevent
      exploding forces during early rollout epochs.
    """

    layers: list[eqx.nn.Linear]
    input_mean: jax.Array
    input_std: jax.Array
    max_force: jax.Array
    use_ctrl: bool = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 64,
        depth: int = 3,
        max_force: float = 50.0,
        use_ctrl: bool = True,
        *,
        key: jax.Array,
        input_mean: jax.Array | None = None,
        input_std: jax.Array | None = None,
    ) -> None:
        keys = jax.random.split(key, depth + 1)
        dims = [in_dim] + [hidden_dim] * depth + [out_dim]
        layers: list[eqx.nn.Linear] = []
        for i in range(len(dims) - 1):
            layer = eqx.nn.Linear(dims[i], dims[i + 1], key=keys[i])
            if i == len(dims) - 2:
                # Zero-initialize final layer so initial residual force is 0
                layer = eqx.tree_at(
                    lambda l: (l.weight, l.bias),
                    layer,
                    (jnp.zeros_like(layer.weight), jnp.zeros_like(layer.bias)),
                )
            layers.append(layer)

        self.layers = layers
        self.input_mean = (
            jnp.zeros((in_dim,), dtype=jnp.float32)
            if input_mean is None
            else jnp.asarray(input_mean, dtype=jnp.float32)
        )
        self.input_std = (
            jnp.ones((in_dim,), dtype=jnp.float32)
            if input_std is None
            else jnp.maximum(jnp.asarray(input_std, dtype=jnp.float32), 1e-3)
        )
        self.max_force = jnp.asarray(max_force, dtype=jnp.float32)
        self.use_ctrl = use_ctrl

    def __call__(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        ctrl: jax.Array,
    ) -> jax.Array:
        if self.use_ctrl:
            x = jnp.concatenate([qpos, qvel, ctrl], axis=-1)
        else:
            x = jnp.concatenate([qpos, qvel], axis=-1)

        x = (x - self.input_mean) / self.input_std
        for layer in self.layers[:-1]:
            x = jax.nn.silu(layer(x))
        raw = self.layers[-1](x)
        # Smooth saturation keeps early rollouts numerically bounded
        return self.max_force * jnp.tanh(raw / self.max_force)

    def with_normalization(
        self,
        input_mean: jax.Array,
        input_std: jax.Array,
    ) -> ResidualForceNet:
        return eqx.tree_at(
            lambda m: (m.input_mean, m.input_std),
            self,
            (
                jnp.asarray(input_mean, dtype=jnp.float32),
                jnp.maximum(jnp.asarray(input_std, dtype=jnp.float32), 1e-3),
            ),
        )

    def save_numpy(self, path: str | Path) -> None:
        """Export trained Equinox weights to a lightweight .npz for real-time CPU inference."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "input_mean": np.asarray(self.input_mean, dtype=np.float32),
            "input_std": np.asarray(self.input_std, dtype=np.float32),
            "max_force": np.asarray(self.max_force, dtype=np.float32),
            "use_ctrl": np.asarray(self.use_ctrl, dtype=np.bool_),
            "num_layers": np.asarray(len(self.layers), dtype=np.int32),
        }
        for i, layer in enumerate(self.layers):
            payload[f"W_{i}"] = np.asarray(layer.weight, dtype=np.float32)
            payload[f"b_{i}"] = np.asarray(layer.bias, dtype=np.float32)
        np.savez(path, **payload)


class NumpyResidualForceNet:
    """Zero-overhead NumPy evaluator for exported ResidualForceNet weights."""

    def __init__(self, path: str | Path) -> None:
        data = np.load(path)
        self.input_mean = data["input_mean"].astype(np.float64)
        self.input_std = data["input_std"].astype(np.float64)
        self.max_force = float(data["max_force"])
        self.use_ctrl = bool(data["use_ctrl"])
        n_layers = int(data["num_layers"])
        self.weights = [data[f"W_{i}"].astype(np.float64) for i in range(n_layers)]
        self.biases = [data[f"b_{i}"].astype(np.float64) for i in range(n_layers)]

    def __call__(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray,
    ) -> np.ndarray:
        if self.use_ctrl:
            x = np.concatenate([qpos, qvel, ctrl], axis=-1)
        else:
            x = np.concatenate([qpos, qvel], axis=-1)
        x = (x - self.input_mean) / self.input_std
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            z = W @ x + b
            # SiLU: z * sigmoid(z)
            x = z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
        raw = self.weights[-1] @ x + self.biases[-1]
        return self.max_force * np.tanh(raw / self.max_force)
