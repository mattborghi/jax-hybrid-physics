"""CLI runner for the 4-scenario JAX + MuJoCo MJX + Equinox hybrid physics showcase."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hybrid_sim.scenarios import SCENARIOS, PhysicsScenario
from hybrid_sim.simulator import HybridMJXSimulator
from hybrid_sim.trainer import train_hybrid_model
from hybrid_sim.visualize import plot_scenario_comparison, plot_summary_dashboard

# Enable persistent XLA cache for faster repeat runs
jax.config.update("jax_compilation_cache_dir", "/tmp/jax_hybrid_physics_cache")


def run_scenario(
    scenario: PhysicsScenario,
    out_dir: Path,
    num_train: int = 24,
    num_test: int = 8,
    train_horizon: int = 160,
    test_horizon: int = 200,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    print("=" * 72)
    print(f"Running {scenario.title}")
    print(f"  {scenario.description}")
    print("=" * 72)

    has_base_force = scenario.baseline_force(
        jnp.zeros(1), jnp.zeros(1), jnp.zeros(1)
    ) is not None if False else type(scenario).baseline_force is not PhysicsScenario.baseline_force
    sim = HybridMJXSimulator(
        scenario.build_xml(),
        baseline_force_fn=scenario.baseline_force if has_base_force else None,
    )
    key = jax.random.PRNGKey(seed)
    k_train, k_test = jax.random.split(key)

    print(f"  Generating {num_train} train episodes (T={train_horizon}) & {num_test} OOD test episodes (T={test_horizon})...")
    train_batch = scenario.generate_dataset(sim, k_train, num_episodes=num_train, horizon=train_horizon, ood=False)
    test_batch = scenario.generate_dataset(sim, k_test, num_episodes=num_test, horizon=test_horizon, ood=True)

    cfg = scenario.train_config()
    cfg.seed = seed
    print("  Training Equinox ResidualForceNet via differentiable MJX rollouts...")
    train_res = train_hybrid_model(sim, train_batch, cfg, verbose=True)

    weights_path = out_dir / "weights" / f"{scenario.name}.npz"
    train_res.model.save_numpy(weights_path)
    print(f"  Saved weights -> {weights_path}")

    # Evaluate on OOD test episodes
    @jax.jit
    def eval_baseline(q0_b, v0_b, c_b):
        return jax.vmap(lambda q0, v0, c: sim.rollout(q0, v0, c, force_fn=None))(q0_b, v0_b, c_b)

    @jax.jit
    def eval_hybrid(q0_b, v0_b, c_b):
        return jax.vmap(lambda q0, v0, c: sim.rollout(q0, v0, c, force_fn=train_res.model))(q0_b, v0_b, c_b)

    base_res = eval_baseline(test_batch.init_qpos, test_batch.init_qvel, test_batch.ctrl)
    hyb_res = eval_hybrid(test_batch.init_qpos, test_batch.init_qvel, test_batch.ctrl)

    q_true = np.asarray(test_batch.qpos)
    q_base = np.asarray(base_res.qpos)
    q_hyb = np.asarray(hyb_res.qpos)
    f_true = np.asarray(test_batch.qfrc_true)
    f_hyb = np.asarray(hyb_res.qfrc_res)

    base_pos_rmse = float(np.sqrt(np.mean((q_base - q_true) ** 2)))
    hyb_pos_rmse = float(np.sqrt(np.mean((q_hyb - q_true) ** 2)))
    rmse_reduction_pct = 100.0 * (1.0 - hyb_pos_rmse / max(base_pos_rmse, 1e-8))

    base_frc_rmse = float(np.sqrt(np.mean(f_true**2)))
    hyb_frc_rmse = float(np.sqrt(np.mean((f_hyb - f_true) ** 2)))
    frc_recovery_pct = 100.0 * (1.0 - hyb_frc_rmse / max(base_frc_rmse, 1e-8))

    elapsed = time.perf_counter() - t0
    metrics = {
        "name": scenario.name,
        "title": scenario.title,
        "short_title": scenario.short_title,
        "baseline_pos_rmse": base_pos_rmse,
        "hybrid_pos_rmse": hyb_pos_rmse,
        "rmse_reduction_pct": rmse_reduction_pct,
        "baseline_force_rmse": base_frc_rmse,
        "hybrid_force_rmse": hyb_frc_rmse,
        "force_recovery_pct": frc_recovery_pct,
        "elapsed_sec": round(elapsed, 2),
    }

    print(
        f"  OOD Results ({elapsed:.1f}s):\n"
        f"    Position RMSE : {base_pos_rmse:.4f} (Baseline) -> {hyb_pos_rmse:.4f} (Hybrid) "
        f"[{rmse_reduction_pct:.1f}% reduction]\n"
        f"    Hidden Force  : {base_frc_rmse:.4f} (Baseline) -> {hyb_frc_rmse:.4f} (Hybrid) "
        f"[{frc_recovery_pct:.1f}% recovered]"
    )

    # Plot representative OOD test episode (index 0)
    xy_view = scenario.spatial_projection(q_true[0], q_base[0], q_hyb[0])
    plot_path = out_dir / f"{scenario.name}_comparison.png"
    plot_scenario_comparison(
        scenario_name=scenario.name,
        title=scenario.title,
        dt=sim.dt,
        qpos_true=q_true[0],
        qpos_base=q_base[0],
        qpos_hyb=q_hyb[0],
        qfrc_true=f_true[0],
        qfrc_hyb=f_hyb[0],
        dof_labels=scenario.dof_labels,
        loss_history=train_res.loss_history,
        metrics=metrics,
        save_path=plot_path,
        xy_view=xy_view,
    )
    print(f"  Saved plot -> {plot_path}\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JAX + MuJoCo MJX + Equinox Hybrid Physics Showcase")
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        choices=["all", *SCENARIOS.keys()],
        help="Which scenario to run (default: all)",
    )
    parser.add_argument("--out-dir", type=str, default="results", help="Directory for plots and metrics")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"JAX backend: {jax.default_backend()} | Devices: {jax.devices()}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = list(SCENARIOS.keys()) if args.scenario == "all" else [args.scenario]
    all_metrics: dict[str, dict] = {}
    for name in selected:
        scenario = SCENARIOS[name]()
        all_metrics[name] = run_scenario(scenario, out_dir=out_dir, seed=args.seed)

    metrics_path = out_dir / "benchmark_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2))
    print(f"Saved metrics -> {metrics_path}")

    if len(all_metrics) > 1:
        dash_path = out_dir / "summary_dashboard.png"
        plot_summary_dashboard(all_metrics, save_path=dash_path)
        print(f"Saved summary dashboard -> {dash_path}")


if __name__ == "__main__":
    main()
