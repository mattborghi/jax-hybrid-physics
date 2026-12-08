"""Visualization utilities for Baseline vs. Hybrid vs. Ground Truth physics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STYLE_TRUE = {"color": "#111827", "linewidth": 2.4, "linestyle": "-", "label": "Ground Truth (Real)"}
STYLE_BASE = {"color": "#DC2626", "linewidth": 1.8, "linestyle": "--", "label": "Analytical MuJoCo Baseline"}
STYLE_HYB = {"color": "#2563EB", "linewidth": 2.0, "linestyle": "-", "label": "Hybrid (MuJoCo + Equinox)"}


def plot_scenario_comparison(
    scenario_name: str,
    title: str,
    dt: float,
    qpos_true: np.ndarray,
    qpos_base: np.ndarray,
    qpos_hyb: np.ndarray,
    qfrc_true: np.ndarray,
    qfrc_hyb: np.ndarray,
    dof_labels: list[str],
    loss_history: list[float],
    metrics: dict[str, float],
    save_path: Path,
    xy_view: tuple[np.ndarray, np.ndarray, np.ndarray, str, str] | None = None,
) -> None:
    """Create a rich 2x2 diagnostic figure for a single scenario."""
    T = qpos_true.shape[0]
    t = np.arange(T) * dt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Primary DOF trajectories over time
    ax = axes[0, 0]
    n_plot = min(len(dof_labels), qpos_true.shape[1])
    for i in range(n_plot):
        lbl_t = STYLE_TRUE["label"] if i == 0 else None
        lbl_b = STYLE_BASE["label"] if i == 0 else None
        lbl_h = STYLE_HYB["label"] if i == 0 else None
        alpha = 1.0 if i == 0 else 0.7
        ax.plot(t, qpos_true[:, i], **{**STYLE_TRUE, "label": lbl_t, "alpha": alpha})
        ax.plot(t, qpos_base[:, i], **{**STYLE_BASE, "label": lbl_b, "alpha": alpha})
        ax.plot(t, qpos_hyb[:, i], **{**STYLE_HYB, "label": lbl_h, "alpha": alpha})
    ax.set_title("State Trajectory Rollout (OOD Test)", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(" / ".join(dof_labels[:n_plot]))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    # Panel 2: Spatial / Phase Trajectory (2D view)
    ax = axes[0, 1]
    if xy_view is not None:
        xy_t, xy_b, xy_h, xlabel, ylabel = xy_view
        ax.plot(xy_t[:, 0], xy_t[:, 1], **STYLE_TRUE)
        ax.plot(xy_b[:, 0], xy_b[:, 1], **STYLE_BASE)
        ax.plot(xy_h[:, 0], xy_h[:, 1], **STYLE_HYB)
        ax.scatter(xy_t[0, 0], xy_t[0, 1], color="#10B981", s=55, zorder=5, label="Start")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title("2D Spatial Trajectory", fontweight="bold")
        ax.set_aspect("equal", adjustable="datalim")
    else:
        ax.plot(qpos_true[:, 0], qpos_true[:, -1], **STYLE_TRUE)
        ax.plot(qpos_base[:, 0], qpos_base[:, -1], **STYLE_BASE)
        ax.plot(qpos_hyb[:, 0], qpos_hyb[:, -1], **STYLE_HYB)
        ax.set_xlabel(dof_labels[0])
        ax.set_ylabel(dof_labels[-1])
        ax.set_title("State Space Path", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    # Panel 3: Recovered Unmodeled Force vs Ground Truth Force
    ax = axes[1, 0]
    ax.plot(t, qfrc_true[:, 0], **STYLE_TRUE)
    ax.plot(t, np.zeros_like(t), **STYLE_BASE)
    ax.plot(t, qfrc_hyb[:, 0], **STYLE_HYB)
    ax.set_title(f"Discovered Residual Force ({dof_labels[0]})", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Generalized Force / Torque")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="best")

    # Panel 4: Rollout Error Over Time + Training Loss Inset
    ax = axes[1, 1]
    err_base = np.linalg.norm(qpos_base - qpos_true, axis=-1)
    err_hyb = np.linalg.norm(qpos_hyb - qpos_true, axis=-1)
    ax.plot(t, err_base, color="#DC2626", linewidth=2.0, linestyle="--", label="Baseline Error")
    ax.plot(t, err_hyb, color="#2563EB", linewidth=2.2, label="Hybrid Error")
    ax.fill_between(t, err_hyb, err_base, where=(err_base >= err_hyb), color="#93C5FD", alpha=0.28)
    ax.set_title("Cumulative Position Error (L2 Norm)", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("||q_pred - q_true||")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    # Inset: training loss curve
    if loss_history:
        inset = ax.inset_axes([0.56, 0.54, 0.40, 0.38])
        inset.semilogy(loss_history, color="#4F46E5", linewidth=1.4)
        inset.set_title("Train Loss", fontsize=8)
        inset.tick_params(labelsize=7)
        inset.grid(True, alpha=0.25)

    improvement = metrics.get("rmse_reduction_pct", 0.0)
    fig.suptitle(
        f"{title}   |   OOD RMSE: {metrics['baseline_pos_rmse']:.4f} → {metrics['hybrid_pos_rmse']:.4f} "
        f"({improvement:.1f}% error reduction)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_summary_dashboard(
    all_metrics: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """Bar chart comparing Analytical Baseline vs. Hybrid RMSE across all scenarios."""
    names = list(all_metrics.keys())
    labels = [all_metrics[k]["short_title"] for k in names]
    base_vals = [all_metrics[k]["baseline_pos_rmse"] for k in names]
    hyb_vals = [all_metrics[k]["hybrid_pos_rmse"] for k in names]
    reductions = [all_metrics[k]["rmse_reduction_pct"] for k in names]

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    rects1 = ax.bar(x - width / 2, base_vals, width, label="Analytical MuJoCo Baseline", color="#EF4444", alpha=0.9)
    rects2 = ax.bar(x + width / 2, hyb_vals, width, label="Hybrid (MuJoCo + Equinox)", color="#2563EB", alpha=0.92)

    ax.set_ylabel("OOD Rollout Position RMSE (lower is better)", fontweight="bold")
    ax.set_title("Hybrid Physics Showcase: Analytical MuJoCo vs. Learned Residual Across 4 Scenarios", fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=10)

    for r1, r2, red in zip(rects1, rects2, reductions):
        h1 = r1.get_height()
        h2 = r2.get_height()
        ax.annotate(
            f"-{red:.0f}%",
            xy=(r2.get_x() + r2.get_width() / 2, h2),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1D4ED8",
        )
        ax.annotate(
            f"{h1:.3f}",
            xy=(r1.get_x() + r1.get_width() / 2, h1),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#991B1B",
        )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
