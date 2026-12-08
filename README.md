# JAX + MuJoCo MJX + Equinox Hybrid Physics Engine

A modular **hybrid robotics physics simulator** that pairs an analytical **MuJoCo MJX** rigid-body core with a data-driven **Equinox** residual force network trained end-to-end through differentiable multi-step rollouts — plus a **real-time 3D MuJoCo Studio** interactive showcase.

> **Blog post:** Read the full write-up on my personal blog: [Building a Hybrid Robotics Physics Engine with JAX, MuJoCo MJX & Equinox](https://mattborghi.github.io/myblog/blog/hybrid-physics-jax-mujoco/)

### Live 3D MuJoCo Studio Web Viewer

![MuJoCo Studio 3D Showcase](results/studio_3d_showcase.png)

### Cross-Scenario OOD Benchmark

![Summary Dashboard](results/summary_dashboard.png)

## Architecture

Instead of hand-coding difficult real-world phenomena (nonlinear stiction, ground effect, anisotropic friction, granular sand sinkage), the analytical MuJoCo engine handles mass, inertia, kinematics, and integration, while a zero-initialized `ResidualForceNet` predicts generalized residual forces injected into `mjx_data.qfrc_applied`:

```text
state (q, q̇), ctrl (u)
   ├──► MuJoCo MJX Analytical Core  ──► base dynamics
   └──► Equinox ResidualForceNet    ──► qfrc_applied (learned residual force)
                                              │
                                       mjx.step() (differentiable)
                                              │
                                       next state (q', q̇')
```

The network is trained **purely from observed state trajectories** `(qpos, qvel)` via curriculum multi-step rollout backpropagation (`jax.lax.scan` + `jax.value_and_grad`) — never supervising on the hidden ground-truth forces.

## Benchmark Results (Out-of-Distribution Test Rollouts)

| Scenario | Unmodeled "Real-World" Physics | Baseline RMSE | Hybrid RMSE | Error Reduction | Hidden Force Recovered |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. 2-DOF Arm** | Stribeck stiction, asymmetric friction, torque loss, cable coupling | `6.6361` | **`0.0985`** | **-98.5%** | 59.4% |
| **2. Quadrotor** | Proximity ground effect, quadratic drag, blade-flapping pitch | `1.3338` | **`0.0396`** | **-97.0%** | 72.6% |
| **3. Planar Push** | Spatially varying roughness, body-frame anisotropic friction, swirl | `0.8696` | **`0.3562`** | **-59.0%** | 52.1% |
| **4. Soft Terrain** | Bekker sand sinkage ($d^{1.5}$), viscoelastic damping, plowing drag | `0.4289` | **`0.0255`** | **-94.1%** | 77.2% |

### Scenario Diagnostics

| 1. 2-DOF Robot Arm | 2. Quadrotor Flight |
| :---: | :---: |
| ![2-DOF Arm](results/arm_2dof_comparison.png) | ![Quadrotor](results/quadrotor_comparison.png) |

| 3. Planar Pushing | 4. Soft Terrain Hopper |
| :---: | :---: |
| ![Planar Push](results/planar_push_comparison.png) | ![Soft Terrain](results/soft_terrain_comparison.png) |

## Quickstart

### 1. Train & Benchmark All 4 Scenarios
```bash
# Run all 4 scenarios, save trained weights (.npz), plots, and metrics
uv run python scripts/run_showcase.py --scenario all

# Or run a single scenario
uv run python scripts/run_showcase.py --scenario arm_2dof
```

### 2. Real-Time 3D Interactive Showcase (MuJoCo Studio)
The `studio/` directory contains a MuJoCo Studio plugin (`messages.py`, `sim_plugin.py`, `viewer_plugin.py`) that renders any of the 4 scenarios in 3D in real time with:
- A live toggle between **Hybrid (MuJoCo + Equinox NN) [Blue]** and **Analytical MuJoCo Baseline [Red]**
- A translucent **Ground-Truth Reference Ghost [Green]** running the hidden real-world physics alongside the active robot
- Live tracking error and residual force telemetry

```bash
uv run python -m mujoco.studio.viewer --plugins=studio/sim_plugin.py,studio/viewer_plugin.py
```

## Project Layout

```text
├── src/hybrid_sim/
│   ├── residual.py          # Equinox ResidualForceNet + NumPy real-time evaluator
│   ├── simulator.py         # Differentiable HybridMJXSimulator (qfrc_applied injection)
│   ├── trainer.py           # Curriculum multi-step rollout trainer (Optax AdamW)
│   ├── visualize.py         # 4-panel diagnostics & summary dashboard
│   └── scenarios/           # 4 robotics benchmarks (arm_2dof, quadrotor, planar_push, soft_terrain)
├── studio/                  # Real-time 3D MuJoCo Studio plugins (messages, sim_plugin, viewer_plugin)
├── scripts/run_showcase.py  # Training, evaluation, and weight export CLI
└── results/                 # Saved benchmark plots, metrics JSON, and trained .npz weights
```
