"""Live 3D MuJoCo Studio SimPlugin for Hybrid (MuJoCo + Equinox) vs. Baseline Physics.

Renders two non-colliding instances of the selected robotics scenario in real time:
  - Active Simulated Robot (Blue = Hybrid MuJoCo + Equinox, Red = Analytical Baseline)
  - Ground-Truth Reference Ghost (Translucent Green = Hidden Real-World Physics)
"""

from __future__ import annotations

import pathlib

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

from hybrid_sim.residual import NumpyResidualForceNet

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "results" / "weights"

EPISODE_DURATION = 2.6  # seconds before optional auto-loop


def _sigmoid(x: float | np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softplus(x: float | np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x_arr))) + np.maximum(x_arr, 0.0)


def _baseline_force_np(
    scenario: str, qpos: np.ndarray, qvel: np.ndarray, ctrl: np.ndarray
) -> np.ndarray:
    del ctrl
    if scenario == "soft_terrain":
        z = float(qpos[1])
        vx, vz = float(qvel[0]), float(qvel[1])
        eps = 0.008
        pen = float(eps * _softplus(-z / eps))
        in_ground = float(_sigmoid(-z / eps))
        fz = 900.0 * pen - in_ground * 8.0 * vz
        fx = -in_ground * 4.0 * vx
        return np.array([fx, fz], dtype=np.float64)
    return np.zeros_like(qvel, dtype=np.float64)


def _true_residual_force_np(
    scenario: str, qpos: np.ndarray, qvel: np.ndarray, ctrl: np.ndarray
) -> np.ndarray:
    if scenario == "arm_2dof":
        q1, q2 = float(qpos[0]), float(qpos[1])
        v1, v2 = float(qvel[0]), float(qvel[1])
        s1, s2 = np.tanh(v1 / 0.12), np.tanh(v2 / 0.12)
        stribeck1 = 1.6 + 1.4 * np.exp(-((v1 / 0.45) ** 2))
        stribeck2 = 0.9 + 0.8 * np.exp(-((v2 / 0.45) ** 2))
        f_fric1 = -s1 * stribeck1 * (1.0 + 0.25 * s1) - 0.35 * v1 * abs(v1)
        f_fric2 = -s2 * stribeck2 * (1.0 - 0.20 * s2) - 0.20 * v2 * abs(v2)
        cable_tau = 1.35 * np.sin(q1 - q2) + 0.25 * (q1 - q2)
        f_gear1 = -0.16 * ctrl[0] * np.tanh(abs(ctrl[0]) / 2.0)
        f_gear2 = -0.14 * ctrl[1] * np.tanh(abs(ctrl[1]) / 1.5)
        return np.array(
            [f_fric1 - cable_tau + f_gear1, f_fric2 + cable_tau + f_gear2],
            dtype=np.float64,
        )

    if scenario == "quadrotor":
        _, z, theta = float(qpos[0]), float(qpos[1]), float(qpos[2])
        vx, vz, omega = float(qvel[0]), float(qvel[1]), float(qvel[2])
        total_thrust = max(float(ctrl[0] + ctrl[1]), 0.0)
        z_eff = max(z, 0.08)
        ground_factor = 0.42 / (1.0 + (z_eff / 0.38) ** 2)
        f_ge_mag = ground_factor * total_thrust
        f_ge_x = f_ge_mag * np.sin(theta)
        f_ge_z = f_ge_mag * np.cos(theta)
        speed = np.sqrt(vx**2 + vz**2 + 1e-4)
        f_drag_x = -0.35 * speed * vx - 0.18 * vx
        f_drag_z = -0.45 * speed * vz - 0.20 * vz
        tau_drag = -0.06 * abs(omega) * omega - 0.04 * omega
        tau_flap = -0.08 * vx * (1.0 + 0.04 * total_thrust)
        return np.array(
            [f_ge_x + f_drag_x, f_ge_z + f_drag_z, tau_drag + tau_flap],
            dtype=np.float64,
        )

    if scenario == "planar_push":
        x, y, yaw = float(qpos[0]), float(qpos[1]), float(qpos[2])
        vx, vy, omega = float(qvel[0]), float(qvel[1]), float(qvel[2])
        c, s = np.cos(yaw), np.sin(yaw)
        v_long = c * vx + s * vy
        v_lat = -s * vx + c * vy
        mu = 1.0 + 0.65 * np.sin(1.8 * x) * np.cos(1.6 * y)
        f_long = -mu * (1.1 * np.tanh(v_long / 0.08) + 0.35 * v_long)
        f_lat = -mu * (2.4 * np.tanh(v_lat / 0.08) + 0.85 * v_lat)
        fx = c * f_long - s * f_lat
        fy = s * f_long + c * f_lat
        tau_swirl = (
            mu * (0.45 * np.tanh(v_long / 0.12) - 0.30 * np.tanh(v_lat / 0.12))
            - 0.25 * np.tanh(omega / 0.10)
        )
        return np.array([fx, fy, tau_swirl], dtype=np.float64)

    if scenario == "soft_terrain":
        _, z = float(qpos[0]), float(qpos[1])
        vx, vz = float(qvel[0]), float(qvel[1])
        eps = 0.015
        depth = float(eps * _softplus((0.22 - z) / eps))
        in_sand = float(_sigmoid((0.22 - z) / eps))
        f_bekker = 420.0 * (depth**1.5)
        f_damp_z = -in_sand * (
            26.0 * (depth + 0.02) * vz + 18.0 * depth * abs(vz) * vz
        )
        f_plow_x = -in_sand * (45.0 * depth * vx + 6.0 * depth * np.tanh(vx / 0.12))
        return np.array([f_plow_x, f_bekker + f_damp_z], dtype=np.float64)

    raise ValueError(f"Unknown scenario: {scenario}")


def _sample_episode_params(scenario: str, seed: int) -> dict:
    rng = np.random.default_rng(1000 + seed)
    if scenario == "arm_2dof":
        return {
            "q0": rng.uniform(-0.85, 0.85, size=2),
            "v0": rng.uniform(-0.4, 0.4, size=2),
            "amp": rng.uniform(3.0, 5.8, size=2),
            "freq": rng.uniform(1.0, 2.8, size=2),
            "phase": rng.uniform(0.0, 2.0 * np.pi, size=2),
        }
    if scenario == "quadrotor":
        return {
            "q0": np.array(
                [rng.uniform(-0.3, 0.3), rng.uniform(0.32, 0.85), rng.uniform(-0.14, 0.14)]
            ),
            "v0": np.array(
                [rng.uniform(-0.5, 0.5), rng.uniform(-0.25, 0.2), rng.uniform(-0.15, 0.15)]
            ),
            "base_thrust": float(rng.uniform(4.35, 4.95)),
            "osc_amp": float(rng.uniform(0.4, 0.95)),
            "osc_freq": float(rng.uniform(1.2, 2.6)),
            "diff_amp": float(rng.uniform(-0.12, 0.12)),
            "diff_freq": float(rng.uniform(1.4, 2.8)),
        }
    if scenario == "planar_push":
        return {
            "q0": np.array(
                [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-1.0, 1.0)]
            ),
            "v0": rng.uniform(-0.25, 0.25, size=3),
            "amp_x": float(rng.uniform(2.5, 4.8)),
            "amp_y": float(rng.uniform(-3.0, 3.0)),
            "amp_yaw": float(rng.uniform(-0.5, 0.5)),
            "freq": float(rng.uniform(1.0, 2.3)),
            "phase": float(rng.uniform(0.0, 2.0 * np.pi)),
        }
    if scenario == "soft_terrain":
        return {
            "q0": np.array([rng.uniform(-0.15, 0.15), rng.uniform(0.36, 0.58)]),
            "v0": np.array([rng.uniform(0.6, 1.4), rng.uniform(-0.4, 0.3)]),
            "hop_amp": float(rng.uniform(9.5, 14.5)),
            "hop_freq": float(rng.uniform(3.2, 5.2)),
            "phase": float(rng.uniform(0.0, 2.0 * np.pi)),
            "drive_x": float(rng.uniform(0.8, 2.2)),
        }
    raise ValueError(f"Unknown scenario: {scenario}")


def _eval_ctrl(scenario: str, params: dict, t: float) -> np.ndarray:
    if scenario == "arm_2dof":
        amp, freq, phase = params["amp"], params["freq"], params["phase"]
        u = amp * np.sin(freq * t + phase) + 0.4 * amp * np.cos(1.7 * freq * t - 0.5 * phase)
        u[1] *= 0.55
        return u.astype(np.float64)
    if scenario == "quadrotor":
        coll = params["base_thrust"] + params["osc_amp"] * np.sin(params["osc_freq"] * t)
        diff = params["diff_amp"] * np.sin(params["diff_freq"] * t)
        return np.clip([coll + diff, coll - diff], 1.0, 9.0).astype(np.float64)
    if scenario == "planar_push":
        f, p = params["freq"], params["phase"]
        fx = params["amp_x"] * np.cos(f * t + p) + 0.5
        fy = params["amp_y"] * np.sin(1.3 * f * t + 0.5 * p)
        tz = params["amp_yaw"] * np.sin(1.6 * f * t)
        return np.array([fx, fy, tz], dtype=np.float64)
    if scenario == "soft_terrain":
        fz = params["hop_amp"] * (max(0.0, np.sin(params["hop_freq"] * t + params["phase"])) ** 2)
        fx = params["drive_x"]
        return np.array([fx, fz], dtype=np.float64)
    raise ValueError(f"Unknown scenario: {scenario}")


def _add_studio_environment(spec: mujoco.MjSpec, azimuth: float = 120.0, elevation: float = -18.0) -> None:
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.visual.rgba.haze = [0.12, 0.18, 0.26, 1.0]
    spec.visual.global_.azimuth = azimuth
    spec.visual.global_.elevation = elevation

    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.24, 0.38, 0.55],
        rgb2=[0.04, 0.06, 0.10],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="groundplane",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.18, 0.24, 0.32],
        rgb2=[0.11, 0.16, 0.22],
        markrgb=[0.6, 0.7, 0.8],
        width=300,
        height=300,
    )
    ground = spec.add_material(
        name="groundplane", texrepeat=[6, 6], texuniform=True, reflectance=0.18
    )
    ground.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"

    spec.default.geom.contype = 0
    spec.default.geom.conaffinity = 0

    world = spec.worldbody
    world.add_light(
        pos=[0.0, -1.5, 3.0],
        dir=[0.0, 0.3, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        material="groundplane",
    )


class SimPlugin(plugin.SimPlugin):
    """Drives the real-time 3D Hybrid vs. Baseline MuJoCo simulation."""

    scenario: str = "arm_2dof"
    use_hybrid: bool = True
    show_ghost: bool = True
    episode_seed: int = 0
    loop_episode: bool = True

    nq_single: int = 2
    nu_single: int = 2
    residual_net: NumpyResidualForceNet | None = None
    episode_params: dict | None = None
    reset_requested: bool = True
    step_count: int = 0
    error_sum: float = 0.0
    last_res_norm: float = 0.0

    def _load_weights(self) -> None:
        path = WEIGHTS_DIR / f"{self.scenario}.npz"
        if path.exists():
            self.residual_net = NumpyResidualForceNet(path)
        else:
            self.residual_net = None

    def _active_rgba(self) -> list[float]:
        # Vibrant Blue for Hybrid, Crimson Red for Analytical Baseline
        return [0.15, 0.45, 0.95, 1.0] if self.use_hybrid else [0.90, 0.22, 0.22, 1.0]

    def _ghost_rgba(self) -> list[float]:
        return [0.12, 0.85, 0.48, 0.42] if self.show_ghost else [0.12, 0.85, 0.48, 0.0]

    def build_spec(self) -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        spec.modelname = f"hybrid_{self.scenario}"
        spec.option.gravity = [0.0, 0.0, -9.81]

        active_rgba = self._active_rgba()
        ghost_rgba = self._ghost_rgba()

        if self.scenario == "arm_2dof":
            self.nq_single, self.nu_single = 2, 2
            spec.option.timestep = 0.01
            spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
            _add_studio_environment(spec, azimuth=90.0, elevation=-12.0)

            # Base pedestal
            spec.worldbody.add_geom(
                name="pedestal",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[0.0, 0.0, 0.5],
                size=[0.06, 0.5, 0.0],
                rgba=[0.35, 0.38, 0.44, 1.0],
            )

            for prefix, y_off, rgba in (
                ("sim", 0.0, active_rgba),
                ("gt", 0.0, ghost_rgba),
            ):
                b1 = spec.worldbody.add_body(name=f"{prefix}_link1", pos=[0.0, y_off, 1.0])
                b1.add_joint(
                    name=f"{prefix}_j1",
                    type=mujoco.mjtJoint.mjJNT_HINGE,
                    axis=[0, 1, 0],
                    damping=0.15,
                )
                b1.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=[0, 0, 0, 0, 0, -0.40],
                    size=[0.032, 0, 0],
                    mass=1.4,
                    rgba=rgba,
                )
                b1.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    pos=[0, 0, 0],
                    size=[0.048, 0, 0],
                    mass=0.001,
                    rgba=[0.85, 0.88, 0.92, rgba[3]],
                )
                b2 = b1.add_body(name=f"{prefix}_link2", pos=[0.0, 0.0, -0.40])
                b2.add_joint(
                    name=f"{prefix}_j2",
                    type=mujoco.mjtJoint.mjJNT_HINGE,
                    axis=[0, 1, 0],
                    damping=0.10,
                )
                b2.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=[0, 0, 0, 0, 0, -0.35],
                    size=[0.026, 0, 0],
                    mass=0.9,
                    rgba=rgba,
                )
                b2.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    pos=[0, 0, -0.35],
                    size=[0.042, 0, 0],
                    mass=0.001,
                    rgba=[1.0, 0.82, 0.2, rgba[3]],
                )
                spec.add_actuator(
                    name=f"{prefix}_act1",
                    trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    target=f"{prefix}_j1",
                    gear=[1, 0, 0, 0, 0, 0],
                )
                spec.add_actuator(
                    name=f"{prefix}_act2",
                    trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    target=f"{prefix}_j2",
                    gear=[1, 0, 0, 0, 0, 0],
                )

        elif self.scenario == "quadrotor":
            self.nq_single, self.nu_single = 3, 2
            spec.option.timestep = 0.01
            spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
            _add_studio_environment(spec, azimuth=95.0, elevation=-14.0)

            # Subtle visual ground-effect air-cushion slab near z in [0, 0.35]
            spec.worldbody.add_geom(
                name="ground_effect_zone",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.0, 0.16],
                size=[2.2, 0.8, 0.16],
                rgba=[0.35, 0.72, 1.0, 0.08],
            )

            for prefix, rgba in (("sim", active_rgba), ("gt", ghost_rgba)):
                body = spec.worldbody.add_body(name=f"{prefix}_drone", pos=[0.0, 0.0, 0.0])
                body.add_joint(name=f"{prefix}_x", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=0.02)
                body.add_joint(name=f"{prefix}_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=0.02)
                body.add_joint(name=f"{prefix}_pitch", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=0.01)
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.22, 0.05, 0.03],
                    mass=1.0,
                    rgba=rgba,
                )
                # Visual rotor discs
                for rx in (-0.20, 0.20):
                    body.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        pos=[rx, 0.0, 0.04],
                        size=[0.11, 0.008, 0.0],
                        mass=0.0001,
                        rgba=[0.95, 0.95, 0.98, rgba[3] * 0.85],
                    )
                body.add_site(name=f"{prefix}_left_rotor", pos=[-0.20, 0.0, 0.0])
                body.add_site(name=f"{prefix}_right_rotor", pos=[0.20, 0.0, 0.0])
                spec.add_actuator(
                    name=f"{prefix}_t_left",
                    trntype=mujoco.mjtTrn.mjTRN_SITE,
                    target=f"{prefix}_left_rotor",
                    gear=[0, 0, 1, 0, 0, 0],
                )
                spec.add_actuator(
                    name=f"{prefix}_t_right",
                    trntype=mujoco.mjtTrn.mjTRN_SITE,
                    target=f"{prefix}_right_rotor",
                    gear=[0, 0, 1, 0, 0, 0],
                )

        elif self.scenario == "planar_push":
            self.nq_single, self.nu_single = 3, 3
            spec.option.timestep = 0.01
            spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
            _add_studio_environment(spec, azimuth=135.0, elevation=-48.0)

            # Visual friction patches on the table
            for gx in (-0.9, 0.0, 0.9):
                for gy in (-0.8, 0.8):
                    spec.worldbody.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[gx, gy, 0.002],
                        size=[0.35, 0.35, 0.002],
                        rgba=[0.85, 0.65, 0.25, 0.18],
                    )

            for prefix, rgba in (("sim", active_rgba), ("gt", ghost_rgba)):
                body = spec.worldbody.add_body(name=f"{prefix}_slider", pos=[0.0, 0.0, 0.05])
                body.add_joint(name=f"{prefix}_x", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=0.55)
                body.add_joint(name=f"{prefix}_y", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], damping=0.55)
                body.add_joint(name=f"{prefix}_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=0.12)
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.14, 0.09, 0.045],
                    mass=1.2,
                    rgba=rgba,
                )
                # Heading indicator nose so yaw rotation is unmistakable
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[0.12, 0.0, 0.035],
                    size=[0.04, 0.025, 0.02],
                    mass=0.0001,
                    rgba=[1.0, 0.85, 0.2, rgba[3]],
                )
                for jname in ("x", "y", "yaw"):
                    spec.add_actuator(
                        name=f"{prefix}_push_{jname}",
                        trntype=mujoco.mjtTrn.mjTRN_JOINT,
                        target=f"{prefix}_{jname}",
                        gear=[1, 0, 0, 0, 0, 0],
                    )

        elif self.scenario == "soft_terrain":
            self.nq_single, self.nu_single = 2, 2
            spec.option.timestep = 0.008
            spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
            _add_studio_environment(spec, azimuth=95.0, elevation=-16.0)

            # Translucent 22cm sandy/granular terrain layer above the bedrock floor
            spec.worldbody.add_geom(
                name="sand_layer",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[1.2, 0.0, 0.11],
                size=[2.4, 0.7, 0.11],
                rgba=[0.84, 0.68, 0.40, 0.34],
            )

            for prefix, rgba in (("sim", active_rgba), ("gt", ghost_rgba)):
                body = spec.worldbody.add_body(name=f"{prefix}_foot", pos=[0.0, 0.0, 0.05])
                body.add_joint(name=f"{prefix}_x", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=0.05)
                body.add_joint(name=f"{prefix}_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=0.05)
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[0.055, 0.0, 0.0],
                    mass=1.5,
                    rgba=rgba,
                )
                # Visual hopper leg strut above foot
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=[0.0, 0.0, 0.04, 0.0, 0.0, 0.24],
                    size=[0.022, 0.0, 0.0],
                    mass=0.0001,
                    rgba=[0.88, 0.90, 0.94, rgba[3]],
                )
                spec.add_actuator(
                    name=f"{prefix}_push_x",
                    trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    target=f"{prefix}_x",
                    gear=[1, 0, 0, 0, 0, 0],
                )
                spec.add_actuator(
                    name=f"{prefix}_hop_z",
                    trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    target=f"{prefix}_z",
                    gear=[1, 0, 0, 0, 0, 0],
                )

        return spec

    def _reset_episode_state(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.episode_params = _sample_episode_params(self.scenario, self.episode_seed)
        mujoco.mj_resetData(model, data)
        q0 = self.episode_params["q0"]
        v0 = self.episode_params["v0"]
        n = self.nq_single
        data.qpos[:n] = q0
        data.qpos[n : 2 * n] = q0
        data.qvel[:n] = v0
        data.qvel[n : 2 * n] = v0
        data.time = 0.0
        self.step_count = 0
        self.error_sum = 0.0
        self.last_res_norm = 0.0
        mujoco.mj_forward(model, data)

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        self._load_weights()
        spec = self.build_spec()
        self.handle.set_model(spec)
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        if self.reset_requested or self.episode_params is None:
            self.reset_requested = False
            self._reset_episode_state(event.model, event.data)

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.reset_requested = True
            self.handle.reload()

    @messages.handler
    def on_sim_config(self, snapshot: user_messages.SimConfig) -> None:
        self.scenario = snapshot.scenario
        self.use_hybrid = snapshot.use_hybrid
        self.show_ghost = snapshot.show_ghost
        self.episode_seed = snapshot.episode_seed
        self.loop_episode = snapshot.loop_episode
        self.reset_requested = True
        self.handle.reload()

    @messages.handler
    def on_reset_episode(self, event: user_messages.ResetEpisodeEvent) -> None:
        del event
        self.reset_requested = True
        self.handle.reload()

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        data = event.data
        if self.episode_params is None:
            self._reset_episode_state(event.model, data)

        n = self.nq_single
        m = self.nu_single
        ctrl = _eval_ctrl(self.scenario, self.episode_params, float(data.time))
        data.ctrl[:m] = ctrl
        data.ctrl[m : 2 * m] = ctrl

        # Active simulated robot
        q_sim = np.array(data.qpos[:n], dtype=np.float64)
        v_sim = np.array(data.qvel[:n], dtype=np.float64)
        f_base_sim = _baseline_force_np(self.scenario, q_sim, v_sim, ctrl)
        if self.use_hybrid and self.residual_net is not None:
            f_res_sim = self.residual_net(q_sim, v_sim, ctrl)
        else:
            f_res_sim = np.zeros(n, dtype=np.float64)
        self.last_res_norm = float(np.linalg.norm(f_res_sim))
        data.qfrc_applied[:n] = f_base_sim + f_res_sim

        # Ground-truth reference ghost
        q_gt = np.array(data.qpos[n : 2 * n], dtype=np.float64)
        v_gt = np.array(data.qvel[n : 2 * n], dtype=np.float64)
        f_base_gt = _baseline_force_np(self.scenario, q_gt, v_gt, ctrl)
        f_true_gt = _true_residual_force_np(self.scenario, q_gt, v_gt, ctrl)
        data.qfrc_applied[n : 2 * n] = f_base_gt + f_true_gt

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        data = event.data
        n = self.nq_single
        err = float(np.linalg.norm(data.qpos[:n] - data.qpos[n : 2 * n]))
        self.step_count += 1
        self.error_sum += err
        mean_err = self.error_sum / max(self.step_count, 1)

        if self.loop_episode and float(data.time) >= EPISODE_DURATION:
            self._reset_episode_state(event.model, data)

        self.handle.send_to_viewer(
            user_messages.SimTelemetry(
                scenario=self.scenario,
                use_hybrid=self.use_hybrid,
                sim_time=float(data.time),
                instant_error=err,
                mean_error=mean_err,
                residual_norm=self.last_res_norm,
                weights_loaded=self.residual_net is not None,
            )
        )
