"""Viewer-side Dear ImGui Studio plugin for Hybrid vs. Baseline 3D Showcase."""

from __future__ import annotations

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui


class ViewerPlugin(plugin.ViewerPlugin):
    """Interactive control panel to switch scenarios and toggle Hybrid vs. Baseline."""

    scenario: str = "arm_2dof"
    use_hybrid: bool = True
    show_ghost: bool = True
    episode_seed: int = 0
    loop_episode: bool = True
    telemetry: user_messages.SimTelemetry = user_messages.SimTelemetry()
    window_open: bool = True

    @messages.handler
    def on_telemetry(self, snapshot: user_messages.SimTelemetry) -> None:
        self.telemetry = snapshot

    def _send_config(self) -> None:
        self.viewer.send_to_sim(
            user_messages.SimConfig(
                scenario=self.scenario,
                use_hybrid=self.use_hybrid,
                show_ghost=self.show_ghost,
                episode_seed=self.episode_seed,
                loop_episode=self.loop_episode,
            )
        )

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "Hybrid Physics Showcase###HybridPhysicsPanel", self.window_open
        )
        try:
            if not expanded:
                return

            imgui.TextUnformatted("Physics Engine Mode")
            changed = False

            # Big clear toggle buttons for Baseline vs. Hybrid
            if imgui.RadioButton(
                "Hybrid (MuJoCo + Equinox NN) [Blue]", self.use_hybrid
            ):
                if not self.use_hybrid:
                    self.use_hybrid = True
                    changed = True

            if imgui.RadioButton(
                "Analytical MuJoCo Baseline [Red]", not self.use_hybrid
            ):
                if self.use_hybrid:
                    self.use_hybrid = False
                    changed = True

            imgui.Separator()
            imgui.TextUnformatted("Scenario")
            for key, label in user_messages.SCENARIO_CHOICES:
                if imgui.RadioButton(label, self.scenario == key):
                    if self.scenario != key:
                        self.scenario = key
                        changed = True

            imgui.Separator()
            ghost_changed, self.show_ghost = imgui.Checkbox(
                "Show Ground-Truth Ghost [Green]", self.show_ghost
            )
            loop_changed, self.loop_episode = imgui.Checkbox(
                "Auto-loop Episode (2.6s)", self.loop_episode
            )
            seed_changed, new_seed = imgui.InputInt("Episode Seed", self.episode_seed)
            if seed_changed:
                self.episode_seed = max(0, new_seed)

            if changed or ghost_changed or loop_changed or seed_changed:
                self._send_config()

            if imgui.Button("Replay Episode"):
                self.viewer.send_to_sim(user_messages.ResetEpisodeEvent())

            imgui.Separator()
            t = self.telemetry
            mode_str = "HYBRID (NN)" if t.use_hybrid else "BASELINE (Analytical)"
            imgui.TextUnformatted(f"Active Engine: {mode_str}")
            if t.use_hybrid and not t.weights_loaded:
                imgui.TextUnformatted("WARNING: weights .npz not found yet!")
            imgui.TextUnformatted(f"Sim Time      : {t.sim_time:5.2f} s")
            imgui.TextUnformatted(f"Instant Error : {t.instant_error:6.4f}")
            imgui.TextUnformatted(f"Mean Error    : {t.mean_error:6.4f}")
            imgui.TextUnformatted(f"Residual ||F||: {t.residual_norm:6.2f}")
        finally:
            imgui.End()
