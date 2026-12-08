"""Registry of all 4 hybrid physics showcase scenarios."""

from hybrid_sim.scenarios.arm_2dof import Arm2DOFScenario
from hybrid_sim.scenarios.base import PhysicsScenario
from hybrid_sim.scenarios.planar_push import PlanarPushScenario
from hybrid_sim.scenarios.quadrotor import QuadrotorScenario
from hybrid_sim.scenarios.soft_terrain import SoftTerrainScenario

SCENARIOS: dict[str, type[PhysicsScenario]] = {
    "arm_2dof": Arm2DOFScenario,
    "quadrotor": QuadrotorScenario,
    "planar_push": PlanarPushScenario,
    "soft_terrain": SoftTerrainScenario,
}

__all__ = [
    "PhysicsScenario",
    "Arm2DOFScenario",
    "QuadrotorScenario",
    "PlanarPushScenario",
    "SoftTerrainScenario",
    "SCENARIOS",
]
