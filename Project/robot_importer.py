from pathlib import Path

import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.actuators import DelayedPDActuatorCfg
from omni.isaac.lab.assets.articulation import ArticulationCfg

BALANCEBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(Path(__file__).resolve().parent / "assets" / "balancebot.usd"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1000.0,
            rigid_body_enabled=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(2.0, 2.0, 0.05),
    ),
    actuators={
        "joint": DelayedPDActuatorCfg(
            joint_names_expr=[".*_joint"],
            min_delay=5,
            max_delay=5,
            effort_limit=1.2,
            velocity_limit=30.0,
            stiffness=0.0,  # 适度刚性，避免过硬响应
            damping=0.0,  # 模拟电机内阻或轮子摩擦阻尼，降低抖动
            friction=0.0,
            armature=0.001,
        ),
    },
)
