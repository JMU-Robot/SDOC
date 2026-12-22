import omni.isaac.lab.envs.mdp as mdp
import omni.isaac.lab.sim as sim_utils
import omni.isaac.lab.terrains as terrain_gen
from omni.isaac.lab.assets import ArticulationCfg, AssetBaseCfg
from omni.isaac.lab.envs import ManagerBasedEnvCfg
from omni.isaac.lab.managers import EventTermCfg as EventTerm
from omni.isaac.lab.managers import ObservationGroupCfg as ObsGroup
from omni.isaac.lab.managers import ObservationTermCfg as ObsTerm
from omni.isaac.lab.managers import SceneEntityCfg
from omni.isaac.lab.scene import InteractiveSceneCfg
from omni.isaac.lab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from omni.isaac.lab.utils import configclass
from omni.isaac.lab.utils.assets import NVIDIA_NUCLEUS_DIR
from robot_importer import BALANCEBOT_CFG
from map_importer import NAV_RANDOM_TERRAINS_CFG


@configclass
class BalanceNaviSceneCfg(InteractiveSceneCfg):
    terrain_importer_cfg = terrain_gen.TerrainImporterCfg(
        num_envs=1,
        env_spacing=2.5,
        prim_path="/World/ground",
        max_init_terrain_level=None,
        terrain_type="generator",
        terrain_generator=NAV_RANDOM_TERRAINS_CFG.replace(curriculum=True),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link", update_period=0.01, history_length=1, debug_vis=False
    )
    simulate_lidar = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link/simlidar",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.275)),
        attach_yaw_only=False,
        update_period=1 / 10,
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1, vertical_fov_range=[0, 0], horizontal_fov_range=[-90, 90], horizontal_res=9
        ),
        max_distance=2.0,
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=900.0,
            texture_file=f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/kloofendal_48d_partly_cloudy_4k.hdr",
            visible_in_primary_ray=False,
        ),
    )

    # Loading robots
    robot = BALANCEBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class ActionsCfg:
    joint_efforts = mdp.JointEffortActionCfg(asset_name="robot", joint_names=["left_joint", "right_joint"], scale=1.2)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_vel = ObsTerm(func=mdp.joint_vel)
        root_pos_w = ObsTerm(func=mdp.root_pos_w)
        root_quat_w = ObsTerm(func=mdp.root_quat_w)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-1, 1), "y": (-1, 1), "pitch": (-0.3, 0.3), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "pitch": (-0.05, 0.05),
            },
        },
    )

    reset_base_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (0.6, 1.4),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    reset_left_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="left_link"),
            "mass_distribution_params": (0.6, 1.4),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    reset_right_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="right_link"),
            "mass_distribution_params": (0.6, 1.4),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )


@configclass
class BalanceNaviEnvCfg(ManagerBasedEnvCfg):
    scene: BalanceNaviSceneCfg = BalanceNaviSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    robot: ArticulationCfg = BALANCEBOT_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    def __post_init__(self):
        self.decimation = 1
        self.episode_length_s = 100.0
        self.sim_dt = 0.01


def make_env_cfg(num_envs):
    cfg = BalanceNaviEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.scene.terrain_importer_cfg.num_envs = num_envs
    return cfg
