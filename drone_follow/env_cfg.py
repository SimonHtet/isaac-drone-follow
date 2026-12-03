"""Environment config: the ARL quadrotor, a walking person, and rewards for following them."""

import math

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_assets.robots.arl_robot_1 import ARL_ROBOT_1_CFG
from isaaclab_contrib.assets import MultirotorCfg

import isaaclab_tasks.contrib.drone_arl.mdp as mdp

from . import mdp_terms as follow
from .person_command import PersonFollowCommandCfg


@configclass
class DroneFollowSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(size=(1000.0, 1000.0)))
    robot: MultirotorCfg = replace(ARL_ROBOT_1_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    # resampling = how often the person changes speed / turn rate
    person = PersonFollowCommandCfg(asset_name="robot", resampling_time_range=(2.0, 5.0), debug_vis=True)


@configclass
class ActionsCfg:
    # same as the ARL track-position task: the policy sets the 4 propeller thrusts directly
    thrust_command = mdp.ThrustActionCfg(
        asset_name="robot",
        scale=3.0,
        offset=3.0,
        preserve_order=False,
        use_default_offset=False,
        clip={
            "back_left_prop": (0.0, 6.0),
            "back_right_prop": (0.0, 6.0),
            "front_left_prop": (0.0, 6.0),
            "front_right_prop": (0.0, 6.0),
        },
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        follow_point = ObsTerm(func=follow.follow_point_rel_b, noise=Unoise(n_min=-0.05, n_max=0.05))
        person_position = ObsTerm(func=follow.person_rel_b, noise=Unoise(n_min=-0.05, n_max=0.05))
        person_velocity = ObsTerm(func=follow.person_vel_b, noise=Unoise(n_min=-0.05, n_max=0.05))
        gravity_dir = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    # drone starts somewhere near the person, a little tilted and moving
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-2.0, 2.0),
                "y": (-2.0, 2.0),
                "z": (1.2, 3.0),
                "yaw": (-math.pi, math.pi),
                "roll": (-math.pi / 9.0, math.pi / 9.0),
                "pitch": (-math.pi / 9.0, math.pi / 9.0),
            },
            "velocity_range": {
                "x": (-0.3, 0.3),
                "y": (-0.3, 0.3),
                "z": (-0.3, 0.3),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.2, 0.2),
            },
        },
    )


@configclass
class RewardsCfg:
    # main goal: sit on the follow point (coarse + fine kernel so there is a gradient from far away)
    follow_coarse = RewTerm(func=follow.follow_distance_exp, weight=15.0, params={"std": 2.0})
    follow_fine = RewTerm(func=follow.follow_distance_exp, weight=10.0, params={"std": 0.5})
    # move with the person instead of lagging and catching up
    match_velocity = RewTerm(func=follow.match_person_velocity_exp, weight=3.0, params={"std": 1.0})
    # point the nose (and later a camera) at the person
    face_person = RewTerm(func=follow.face_person_exp, weight=3.0, params={"std": 0.7})
    # fly smoothly
    no_spin = RewTerm(func=follow.ang_vel_exp, weight=2.0, params={"std": 3.0})
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    action_magnitude = RewTerm(func=mdp.action_l2, weight=-0.05)
    crash = RewTerm(func=mdp.is_terminated, weight=-50.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    too_low = DoneTerm(func=follow.too_low, params={"min_height": 0.3})
    lost_person = DoneTerm(func=follow.lost_person, params={"max_distance": 6.0})


@configclass
class DroneFollowPersonEnvCfg(ManagerBasedRLEnvCfg):
    # env_spacing > 2 x arena radius so neighbouring people/drones never overlap
    scene: DroneFollowSceneCfg = DroneFollowSceneCfg(num_envs=1024, env_spacing=14.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 10  # physics 100 Hz, policy 10 Hz
        self.episode_length_s = 20.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        )
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
        self.sim.use_newton_actuators = False
        self.scene.robot.actuators["thrusters"].dt = self.sim.dt
        # watch from behind and above the first drone
        self.viewer.eye = (-6.0, -6.0, 5.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)
