"""Apache-2.0 Unitree AS2 Lab posture & side-gait environment and PPO configurations.

Defines three hardware-faithful AS2 RL tasks (kp=40/40/60, kd=2.0/2.0/3.0,
effort_limit=[60, 60, 90] N·m, action_scale=0.35, sim-to-sim DR bridging 17.6 kg
mjlab -> 20.7 kg unitree_mujoco ``as2.xml``):

  1. ``Unitree-AS2-Base-Height`` (48D = 47D + target_base_height_m at index 47)
  2. ``Unitree-AS2-Euler-Pose``  (50D = 47D + [roll, pitch, yaw] rad at indices 47..50)
  3. ``Unitree-AS2-Side-Gait``   (48D = 47D + target_roll_rad at index 47)

Call ``register_lab_posture_tasks()`` inside standalone training scripts to register
all three tasks dynamically without modifying ``__init__.py``.
"""

from __future__ import annotations

import math

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import (
  EventTermCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task

from src.assets.robots import get_as2_robot_cfg
from src.tasks.velocity import mdp
from src.tasks.velocity.config.as2.env_cfgs import unitree_as2_flat_env_cfg
from src.tasks.velocity.config.as2.rl_cfg import unitree_as2_ppo_runner_cfg
from src.tasks.velocity.mdp import UniformVelocityCommandCfg, lab_posture
from src.tasks.velocity.rl import VelocityOnPolicyRunner


def _apply_as2_lab_hardware_and_dr(
  cfg: ManagerBasedRlEnvCfg,
  action_scale: float = 0.35,
) -> None:
  """Apply verified AS2 hardware limits (kp=40/40/60, kd=2/2/3, effort=60/60/90) + DR.

  Domain randomization is centered on real ``unitree_mujoco/unitree_robots/as2/as2.xml``
  (20.7 kg total mass vs 17.6 kg mjlab XML, 1.0/2.0 joint frictionloss, 0.2/0.5 damping)
  so policies transfer zero-shot with minimal steady-state height or angle sag.
  """
  robot_cfg = get_as2_robot_cfg()
  assert robot_cfg.articulation is not None
  robot_cfg.articulation.actuators = (
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*hip_.*",),
      stiffness=40.0,
      damping=2.0,
      effort_limit=60.0,
      armature=0.026,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*thigh_.*",),
      stiffness=40.0,
      damping=2.0,
      effort_limit=60.0,
      armature=0.026,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*calf_.*",),
      stiffness=60.0,
      damping=3.0,
      effort_limit=90.0,
      armature=0.038,
    ),
  )
  robot_cfg.articulation.soft_joint_pos_limit_factor = 0.96
  cfg.scene.entities = {"robot": robot_cfg}
  cfg.actions["joint_pos"].scale = action_scale

  cfg.events["base_mass"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "operation": "add",
      "ranges": (0.5, 4.0),
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.2, 2.2),
    },
  )
  cfg.events["joint_damping"] = EventTermCfg(
    mode="startup",
    func=dr.joint_damping,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.1, 0.6),
    },
  )
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.04, 0.04),
    1: (-0.04, 0.04),
    2: (-0.04, 0.04),
  }


def _add_base_crash_sensor(cfg: ManagerBasedRlEnvCfg) -> ContactSensorCfg:
  """Torso-only ground crash sensor (allows deep crouch without false calf resets)."""
  sensor = ContactSensorCfg(
    name="base_ground_crash",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      pattern=r"^base\d+_collision$",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (sensor,)
  return sensor


# ---------------------------------------------------------------------------
# 1. Unitree-AS2-Base-Height (48D)
# ---------------------------------------------------------------------------


def unitree_as2_base_height_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """AS2 continuous commanded base-height walking policy (48D obs)."""
  cfg = unitree_as2_flat_env_cfg(play=play)
  _apply_as2_lab_hardware_and_dr(cfg, action_scale=0.35)
  base_crash = _add_base_crash_sensor(cfg)

  # Direct velocity command (no heading_command) across required locomotion envelope.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.15
  twist_cmd.resampling_time_range = (4.0, 7.0)
  twist_cmd.ranges.lin_vel_x = (-0.8, 1.2)
  twist_cmd.ranges.lin_vel_y = (-0.4, 0.4)
  twist_cmd.ranges.ang_vel_z = (-1.5, 1.5)

  cfg.commands["base_height"] = lab_posture.TargetBaseHeightCommandCfg(
    entity_name="robot",
    resampling_time_range=(3.0, 6.0),
    height_range=(0.17, 0.39),
    default_height=0.33,
    low_band_prob=0.25,
    high_band_prob=0.20,
  )

  # Append target_base_height_m at index 47 (exact 48D actor contract).
  cfg.observations["actor"].terms["target_base_height"] = ObservationTermCfg(
    func=lab_posture.target_base_height_obs,
    params={"command_name": "base_height"},
  )
  cfg.observations["critic"].terms["target_base_height"] = ObservationTermCfg(
    func=lab_posture.target_base_height_obs,
    params={"command_name": "base_height"},
  )

  cfg.curriculum = {}
  cfg.episode_length_s = 14.0 if not play else int(1e9)
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.08, 0.08)

  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (6.0, 9.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.30, 0.30),
      "y": (-0.30, 0.30),
      "z": (-0.10, 0.10),
      "roll": (-0.25, 0.25),
      "pitch": (-0.25, 0.25),
      "yaw": (-0.35, 0.35),
    }

  # Terminate on severe rollover or hard torso crash; soft-penalize limb graze.
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(65.0)
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": base_crash.name, "force_threshold": 25.0},
  )

  site_names = ("FR", "FL", "RR", "RL")
  cfg.rewards = {
    "track_base_height": RewardTermCfg(
      func=lab_posture.track_base_height,
      weight=7.0,
      params={
        "command_name": "base_height",
        "sigma_tight": 0.022,
        "sigma_wide": 0.085,
      },
    ),
    "base_height_err_l2": RewardTermCfg(
      func=lab_posture.base_height_err_l2,
      weight=-14.0,
      params={"command_name": "base_height"},
    ),
    "track_linear_velocity": RewardTermCfg(
      func=lab_posture.track_linear_velocity_xy,
      weight=3.8,
      params={"command_name": "twist", "std": 0.35, "z_vel_weight": 0.20},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.track_angular_velocity,
      weight=2.2,
      params={"command_name": "twist", "std": 0.45},
    ),
    "body_orientation_l2": RewardTermCfg(
      func=mdp.body_orientation_l2,
      weight=-3.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
    ),
    "foot_gait": RewardTermCfg(
      func=mdp.feet_gait,
      weight=0.55,
      params={
        "period": 0.6,
        "offset": [0.0, 0.5, 0.5, 0.0],
        "threshold": 0.56,
        "command_threshold": 0.1,
        "command_name": "twist",
        "sensor_name": "feet_ground_contact",
      },
    ),
    "adaptive_foot_clearance": RewardTermCfg(
      func=lab_posture.adaptive_feet_clearance,
      weight=-0.8,
      params={
        "command_name": "twist",
        "height_command_name": "base_height",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.22,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "hip_centering_l2": RewardTermCfg(
      func=lab_posture.hip_centering_l2,
      weight=-0.45,
      params={
        "target_pos": (-0.1, 0.1, -0.1, 0.1),
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"),
          preserve_order=True,
        ),
      },
    ),
    "nonfoot_contact": RewardTermCfg(
      func=lab_posture.nonfoot_contact_penalty,
      weight=-1.5,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 15.0},
    ),
    "body_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty,
      weight=-0.05,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
    ),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing,
      weight=-5e-4,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.0e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-8.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.02),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-50.0),
  }
  return cfg


def unitree_as2_base_height_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_base_height"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.80,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.004
  cfg.save_interval = 250
  cfg.max_iterations = 1200
  return cfg


# ---------------------------------------------------------------------------
# 2. Unitree-AS2-Euler-Pose (50D)
# ---------------------------------------------------------------------------


def unitree_as2_euler_pose_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """AS2 standing 3-axis stabilized Euler pose gimbal policy (50D obs)."""
  cfg = unitree_as2_flat_env_cfg(play=play)
  _apply_as2_lab_hardware_and_dr(cfg, action_scale=0.35)
  base_crash = _add_base_crash_sensor(cfg)

  # Zero velocity command (standing stabilized gimbal; phase=[0, 0]).
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 1.0
  twist_cmd.resampling_time_range = (10.0, 10.0)
  twist_cmd.ranges.lin_vel_x = (0.0, 0.0)
  twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
  twist_cmd.ranges.ang_vel_z = (0.0, 0.0)

  cfg.commands["euler_pose"] = lab_posture.TargetEulerPoseCommandCfg(
    entity_name="robot",
    resampling_time_range=(2.5, 5.0),
    roll_range=(-0.32, 0.32),
    pitch_range=(-0.52, 0.52),
    yaw_range=(-0.32, 0.32),
  )

  # Append [target_roll, target_pitch, target_yaw] at indices 47..50 (exact 50D obs).
  cfg.observations["actor"].terms["target_euler_pose"] = ObservationTermCfg(
    func=lab_posture.target_euler_pose_obs,
    params={"command_name": "euler_pose"},
  )
  cfg.observations["critic"].terms["target_euler_pose"] = ObservationTermCfg(
    func=lab_posture.target_euler_pose_obs,
    params={"command_name": "euler_pose"},
  )

  cfg.curriculum = {}
  cfg.episode_length_s = 12.0 if not play else int(1e9)
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.06, 0.06)

  site_names = ("FR", "FL", "RR", "RL")
  site_cfg = SceneEntityCfg("robot", site_names=site_names, preserve_order=True)

  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (5.0, 8.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.15, 0.15),
      "y": (-0.15, 0.15),
      "z": (-0.06, 0.06),
      "roll": (-0.20, 0.20),
      "pitch": (-0.20, 0.20),
      "yaw": (-0.20, 0.20),
    }

  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(65.0)
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": base_crash.name, "force_threshold": 20.0},
  )

  cfg.rewards = {
    "euler_alive": RewardTermCfg(
      func=lab_posture.euler_alive,
      weight=2.5,
    ),
    "euler_track": RewardTermCfg(
      func=lab_posture.euler_track_orientation,
      weight=11.0,
      params={"command_name": "euler_pose", "asset_cfg": site_cfg},
    ),
    "euler_angle_l2": RewardTermCfg(
      func=lab_posture.euler_angle_err_l2,
      weight=-1.8,
      params={"command_name": "euler_pose", "asset_cfg": site_cfg},
    ),
    "euler_height": RewardTermCfg(
      func=lab_posture.euler_adaptive_height,
      weight=3.5,
      params={
        "command_name": "euler_pose",
        "nominal_height": 0.31,
        "sigma": 0.045,
      },
    ),
    "euler_feet_planted": RewardTermCfg(
      func=lab_posture.euler_feet_planted,
      weight=4.0,
      params={"sensor_name": "feet_ground_contact", "asset_cfg": site_cfg},
    ),
    "euler_foot_anchor": RewardTermCfg(
      func=lab_posture.euler_foot_anchor_exp,
      weight=4.0,
      params={"drift_sigma": 0.055, "vel_sigma": 0.25, "asset_cfg": site_cfg},
    ),
    "euler_base_still": RewardTermCfg(
      func=lab_posture.euler_base_still_exp,
      weight=2.5,
      params={"vel_sigma": 0.15},
    ),
    "euler_calm": RewardTermCfg(
      func=lab_posture.euler_calm_exp,
      weight=1.5,
      params={"ang_sigma": 0.85},
    ),
    "nonfoot_contact": RewardTermCfg(
      func=lab_posture.nonfoot_contact_penalty,
      weight=-1.0,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 15.0},
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-4.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.015),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-100.0),
  }
  return cfg


def unitree_as2_euler_pose_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_euler_pose"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.75,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.003
  cfg.save_interval = 250
  cfg.max_iterations = 1000
  return cfg


# ---------------------------------------------------------------------------
# 3. Unitree-AS2-Side-Gait (48D)
# ---------------------------------------------------------------------------


def unitree_as2_side_gait_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """AS2 sided roll-tilt locomotion policy (48D obs)."""
  cfg = unitree_as2_flat_env_cfg(play=play)
  _apply_as2_lab_hardware_and_dr(cfg, action_scale=0.35)
  base_crash = _add_base_crash_sensor(cfg)

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.12
  twist_cmd.resampling_time_range = (4.0, 7.0)
  twist_cmd.ranges.lin_vel_x = (-0.6, 0.8)
  twist_cmd.ranges.lin_vel_y = (-0.4, 0.4)
  twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)

  cfg.commands["roll_tilt"] = lab_posture.TargetRollTiltCommandCfg(
    entity_name="robot",
    resampling_time_range=(3.0, 6.0),
    roll_range=(-0.42, 0.42),
  )

  # Append target_roll_rad at index 47 (exact 48D actor contract).
  cfg.observations["actor"].terms["target_roll_tilt"] = ObservationTermCfg(
    func=lab_posture.target_roll_tilt_obs,
    params={"command_name": "roll_tilt"},
  )
  cfg.observations["critic"].terms["target_roll_tilt"] = ObservationTermCfg(
    func=lab_posture.target_roll_tilt_obs,
    params={"command_name": "roll_tilt"},
  )

  cfg.curriculum = {}
  cfg.episode_length_s = 14.0 if not play else int(1e9)
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.08, 0.08)

  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (6.0, 9.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.25, 0.25),
      "y": (-0.25, 0.25),
      "z": (-0.08, 0.08),
      "roll": (-0.25, 0.25),
      "pitch": (-0.25, 0.25),
      "yaw": (-0.30, 0.30),
    }

  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(72.0)
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": base_crash.name, "force_threshold": 25.0},
  )

  site_names = ("FR", "FL", "RR", "RL")
  cfg.rewards = {
    "side_alive": RewardTermCfg(
      func=lab_posture.euler_alive,
      weight=1.5,
    ),
    "track_side_roll": RewardTermCfg(
      func=lab_posture.track_side_gait_roll,
      weight=7.5,
      params={"command_name": "roll_tilt"},
    ),
    "side_orientation_l2": RewardTermCfg(
      func=lab_posture.side_gait_orientation_l2,
      weight=-2.5,
      params={"command_name": "roll_tilt"},
    ),
    "side_base_height": RewardTermCfg(
      func=lab_posture.side_gait_base_height,
      weight=2.0,
      params={"target_height": 0.30, "sigma": 0.055},
    ),
    "track_linear_velocity": RewardTermCfg(
      func=lab_posture.track_linear_velocity_xy,
      weight=4.0,
      params={"command_name": "twist", "std": 0.35, "z_vel_weight": 0.35},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.track_angular_velocity,
      weight=2.2,
      params={"command_name": "twist", "std": 0.45},
    ),
    "foot_gait": RewardTermCfg(
      func=mdp.feet_gait,
      weight=0.55,
      params={
        "period": 0.6,
        "offset": [0.0, 0.5, 0.5, 0.0],
        "threshold": 0.56,
        "command_threshold": 0.1,
        "command_name": "twist",
        "sensor_name": "feet_ground_contact",
      },
    ),
    "foot_clearance": RewardTermCfg(
      func=mdp.feet_clearance,
      weight=-0.6,
      params={
        "target_height": 0.075,
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.22,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "nonfoot_contact": RewardTermCfg(
      func=lab_posture.nonfoot_contact_penalty,
      weight=-1.5,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 15.0},
    ),
    "body_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty,
      weight=-0.05,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))},
    ),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing,
      weight=-5e-4,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.0e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-8.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.02),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-50.0),
  }
  return cfg


def unitree_as2_side_gait_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_side_gait"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.80,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.004
  cfg.save_interval = 250
  cfg.max_iterations = 1200
  return cfg


# ---------------------------------------------------------------------------
# Dynamic task registration (for standalone launchers without editing __init__.py)
# ---------------------------------------------------------------------------


_REGISTERED = False


def register_lab_posture_tasks() -> None:
  """Register the 3 AS2 Lab posture/gait tasks dynamically in mjlab's task registry."""
  global _REGISTERED
  if _REGISTERED:
    return
  register_mjlab_task(
    task_id="Unitree-AS2-Base-Height",
    env_cfg=unitree_as2_base_height_env_cfg(),
    play_env_cfg=unitree_as2_base_height_env_cfg(play=True),
    rl_cfg=unitree_as2_base_height_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
  register_mjlab_task(
    task_id="Unitree-AS2-Euler-Pose",
    env_cfg=unitree_as2_euler_pose_env_cfg(),
    play_env_cfg=unitree_as2_euler_pose_env_cfg(play=True),
    rl_cfg=unitree_as2_euler_pose_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
  register_mjlab_task(
    task_id="Unitree-AS2-Side-Gait",
    env_cfg=unitree_as2_side_gait_env_cfg(),
    play_env_cfg=unitree_as2_side_gait_env_cfg(play=True),
    rl_cfg=unitree_as2_side_gait_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
  _REGISTERED = True
