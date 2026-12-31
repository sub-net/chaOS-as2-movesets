"""Unitree AS2 Sector 06 Lab acrobatic & leap environment + RL runner configs.

Tasks:
  1. ``Unitree-AS2-Front-Flip`` (47D proprioceptive obs, oneshot_semicircle phase 2.4 s)
  2. ``Unitree-AS2-Gap-Jump`` (234D elevated height_scan obs, command_gated phase 0.6 s)

Both tasks enforce verified AS2 hardware-faithful limits:
  kp = [40, 40, 60], kd = [2.0, 2.0, 3.0], effort_limit = [60, 60, 90] N·m,
  ``as2.xml`` joint ranges, and physics-consistent pseudo-inertia + friction/damping DR
  bridging mjlab AS2 (17.6 kg) to ``unitree_mujoco/unitree_robots/as2/as2.xml`` (20.7 kg).
"""

from __future__ import annotations

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import (
  CurriculumTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.registry import register_mjlab_task

from src.assets.robots import get_as2_robot_cfg
from src.tasks.velocity import mdp
from src.tasks.velocity.config.as2.env_cfgs import (
  unitree_as2_flat_env_cfg,
  unitree_as2_rough_env_cfg,
)
from src.tasks.velocity.config.as2.rl_cfg import unitree_as2_ppo_runner_cfg
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.mdp import lab_acrobatics as lab_mdp
from src.tasks.velocity.rl import VelocityOnPolicyRunner


def _apply_as2_verified_acrobatic_hardware_and_dr(
  cfg: ManagerBasedRlEnvCfg,
  action_scale: float,
) -> None:
  """Verified AS2 hardware gains (kp=40/40/60, kd=2/2/3, 60/60/90 N·m) + pseudo-inertia DR."""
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

  # Physics-consistent pseudo-inertia DR bridges mjlab AS2 (17.6 kg) to
  # unitree_mujoco/unitree_robots/as2/as2.xml (20.7 kg, +34% pitch inertia).
  cfg.events.pop("base_mass", None)
  cfg.events["base_pseudo_inertia"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "alpha_range": (0.04, 0.17),  # e^(2*alpha) in [1.08, 1.40] mass & inertia
    },
  )
  cfg.events["limb_pseudo_inertia"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(".*(hip|thigh|calf).*",)),
      "alpha_range": (0.0, 0.07),  # e^(2*alpha) in [1.00, 1.15] limb mass & inertia
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.5, 2.2),
    },
  )
  cfg.events["joint_damping"] = EventTermCfg(
    mode="startup",
    func=dr.joint_damping,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.1, 0.55),
    },
  )


def unitree_as2_front_flip_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 360-deg forward pitch somersault configuration (47D Flat obs).

  Uses clamped one-shot semicircle phase (period=2.4 s) matching ``as2-backflip-v1``:
    0.00..0.30 s: crouch & wind-up
    0.28..0.60 s: explosive upward launch & +Y forward pitch impulse
    0.30..1.00 s: airborne +360 deg forward somersault with tucked calves
    1.04..3.20 s: 4-paw upright landing & calm settle (strictly flip-gated)
  """
  cfg = unitree_as2_flat_env_cfg(play=play)
  _apply_as2_verified_acrobatic_hardware_and_dr(cfg, action_scale=0.50)

  # Reuse mdp.oneshot_semicircle_phase so VelocityOnPolicyRunner automatically stamps
  # phase_mode="oneshot_semicircle" and phase_period="2.4" in exported ONNX metadata.
  cfg.observations["actor"].terms["phase"].func = mdp.oneshot_semicircle_phase
  cfg.observations["actor"].terms["phase"].params = {"period": 2.4}
  cfg.observations["critic"].terms["phase"].func = mdp.oneshot_semicircle_phase
  cfg.observations["critic"].terms["phase"].params = {"period": 2.4}

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 1.0
  twist_cmd.resampling_time_range = (10.0, 10.0)
  twist_cmd.ranges.lin_vel_x = (0.0, 0.0)
  twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
  twist_cmd.ranges.ang_vel_z = (0.0, 0.0)

  cfg.curriculum = {}
  cfg.episode_length_s = 3.2 if not play else int(1e9)
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.06, 0.06)
  cfg.events["reset_frontflip_tracker"] = EventTermCfg(
    func=lab_mdp.reset_frontflip_tracker,
    mode="reset",
    params={},
  )
  cfg.events.pop("push_robot", None)

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "frontflip_crash": TerminationTermCfg(
      func=lab_mdp.frontflip_bad_roll_or_crash,
      params={
        "sensor_name": "nonfoot_ground_touch",
        "max_roll_deg": 55.0,
        "crash_force_threshold": 40.0,
      },
    ),
  }

  cfg.rewards = {
    "frontflip_crouch": RewardTermCfg(
      func=lab_mdp.frontflip_crouch,
      weight=6.0,
      params={"sensor_name": "feet_ground_contact", "target_z": 0.21},
    ),
    "frontflip_launch": RewardTermCfg(
      func=lab_mdp.frontflip_launch_impulse,
      weight=12.0,
    ),
    "frontflip_air_tuck": RewardTermCfg(
      func=lab_mdp.frontflip_air_tuck,
      weight=5.0,
      params={"sensor_name": "feet_ground_contact", "target_calf_rad": -2.45},
    ),
    "frontflip_air_height": RewardTermCfg(
      func=lab_mdp.frontflip_air_height,
      weight=6.0,
      params={"sensor_name": "feet_ground_contact", "target_peak_z": 0.78},
    ),
    "frontflip_rotation": RewardTermCfg(
      func=lab_mdp.frontflip_rotation_track,
      weight=18.0,
    ),
    "frontflip_landing": RewardTermCfg(
      func=lab_mdp.frontflip_landing_settle,
      weight=24.0,
      params={"sensor_name": "feet_ground_contact", "target_z": 0.33},
    ),
    "frontflip_land_pose": RewardTermCfg(
      func=lab_mdp.frontflip_landing_pose,
      weight=4.5,
    ),
    "frontflip_overrot": RewardTermCfg(
      func=lab_mdp.frontflip_overrotation_penalty,
      weight=-2.5,
    ),
    "frontflip_planar": RewardTermCfg(
      func=mdp.backflip_planar_penalty,
      weight=-1.8,
    ),
    "frontflip_symmetry": RewardTermCfg(
      func=mdp.backflip_lr_symmetry_penalty,
      weight=-0.5,
    ),
    "frontflip_nonfoot_contact": RewardTermCfg(
      func=mdp.backflip_nonfoot_contact_penalty,
      weight=-12.0,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 10.0},
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.0e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-4.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.008),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-40.0),
  }

  return cfg


def unitree_as2_gap_jump_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 recessed-trench gap-jump configuration (234D elevated height_scan).

  Preserves exact 234D actor observation contract matching ``as2-climb-v1`` / ``as2-rough-v2``
  (ElevatedGridPatternCfg(z_offset=1.25), max_distance=5.0, scale=0.20, command_gated phase
  period=0.6 s) and verified AS2 hardware limits (kp=40/40/60, kd=2/2/3, 60/60/90 N·m).
  """
  cfg = unitree_as2_rough_env_cfg(play=play)
  _apply_as2_verified_acrobatic_hardware_and_dr(cfg, action_scale=0.45)

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "base_link"
      sensor.pattern = mdp.ElevatedGridPatternCfg(
        size=(1.6, 1.0),
        resolution=0.1,
        z_offset=1.25,
      )
      sensor.include_geom_groups = (0,)

  base_crash_cfg = ContactSensorCfg(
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
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (base_crash_cfg,)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = lab_mdp.make_as2_gap_jump_terrain_cfg(play=play)
  cfg.scene.terrain.max_init_terrain_level = 1 if not play else 0
  cfg.episode_length_s = 8.0 if not play else int(1e9)

  # Wide X spawn jitter forces height_scan edge timing (covers both standing & running leaps).
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.65, 0.65),
    "y": (-0.70, 0.70),
    "z": (0.0, 0.0),
    "yaw": (-0.22, 0.22),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.08, 0.08)

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.03 if not play else 0.0
  twist_cmd.resampling_time_range = (8.0, 12.0)
  twist_cmd.ranges.lin_vel_x = (0.8, 1.8)
  twist_cmd.ranges.lin_vel_y = (-0.15, 0.15)
  twist_cmd.ranges.ang_vel_z = (-0.25, 0.25)

  if not play:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=lab_mdp.gap_corridor_levels,
        params={},
      ),
    }
  else:
    cfg.curriculum = {}

  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (5.0, 8.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.20, 0.20),
      "y": (-0.20, 0.20),
      "z": (-0.08, 0.08),
      "roll": (-0.20, 0.20),
      "pitch": (-0.20, 0.20),
      "yaw": (-0.25, 0.25),
    }

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation,
      params={"limit_angle": 1.22},  # 70 deg
    ),
    "pit_fall": TerminationTermCfg(
      func=lab_mdp.gap_pit_fall,
      params={"min_z": -0.10},
    ),
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": base_crash_cfg.name, "force_threshold": 55.0},
    ),
  }

  site_names = ("FR", "FL", "RR", "RL")
  cfg.rewards = {
    "track_linear_velocity": RewardTermCfg(
      func=lab_mdp.gap_track_linear_velocity,
      weight=6.0,
      params={"command_name": "twist", "std": 0.45},
    ),
    "gap_forward_progress": RewardTermCfg(
      func=lab_mdp.gap_forward_progress,
      weight=3.5,
      params={"command_name": "twist"},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.track_angular_velocity,
      weight=3.5,
      params={"command_name": "twist", "std": 0.25},
    ),
    "gap_clearance": RewardTermCfg(
      func=lab_mdp.gap_clearance_bonus,
      weight=7.5,
      params={
        "command_name": "twist",
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "gap_foot_dip": RewardTermCfg(
      func=lab_mdp.gap_foot_dip_penalty,
      weight=-10.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "gap_crossed": RewardTermCfg(
      func=lab_mdp.gap_crossed_bonus,
      weight=8.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "body_orientation_l2": RewardTermCfg(
      func=lab_mdp.gap_roll_and_excess_pitch_l2,
      weight=-1.2,
      params={"free_pitch_deg": 26.0},
    ),
    "deck_base_height": RewardTermCfg(
      func=lab_mdp.gap_base_height_on_deck,
      weight=2.0,
      params={"target_height": 0.34, "sigma": 0.08},
    ),
    "nonfoot_scrape": RewardTermCfg(
      func=mdp.climb_nonfoot_contact_penalty,
      weight=-0.20,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 25.0},
    ),
    "pose": RewardTermCfg(
      func=mdp.variable_posture,
      weight=0.18,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "command_name": "twist",
        "std_standing": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.06,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.12,
          r".*(FR|FL|RR|RL)_calf_joint.*": 0.16,
        },
        "std_walking": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.32,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 0.90,
          r".*(FR|FL|RR|RL)_calf_joint.*": 1.05,
        },
        "std_running": {
          r".*(FR|FL|RR|RL)_hip_joint.*": 0.35,
          r".*(FR|FL|RR|RL)_thigh_joint.*": 1.00,
          r".*(FR|FL|RR|RL)_calf_joint.*": 1.15,
        },
        "walking_threshold": 0.05,
        "running_threshold": 1.0,
      },
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.10,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing,
      weight=-1.0e-4,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "stand_still": RewardTermCfg(
      func=mdp.stand_still,
      weight=-1.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.2e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-4.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.010),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-60.0),
  }

  return cfg


def unitree_as2_front_flip_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 47D 360-deg front-flip task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_front_flip"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.85,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.0025
  cfg.save_interval = 250
  cfg.max_iterations = 2400
  return cfg


def unitree_as2_gap_jump_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 234D recessed-trench gap-jump task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_gap_jump"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.75,
    "std_type": "scalar",
  }
  cfg.algorithm.entropy_coef = 0.003
  cfg.save_interval = 250
  cfg.max_iterations = 1400
  return cfg


def register_lab_acrobatics_tasks() -> None:
  """Register both Sector 06 Lab acrobatic tasks with mjlab's task registry."""
  register_mjlab_task(
    task_id="Unitree-AS2-Front-Flip",
    env_cfg=unitree_as2_front_flip_env_cfg(),
    play_env_cfg=unitree_as2_front_flip_env_cfg(play=True),
    rl_cfg=unitree_as2_front_flip_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
  register_mjlab_task(
    task_id="Unitree-AS2-Gap-Jump",
    env_cfg=unitree_as2_gap_jump_env_cfg(),
    play_env_cfg=unitree_as2_gap_jump_env_cfg(play=True),
    rl_cfg=unitree_as2_gap_jump_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
