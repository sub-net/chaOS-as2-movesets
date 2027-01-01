# SPDX-License-Identifier: LicenseRef-MITNC-1.1
"""Unitree AS2 narrow raised balance-beam environment + RL runner configs (234D, Round 3)."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
  RewardTermCfg,
  SceneEntityCfg,
  TerminationTermCfg,
)
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity import mdp
from src.tasks.velocity.config.as2.env_cfgs import (
  _apply_as2_verified_hardware_and_dr,
  unitree_as2_rough_env_cfg,
)
from src.tasks.velocity.config.as2.rl_cfg import unitree_as2_ppo_runner_cfg
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.mdp import beam_balance as beam_mdp
from src.tasks.velocity.rl import VelocityOnPolicyRunner


def unitree_as2_beam_balance_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 raised narrow balance-beam configuration (234D, Round 3).

  Round 3 fixes the hind-leg bottleneck (#53):
    - 50% direct ON-BEAM spawns (pre-adducted 0.13 m stance inside 0.18 m beams) + 50%
      launch-pad spawns so PPO immediately learns full 4-paw walking/holding on narrow beams.
    - Worst-foot (min over 4 feet) narrow-stance scoring + dedicated strong hind-hip
      adduction guide (weight=4.0) active BEFORE beam entry (x_local >= 0.70 m).
  """
  cfg = unitree_as2_rough_env_cfg(play=play)
  _apply_as2_verified_hardware_and_dr(cfg, action_scale=0.35)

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
  cfg.scene.terrain.terrain_generator = beam_mdp.make_as2_beam_balance_terrain_cfg(
    play=play
  )
  cfg.scene.terrain.max_init_terrain_level = None
  cfg.episode_length_s = 16.0 if not play else int(1e9)

  # Combined pose + joint reset: 50% directly on beam (pre-adducted), 50% on launch pad.
  cfg.events.pop("reset_robot_joints", None)
  cfg.events["reset_base"] = EventTermCfg(
    func=beam_mdp.reset_beam_balance_pose,
    mode="reset",
    params={
      "on_beam_prob": 0.50 if not play else 0.0,
      "stand_height": 0.34,
    },
  )

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.20
  twist_cmd.rel_forward_envs = 0.60
  twist_cmd.resampling_time_range = (2.5, 5.0)
  twist_cmd.ranges.lin_vel_x = (-0.15, 0.70)
  twist_cmd.ranges.lin_vel_y = (-0.20, 0.20)
  twist_cmd.ranges.ang_vel_z = (-0.60, 0.60)

  cfg.curriculum = {}

  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (4.0, 7.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.20, 0.20),
      "y": (-0.35, 0.35),
      "z": (-0.06, 0.06),
      "roll": (-0.20, 0.20),
      "pitch": (-0.15, 0.15),
      "yaw": (-0.25, 0.25),
    }

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation,
      params={"limit_angle": 1.15},
    ),
    "beam_fall": TerminationTermCfg(
      func=beam_mdp.beam_fall_termination,
      params={"min_z": -0.15},
    ),
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": base_crash_cfg.name, "force_threshold": 55.0},
    ),
  }

  site_names = ("FR", "FL", "RR", "RL")
  cfg.rewards = {
    "track_linear_velocity": RewardTermCfg(
      func=beam_mdp.beam_track_linear_velocity,
      weight=8.5,
      params={"command_name": "twist", "std_tight": 0.25, "std_wide": 0.45},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.track_angular_velocity,
      weight=3.2,
      params={"command_name": "twist", "std": 0.28},
    ),
    "beam_forward_progress": RewardTermCfg(
      func=beam_mdp.beam_forward_progress,
      weight=5.2,
      params={"command_name": "twist"},
    ),
    "beam_worst_narrow_stance": RewardTermCfg(
      func=beam_mdp.beam_worst_foot_narrow_stance,
      weight=7.0,
      params={
        "margin": 0.03,
        "command_name": "twist",
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "beam_hind_hip_adduction": RewardTermCfg(
      func=beam_mdp.beam_hind_hip_adduction_guide,
      weight=3.5,
      params={
        "margin": 0.03,
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "beam_front_hip_adduction": RewardTermCfg(
      func=beam_mdp.beam_front_hip_adduction_guide,
      weight=2.0,
    ),
    "beam_flamingo_penalty": RewardTermCfg(
      func=beam_mdp.beam_flamingo_and_stance_penalty,
      weight=-6.0,
      params={
        "max_foot_z": 0.16,
        "command_name": "twist",
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "beam_foot_edge_safety": RewardTermCfg(
      func=beam_mdp.beam_foot_edge_safety_penalty,
      weight=-2.5,
      params={
        "edge_margin": 0.015,
        "drop_z_thresh": -0.04,
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "standstill_calm": RewardTermCfg(
      func=mdp.climb_v2_standstill_calm,
      weight=4.0,
      params={"command_name": "twist", "command_threshold": 0.10},
    ),
    "body_orientation_l2": RewardTermCfg(
      func=beam_mdp.beam_orientation_l2,
      weight=-2.0,
    ),
    "body_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty,
      weight=-0.08,
    ),
    "beam_base_height": RewardTermCfg(
      func=beam_mdp.beam_base_height,
      weight=2.0,
      params={"target_height": 0.32, "sigma": 0.07},
    ),
    "nonfoot_scrape": RewardTermCfg(
      func=mdp.climb_nonfoot_contact_penalty,
      weight=-0.15,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 22.0},
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.10,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.10,
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "dof_torques_l2": RewardTermCfg(
      func=mdp.joint_torques_l2,
      weight=-2.0e-5,
    ),
    "torque_headroom": RewardTermCfg(
      func=mdp.climb_v2_torque_headroom,
      weight=-0.5,
      params={"margin": 0.88},
    ),
    "action_l2": RewardTermCfg(
      func=mdp.climb_v2_action_l2,
      weight=-0.008,
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.012),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-5.0),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing,
      weight=-1.5e-4,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.10,
      },
    ),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-35.0),
  }

  return cfg


def unitree_as2_beam_balance_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 234D narrow balance-beam task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_beam_balance"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.35,
    "std_type": "scalar",
  }
  cfg.algorithm.learning_rate = 3.0e-4
  cfg.algorithm.entropy_coef = 0.003
  cfg.save_interval = 50
  cfg.max_iterations = 700
  return cfg


def register_beam_balance_tasks() -> None:
  """Register Unitree-AS2-Beam-Balance task with mjlab's task registry."""
  register_mjlab_task(
    task_id="Unitree-AS2-Beam-Balance",
    env_cfg=unitree_as2_beam_balance_env_cfg(),
    play_env_cfg=unitree_as2_beam_balance_env_cfg(play=True),
    rl_cfg=unitree_as2_beam_balance_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
