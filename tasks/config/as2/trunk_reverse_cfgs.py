# SPDX-License-Identifier: LicenseRef-MITNC-1.1
"""Unitree AS2 Kia e-Niro tail-first reverse trunk-exit env + RL runner configs (234D, Round 2)."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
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
from src.tasks.velocity.mdp import trunk_reverse as rev_mdp
from src.tasks.velocity.rl import VelocityOnPolicyRunner


def unitree_as2_trunk_reverse_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 Kia e-Niro tail-first reverse trunk-exit configuration (234D, Round 2).

  Round 2 high-sill (62..78 cm) velocity-consistent polish:
    - 35% Mode 0 (tail-first reverse exit) / 35% Mode 1 (head-first forward exit) /
      30% Mode 2 (courtyard reverse backup-to-sill), plus 15% standstill calm hold.
    - Continuous body-frame velocity tracking on courtyard (zero observability conflict
      between landed Mode 0 and backing Mode 2); calm v->0 paid ONLY when cmd == 0.
  """
  cfg = unitree_as2_rough_env_cfg(play=play)
  _apply_as2_verified_hardware_and_dr(cfg, action_scale=0.35)

  cfg.events.pop("base_mass", None)
  cfg.events["base_pseudo_inertia"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "alpha_range": (0.04, 0.17),
    },
  )
  cfg.events["limb_pseudo_inertia"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(".*(hip|thigh|calf).*",)),
      "alpha_range": (0.0, 0.07),
    },
  )

  cfg.episode_length_s = 6.5 if not play else int(1e9)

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

  overhead_contact_cfg = ContactSensorCfg(
    name="overhead_contact",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      pattern=r".*_collision\d*$",
    ),
    secondary=ContactMatch(mode="body", pattern="trunk_overhead"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (overhead_contact_cfg,)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = (
    rev_mdp.make_kia_eniro_trunk_reverse_r2_terrain_cfg(play=play)
  )
  # Uniform high-sill coverage (62, 70, 74, 78 cm) across all 5 slopes immediately!
  cfg.scene.terrain.max_init_terrain_level = None

  cfg.commands["twist"] = rev_mdp.TrunkReverseCommandCfg(
    entity_name="robot",
    resampling_time_range=(3.2, 5.5),
    rel_standing_envs=0.15 if not play else 0.0,
    heading_command=False,
    ranges=rev_mdp.TrunkReverseCommandCfg.Ranges(
      lin_vel_x=(-0.75, 0.75),
      lin_vel_y=(0.0, 0.0),
      ang_vel_z=(-0.30, 0.30),
      heading=None,
    ),
  )

  cfg.events.pop("reset_robot_joints", None)
  cfg.events["reset_base"] = EventTermCfg(
    func=rev_mdp.reset_trunk_reverse,
    mode="reset",
    params={
      "din_range": (0.36, 0.92) if not play else (0.70, 0.70),
      "y_range": (-0.16, 0.16) if not play else (0.0, 0.0),
      "yaw_jitter_rad": 0.24 if not play else 0.0,
      "stand_height": 0.34,
      "crouch_prob": 0.10 if not play else 0.0,
      "p_forward_exit": 0.35 if not play else 0.0,
      "p_backup_to_sill": 0.30 if not play else 0.0,
    },
  )
  cfg.events.pop("push_robot", None)
  cfg.events.pop("randomize_terrain", None)
  cfg.curriculum = {}

  site_names = ("FR", "FL", "RR", "RL")
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "bad_orientation": TerminationTermCfg(
      func=mdp.trunk_exit_bad_orientation,
      params={
        "max_roll_deg": 60.0,
        "max_nose_up_deg": 75.0,
        "max_nose_down_deg": 75.0,
      },
    ),
    "overhead_collision": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": overhead_contact_cfg.name, "force_threshold": 5.0},
    ),
  }

  cfg.rewards = {
    "trunk_reverse_progress": RewardTermCfg(
      func=rev_mdp.trunk_reverse_progress,
      weight=6.0,
      params={"command_name": "twist"},
    ),
    "trunk_reverse_stay_inside": RewardTermCfg(
      func=rev_mdp.trunk_reverse_stay_inside_penalty,
      weight=-2.0,
      params={"command_name": "twist"},
    ),
    "trunk_reverse_vel": RewardTermCfg(
      func=rev_mdp.trunk_reverse_velocity_track,
      weight=8.0,
      params={"command_name": "twist"},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.track_angular_velocity,
      weight=2.0,
      params={"command_name": "twist", "std": 0.30},
    ),
    "trunk_reverse_drop_ctrl": RewardTermCfg(
      func=rev_mdp.trunk_reverse_drop_control,
      weight=6.0,
      params={"command_name": "twist"},
    ),
    "trunk_reverse_courtyard": RewardTermCfg(
      func=rev_mdp.trunk_reverse_feet_on_courtyard,
      weight=16.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
        "command_name": "twist",
      },
    ),
    "standstill_calm": RewardTermCfg(
      func=mdp.climb_v2_standstill_calm,
      weight=5.0,
      params={"command_name": "twist", "command_threshold": 0.10},
    ),
    "overhead_clearance": RewardTermCfg(
      func=rev_mdp.trunk_reverse_overhead_clearance_penalty,
      weight=-30.0,
      params={"head_offset_m": 0.18, "safe_margin_below_roof_m": 0.16},
    ),
    "overhead_contact": RewardTermCfg(
      func=mdp.trunk_overhead_contact_penalty,
      weight=-100.0,
      params={"sensor_name": overhead_contact_cfg.name, "force_threshold": 0.5},
    ),
    "nonfoot_scrape": RewardTermCfg(
      func=mdp.trunk_nonfoot_contact_penalty,
      weight=-0.30,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 25.0},
    ),
    "trunk_centerline_l2": RewardTermCfg(
      func=mdp.trunk_centerline_align,
      weight=-1.2,
    ),
    "heading_align": RewardTermCfg(
      func=rev_mdp.trunk_reverse_heading_align_penalty,
      weight=-2.0,
    ),
    "roll_l2": RewardTermCfg(
      func=mdp.trunk_roll_penalty,
      weight=-2.0,
    ),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing,
      weight=-1.5e-4,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.10,
      },
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.2e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-4.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.012),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-40.0),
  }

  return cfg


def unitree_as2_trunk_reverse_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Unitree AS2 234D tail-first trunk-reverse task."""
  cfg = unitree_as2_ppo_runner_cfg()
  cfg.experiment_name = "as2_trunk_reverse"
  cfg.actor.distribution_cfg = {
    "class_name": "GaussianDistribution",
    "init_std": 0.28,
    "std_type": "scalar",
  }
  cfg.algorithm.learning_rate = 3.0e-4
  cfg.algorithm.entropy_coef = 0.0025
  cfg.save_interval = 50
  cfg.max_iterations = 500
  return cfg


def register_trunk_reverse_tasks() -> None:
  """Register Unitree-AS2-Trunk-Reverse task with mjlab's task registry."""
  register_mjlab_task(
    task_id="Unitree-AS2-Trunk-Reverse",
    env_cfg=unitree_as2_trunk_reverse_env_cfg(),
    play_env_cfg=unitree_as2_trunk_reverse_env_cfg(play=True),
    rl_cfg=unitree_as2_trunk_reverse_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
  )
