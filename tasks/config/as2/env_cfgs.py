"""Unitree AS2 velocity environment configurations."""

from dataclasses import replace

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from src.assets.robots import (
  get_as2_robot_cfg,
)
from src.tasks.velocity import mdp
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.velocity_env_cfg import (
  configure_foot_height_sensor,
  make_velocity_env_cfg,
)


def unitree_as2_rough_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  # Let MuJoCo-Warp 3.11 size the contact buffer from the compiled model.
  cfg.sim.nconmax = None

  cfg.scene.entities = {"robot": get_as2_robot_cfg()}

  # Set raycast sensor frame to AS2 base_link.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "base_link"

  foot_names = ("FR", "FL", "RR", "RL")
  site_names = ("FR", "FL", "RR", "RL")
  configure_foot_height_sensor(cfg, site_names)
  geom_names = tuple(f"{name}_foot_collision" for name in foot_names)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  nonfoot_ground_cfg = ContactSensorCfg(
    name="nonfoot_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      # Grab all collision geoms...
      pattern=r".*_collision\d*$",
      # Except for the foot geoms.
      exclude=tuple(geom_names),
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    nonfoot_ground_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  cfg.rewards["pose"].params["std_standing"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.05,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.1,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.15,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }

  cfg.rewards["foot_gait"].params["offset"] = [0.0, 0.5, 0.5, 0.0]
  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names

  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": nonfoot_ground_cfg.name, "force_threshold": 10.0},
  )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_as2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 flat terrain velocity configuration."""
  cfg = unitree_as2_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s
    for s in (cfg.scene.sensors or ())
    if s.name not in ("terrain_scan", "foot_height_scan")
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.observations["critic"].terms["foot_height"].params.pop("sensor_name", None)
  cfg.rewards["foot_clearance"].params.pop("height_sensor_name", None)

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg


def unitree_as2_biped_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 hind-leg bipedal rear-up and walking configuration.

  Preserves the exact 47D Flat actor observation contract and 12D joint action
  contract so exported policy.onnx hot-swaps into any AS2 flat runtime.
  """
  cfg = unitree_as2_flat_env_cfg(play=play)

  front_geoms = ("FL_foot_collision", "FR_foot_collision")
  rear_geoms = ("RL_foot_collision", "RR_foot_collision")

  front_feet_cfg = ContactSensorCfg(
    name="front_feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=front_geoms, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  rear_feet_cfg = ContactSensorCfg(
    name="rear_feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=rear_geoms, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (front_feet_cfg, rear_feet_cfg)

  # Direct velocity commands without heading_w (avoids yaw singularity near vertical pitch).
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.25
  twist_cmd.resampling_time_range = (4.0, 8.0)
  twist_cmd.ranges.lin_vel_x = (-0.3, 0.5)
  twist_cmd.ranges.lin_vel_y = (-0.2, 0.2)
  twist_cmd.ranges.ang_vel_z = (-0.8, 0.8)

  # No quadruped velocity ramp curriculum; keep bipedal command range stable.
  cfg.curriculum = {}

  # Start from standard 4-leg stand with small joint jitter so rear-up generalizes
  # when hot-swapped live from standing / walking policies.
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)

  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (6.0, 9.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.25, 0.25),
      "y": (-0.25, 0.25),
      "z": (-0.10, 0.10),
      "roll": (-0.25, 0.25),
      "pitch": (-0.25, 0.25),
      "yaw": (-0.35, 0.35),
    }

  # Replace 70 deg quadruped tilt termination with bipedal orientation envelope:
  # allows 0 deg (4-leg start) through ~75-90 deg upright up to 105 deg before flip-back.
  cfg.terminations.pop("fell_over", None)
  cfg.terminations["biped_bad_orientation"] = TerminationTermCfg(
    func=mdp.biped_bad_orientation,
    params={
      "max_roll_deg": 45.0,
      "max_backward_past_vertical_deg": 15.0,
      "max_nose_down_deg": 45.0,
    },
  )

  # Replace quadruped rewards with hind-leg rear-up, balance, and bipedal locomotion rewards.
  cfg.rewards = {
    "biped_upright": RewardTermCfg(
      func=mdp.biped_upright_orientation,
      weight=4.0,
      params={"target_pitch_deg": 75.0, "sigma": 0.22},
    ),
    "biped_roll_l2": RewardTermCfg(
      func=mdp.biped_roll_penalty,
      weight=-3.0,
    ),
    "biped_base_height": RewardTermCfg(
      func=mdp.biped_base_height,
      weight=2.5,
      params={"target_height": 0.58, "min_height": 0.30, "sigma": 0.10},
    ),
    "biped_front_feet_height": RewardTermCfg(
      func=mdp.biped_front_feet_height,
      weight=1.5,
      params={
        "target_height": 0.45,
        "min_height": 0.08,
        "asset_cfg": SceneEntityCfg("robot", site_names=("FL", "FR"), preserve_order=True),
      },
    ),
    "biped_front_feet_contact": RewardTermCfg(
      func=mdp.biped_front_feet_contact,
      weight=-2.5,
      params={"sensor_name": front_feet_cfg.name, "grace_s": 0.6},
    ),
    "biped_rear_stance": RewardTermCfg(
      func=mdp.biped_rear_feet_stance,
      weight=1.2,
      params={
        "sensor_name": rear_feet_cfg.name,
        "command_name": "twist",
        "command_threshold": 0.1,
        "grace_s": 0.5,
      },
    ),
    "biped_airborne_penalty": RewardTermCfg(
      func=mdp.biped_both_rear_airborne,
      weight=-2.0,
      params={"sensor_name": rear_feet_cfg.name, "grace_s": 0.4},
    ),
    "track_linear_velocity": RewardTermCfg(
      func=mdp.biped_track_linear_velocity,
      weight=2.5,
      params={"command_name": "twist", "std": 0.35},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.biped_track_angular_velocity,
      weight=1.5,
      params={"command_name": "twist", "std": 0.5},
    ),
    "biped_rear_gait": RewardTermCfg(
      func=mdp.biped_rear_feet_gait,
      weight=0.6,
      params={
        "period": 0.6,
        "offset": [0.0, 0.5],
        "threshold": 0.55,
        "command_threshold": 0.1,
        "command_name": "twist",
        "sensor_name": rear_feet_cfg.name,
      },
    ),
    "biped_front_pose": RewardTermCfg(
      func=mdp.biped_front_leg_pose,
      weight=0.6,
      params={
        "target_pos": (-0.1, 1.0, -2.1, 0.1, 1.0, -2.1),
        "std": 0.40,
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=(
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",
            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",
          ),
          preserve_order=True,
        ),
      },
    ),
    "biped_rear_hip_reg": RewardTermCfg(
      func=mdp.biped_rear_hip_reg,
      weight=-0.3,
      params={
        "target_pos": (-0.08, 0.08),
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=("RL_hip_joint", "RR_hip_joint"),
          preserve_order=True,
        ),
      },
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.25,
      params={
        "sensor_name": rear_feet_cfg.name,
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=("RL", "RR"), preserve_order=True),
      },
    ),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing,
      weight=-5e-4,
      params={
        "sensor_name": rear_feet_cfg.name,
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "body_ang_vel": RewardTermCfg(
      func=mdp.biped_body_ang_vel_penalty,
      weight=-0.05,
      params={"grace_s": 0.8},
    ),
    "angular_momentum": RewardTermCfg(
      func=mdp.angular_momentum_penalty,
      weight=-0.015,
      params={"sensor_name": "robot/root_angmom"},
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.03),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-100.0),
  }

  return cfg


def unitree_as2_rough_fast_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 high-speed rough-terrain sprint configuration (234D height_scan).

  Preserves the exact 234D actor observation contract and 12D action contract of
  ``Unitree-AS2-Rough`` while ramping velocity commands to true AS2 sprint speeds
  (vx in [-1.2, 3.0] m/s, vy in [-0.9, 0.9] m/s, vyaw in [-1.8, 1.8] rad/s).
  """
  cfg = unitree_as2_rough_env_cfg(play=play)

  # Start on moderate terrain rows so high-speed gait stabilizes fast, then climb all rows.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.max_init_terrain_level = 3

  # High-speed sprint command ranges.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.resampling_time_range = (4.0, 8.0)
  twist_cmd.rel_standing_envs = 0.05
  twist_cmd.ranges.lin_vel_x = (-1.2, 3.0)
  twist_cmd.ranges.lin_vel_y = (-0.9, 0.9)
  twist_cmd.ranges.ang_vel_z = (-1.8, 1.8)

  # Fast 3-stage velocity curriculum tailored for 1800-2000 PPO iterations (24 steps/iter).
  if not play:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {
        "step": 0,
        "lin_vel_x": (-0.8, 1.5),
        "lin_vel_y": (-0.6, 0.6),
        "ang_vel_z": (-1.2, 1.2),
      },
      {
        "step": 350 * 24,
        "lin_vel_x": (-1.0, 2.3),
        "lin_vel_y": (-0.8, 0.8),
        "ang_vel_z": (-1.5, 1.5),
      },
      {
        "step": 750 * 24,
        "lin_vel_x": (-1.2, 3.0),
        "lin_vel_y": (-0.9, 0.9),
        "ang_vel_z": (-1.8, 1.8),
      },
    ]

  # Wide-tail sprint velocity tracking (no z-bounce penalty, no vanishing gradient at 3 m/s)
  # and unconstrained gait cadence so AS2 transitions naturally from trot to fast gallop.
  cfg.rewards["track_linear_velocity"] = RewardTermCfg(
    func=mdp.track_linear_velocity_sprint,
    weight=4.0,
    params={"command_name": "twist", "std_tight": 0.50, "std_wide": 1.80},
  )
  cfg.rewards["track_angular_velocity"].weight = 2.0
  cfg.rewards["track_angular_velocity"].params["std"] = 0.75
  cfg.rewards["body_orientation_l2"].weight = -1.0

  cfg.rewards["pose"].weight = 0.25
  cfg.rewards["pose"].params["running_threshold"] = 1.0
  cfg.rewards["pose"].params["std_running"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.85,
    r".*(FR|FL|RR|RL)_calf_joint.*": 1.05,
  }

  # Keep 0.6 s actor phase observation untouched (exact 234D contract) while removing the
  # rigid 0.6 s gait-clock reward that caps sprint cadence below ~1.2 m/s.
  cfg.rewards.pop("foot_gait", None)
  cfg.rewards.pop("foot_clearance", None)
  cfg.rewards["foot_slip"].weight = -0.10
  cfg.rewards["action_rate_l2"].weight = -0.012
  cfg.rewards["soft_landing"].weight = -1e-4
  cfg.rewards["is_terminated"].weight = -50.0
  cfg.terminations["illegal_contact"].params["force_threshold"] = 25.0

  return cfg


def unitree_as2_trunk_jump_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 perception-guided Kia e-Niro open-trunk jump configuration (234D).

  Preserves the exact 234D actor observation contract (47D proprioception + 187D height_scan)
  and 12D joint action contract. Unlocks AS2's full 60/60/90 N·m actuator headroom and
  0.50 rad action scale (automatically embedded in exported ONNX metadata) for explosive
  74.0 cm vertical sill clearance beneath the 142 cm Kia e-Niro roof header.
  """
  cfg = unitree_as2_rough_env_cfg(play=play)

  # Unlock full AS2 hardware actuator envelope (60/60/90 N·m) and knee stroke (96% soft limit)
  # for explosive spring-jump / front-paw vault onto the 74.0 cm Kia e-Niro flush sill.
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
      stiffness=50.0,
      damping=2.5,
      effort_limit=60.0,
      armature=0.026,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*calf_.*",),
      stiffness=75.0,
      damping=3.5,
      effort_limit=90.0,
      armature=0.038,
    ),
  )
  robot_cfg.articulation.soft_joint_pos_limit_factor = 0.96
  cfg.scene.entities = {"robot": robot_cfg}

  # 0.50 rad action scale unlocks full crouch-to-extension stroke within Gaussian policy range
  # and is written directly to ONNX metadata (action_scale=0.50) for exact sim-to-sim parity.
  cfg.actions["joint_pos"].scale = 0.50

  # 6.0 s episode gives ample time for approach + jump + settle while nearly doubling
  # takeoffs and curriculum promotions per PPO iteration compared to 10.0 s.
  cfg.episode_length_s = 6.0 if not play else int(1e9)

  # Configure elevated 187D height_scan (group 0 only: ground, bumper, sill, floor, walls).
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

  # Dedicated contact sensor for overhead roof header (142 cm) + tailgate latch (158 cm).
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

  # Swap terrain to Kia e-Niro 8-rung sill-height curriculum (0.28 -> 0.78 m, 5 slopes +-5.0 deg).
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = mdp.make_kia_eniro_trunk_terrain_cfg(play=play)
  cfg.scene.terrain.max_init_terrain_level = 3 if not play else 0

  # Forward command drives approach + jump into trunk; zero command stands still.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.resampling_time_range = (12.0, 12.0)
  twist_cmd.rel_standing_envs = 0.05 if not play else 0.0
  twist_cmd.ranges.lin_vel_x = (0.8, 1.2)
  twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
  twist_cmd.ranges.ang_vel_z = (0.0, 0.0)

  # Spawn cleanly on sloped approach ground 0.65..2.00 m behind the Kia e-Niro bumper.
  cfg.events["reset_base"] = EventTermCfg(
    func=mdp.reset_trunk_approach,
    mode="reset",
    params={
      "dist_behind_range": (0.65, 2.00) if not play else (1.40, 1.40),
      "y_range": (-0.15, 0.15) if not play else (0.0, 0.0),
      "yaw_range": (-0.18, 0.18) if not play else (0.0, 0.0),
      "stand_height": 0.34,
    },
  )
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.08, 0.08)
  # Sim-to-sim / sim-to-real DR: bridge mjlab AS2 (17.6 kg, 0 friction) to unitree_mujoco AS2
  # (20.7 kg, 1.0/2.0 joint frictionloss, 0.2/0.5 damping) and real hardware payload variance.
  cfg.events["base_mass"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "operation": "add",
      "ranges": (0.0, 3.5),
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.0, 2.0),
    },
  )
  cfg.events["joint_damping"] = EventTermCfg(
    mode="startup",
    func=dr.joint_damping,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.0, 0.5),
    },
  )
  cfg.events.pop("push_robot", None)
  cfg.events.pop("randomize_terrain", None)

  # Strict 4/4-foot sill-height curriculum: advance only on clean 4/4 entry with 0 roof hits.
  site_names = ("FR", "FL", "RR", "RL")
  if not play:
    cfg.curriculum = {
      "trunk_levels": CurriculumTermCfg(
        func=mdp.trunk_jump_levels,
        params={
          "overhead_sensor_name": overhead_contact_cfg.name,
          "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
        },
      ),
    }
  else:
    cfg.curriculum = {}

  # Terminations: allow high-pitch takeoff (+88 deg nose-up) and transient shin/bumper touch
  # during 74 cm vault; strictly terminate roof-header / latch hits (>= 5 N) and flip-overs.
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "bad_orientation": TerminationTermCfg(
      func=mdp.trunk_bad_orientation,
      params={
        "max_roll_deg": 65.0,
        "max_nose_up_deg": 88.0,
        "max_nose_down_deg": 75.0,
      },
    ),
    "overhead_collision": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": overhead_contact_cfg.name, "force_threshold": 5.0},
    ),
  }

  # Dense 5-stage vault/jump reward suite: approach -> front-paw catch -> base lift ->
  # hind-paw vault -> 4/4 feet upright settled inside trunk, with strict roof clearance.
  cfg.rewards = {
    "trunk_progress": RewardTermCfg(
      func=mdp.trunk_approach_progress,
      weight=4.0,
      params={"target_din": 0.80, "sigma": 0.55, "command_name": "twist"},
    ),
    "trunk_fwd_vel": RewardTermCfg(
      func=mdp.trunk_forward_vel,
      weight=2.0,
      params={"target_din": 0.70, "max_vel": 2.4, "command_name": "twist"},
    ),
    "trunk_centerline_l2": RewardTermCfg(
      func=mdp.trunk_centerline_align,
      weight=-1.5,
    ),
    "trunk_front_paws": RewardTermCfg(
      func=mdp.trunk_front_paws_reach,
      weight=6.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
        "command_name": "twist",
      },
    ),
    "trunk_jump_lift": RewardTermCfg(
      func=mdp.trunk_jump_lift,
      weight=5.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
        "command_name": "twist",
      },
    ),
    "trunk_hind_paws": RewardTermCfg(
      func=mdp.trunk_hind_paws_clear,
      weight=7.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
        "command_name": "twist",
      },
    ),
    "trunk_feet_on_floor": RewardTermCfg(
      func=mdp.trunk_feet_on_floor,
      weight=10.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
        "command_name": "twist",
      },
    ),
    "trunk_settled": RewardTermCfg(
      func=mdp.trunk_settled_in_cavity,
      weight=18.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "overhead_clearance": RewardTermCfg(
      func=mdp.trunk_overhead_clearance_penalty,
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
      weight=-0.08,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 25.0},
    ),
    "heading_align": RewardTermCfg(
      func=mdp.trunk_heading_align_penalty,
      weight=-1.0,
    ),
    "roll_l2": RewardTermCfg(
      func=mdp.trunk_roll_penalty,
      weight=-1.5,
    ),
    "stand_still": RewardTermCfg(
      func=mdp.stand_still,
      weight=-1.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
      },
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.0e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-4.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.012),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-40.0),
  }

  return cfg


def _apply_as2_sport_hardware_and_dr(cfg: ManagerBasedRlEnvCfg) -> None:
  """Configure full 60/60/90 N·m AS2 actuators (action_scale=0.50) and sim-to-sim DR.

  Matches ``as2-trunk-jump-v2`` actuator limits and bridges mjlab AS2 (17.6 kg,
  zero joint friction/damping) to ``unitree_mujoco/unitree_robots/as2/as2.xml``
  (20.7 kg, 1.0/2.0 frictionloss, 0.2/0.5 damping).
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
      stiffness=50.0,
      damping=2.5,
      effort_limit=60.0,
      armature=0.026,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*calf_.*",),
      stiffness=75.0,
      damping=3.5,
      effort_limit=90.0,
      armature=0.038,
    ),
  )
  robot_cfg.articulation.soft_joint_pos_limit_factor = 0.96
  cfg.scene.entities = {"robot": robot_cfg}
  cfg.actions["joint_pos"].scale = 0.50

  cfg.events["base_mass"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "operation": "add",
      "ranges": (0.0, 3.5),
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.0, 2.0),
    },
  )
  cfg.events["joint_damping"] = EventTermCfg(
    mode="startup",
    func=dr.joint_damping,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.0, 0.5),
    },
  )


def unitree_as2_handstand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 front-leg handstand & walking configuration (47D Flat obs).

  Exact front-leg mirror of ``Unitree-AS2-Biped``: pitches nose-DOWN (~72 deg),
  lifts hind legs (RL, RR) cleanly into the air (0 hind contact), and balances
  or walks/turns on front legs (FL, FR).
  """
  cfg = unitree_as2_flat_env_cfg(play=play)
  _apply_as2_sport_hardware_and_dr(cfg)

  front_geoms = ("FL_foot_collision", "FR_foot_collision")
  rear_geoms = ("RL_foot_collision", "RR_foot_collision")

  front_feet_cfg = ContactSensorCfg(
    name="front_feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=front_geoms, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  rear_feet_cfg = ContactSensorCfg(
    name="rear_feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=rear_geoms, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (front_feet_cfg, rear_feet_cfg)

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.30
  twist_cmd.resampling_time_range = (4.0, 8.0)
  twist_cmd.ranges.lin_vel_x = (-0.3, 0.4)
  twist_cmd.ranges.lin_vel_y = (-0.2, 0.2)
  twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

  cfg.curriculum = {}
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)

  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (6.0, 9.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.20, 0.20),
      "y": (-0.20, 0.20),
      "z": (-0.10, 0.10),
      "roll": (-0.20, 0.20),
      "pitch": (-0.20, 0.20),
      "yaw": (-0.30, 0.30),
    }

  cfg.terminations.pop("fell_over", None)
  cfg.terminations["handstand_bad_orientation"] = TerminationTermCfg(
    func=mdp.handstand_bad_orientation,
    params={
      "max_roll_deg": 45.0,
      "max_forward_past_vertical_deg": 18.0,
      "max_nose_up_deg": 45.0,
    },
  )

  cfg.rewards = {
    "handstand_upright": RewardTermCfg(
      func=mdp.handstand_upright_orientation,
      weight=4.5,
      params={"target_pitch_deg": 72.0, "sigma": 0.22},
    ),
    "handstand_roll_l2": RewardTermCfg(
      func=mdp.biped_roll_penalty,
      weight=-3.0,
    ),
    "handstand_base_height": RewardTermCfg(
      func=mdp.handstand_base_height,
      weight=2.5,
      params={"target_height": 0.56, "min_height": 0.30, "sigma": 0.10},
    ),
    "handstand_rear_feet_height": RewardTermCfg(
      func=mdp.handstand_rear_feet_height,
      weight=1.8,
      params={
        "target_height": 0.55,
        "min_height": 0.08,
        "asset_cfg": SceneEntityCfg("robot", site_names=("RL", "RR"), preserve_order=True),
      },
    ),
    "handstand_rear_feet_contact": RewardTermCfg(
      func=mdp.handstand_rear_feet_contact,
      weight=-2.8,
      params={"sensor_name": rear_feet_cfg.name, "grace_s": 0.65},
    ),
    "handstand_front_stance": RewardTermCfg(
      func=mdp.handstand_front_feet_stance,
      weight=1.5,
      params={
        "sensor_name": front_feet_cfg.name,
        "command_name": "twist",
        "command_threshold": 0.1,
        "grace_s": 0.5,
      },
    ),
    "handstand_airborne_penalty": RewardTermCfg(
      func=mdp.handstand_both_front_airborne,
      weight=-2.2,
      params={"sensor_name": front_feet_cfg.name, "grace_s": 0.45},
    ),
    "track_linear_velocity": RewardTermCfg(
      func=mdp.handstand_track_linear_velocity,
      weight=2.5,
      params={"command_name": "twist", "std": 0.35},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.handstand_track_angular_velocity,
      weight=1.5,
      params={"command_name": "twist", "std": 0.5},
    ),
    "handstand_front_gait": RewardTermCfg(
      func=mdp.handstand_front_feet_gait,
      weight=0.6,
      params={
        "period": 0.6,
        "offset": [0.0, 0.5],
        "threshold": 0.55,
        "command_threshold": 0.1,
        "command_name": "twist",
        "sensor_name": front_feet_cfg.name,
      },
    ),
    "handstand_rear_pose": RewardTermCfg(
      func=mdp.handstand_rear_leg_pose,
      weight=0.5,
      params={
        "target_pos": (-0.1, 0.9, -1.6, 0.1, 0.9, -1.6),
        "std": 0.50,
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=(
            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",
            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
          ),
          preserve_order=True,
        ),
      },
    ),
    "handstand_front_hip_reg": RewardTermCfg(
      func=mdp.biped_rear_hip_reg,
      weight=-0.3,
      params={
        "target_pos": (-0.08, 0.08),
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=("FL_hip_joint", "FR_hip_joint"),
          preserve_order=True,
        ),
      },
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.25,
      params={
        "sensor_name": front_feet_cfg.name,
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=("FL", "FR"), preserve_order=True),
      },
    ),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing,
      weight=-5e-4,
      params={
        "sensor_name": front_feet_cfg.name,
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "body_ang_vel": RewardTermCfg(
      func=mdp.biped_body_ang_vel_penalty,
      weight=-0.05,
      params={"grace_s": 0.8},
    ),
    "angular_momentum": RewardTermCfg(
      func=mdp.angular_momentum_penalty,
      weight=-0.015,
      params={"sensor_name": "robot/root_angmom"},
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.0e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-6.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.02),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-100.0),
  }

  return cfg


def unitree_as2_sit_wave_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 sit-back & front-right paw wave configuration (47D Flat obs).

  Sits back on hind legs (RL/RR) + front-left tripod (FL), pitches nose up ~40 deg,
  and raises/waves FR_foot cleanly above 0.45 m AGL locked to continuous 0.6 s phase.
  """
  cfg = unitree_as2_flat_env_cfg(play=play)
  _apply_as2_sport_hardware_and_dr(cfg)

  # Keep 2D phase always ticking at 0.6 s so sit-wave oscillates even with cmd == 0.
  cfg.observations["actor"].terms["phase"].func = mdp.continuous_phase
  cfg.observations["actor"].terms["phase"].params = {"period": 0.6}
  cfg.observations["critic"].terms["phase"].func = mdp.continuous_phase
  cfg.observations["critic"].terms["phase"].params = {"period": 0.6}

  rear_feet_cfg = ContactSensorCfg(
    name="rear_feet_ground_contact",
    primary=ContactMatch(
      mode="geom", pattern=("RL_foot_collision", "RR_foot_collision"), entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  fl_foot_cfg = ContactSensorCfg(
    name="fl_foot_ground_contact",
    primary=ContactMatch(mode="geom", pattern=("FL_foot_collision",), entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  fr_foot_cfg = ContactSensorCfg(
    name="fr_foot_ground_contact",
    primary=ContactMatch(mode="geom", pattern=("FR_foot_collision",), entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    rear_feet_cfg,
    fl_foot_cfg,
    fr_foot_cfg,
  )

  # Sample mostly zero commands plus small non-zero commands so policy waves regardless.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.60
  twist_cmd.resampling_time_range = (5.0, 10.0)
  twist_cmd.ranges.lin_vel_x = (-0.2, 0.2)
  twist_cmd.ranges.lin_vel_y = (-0.2, 0.2)
  twist_cmd.ranges.ang_vel_z = (-0.2, 0.2)

  cfg.curriculum = {}
  cfg.episode_length_s = 12.0 if not play else int(1e9)
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.06, 0.06)

  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (5.0, 8.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.15, 0.15),
      "y": (-0.15, 0.15),
      "z": (-0.05, 0.05),
      "roll": (-0.15, 0.15),
      "pitch": (-0.15, 0.15),
      "yaw": (-0.20, 0.20),
    }

  cfg.terminations.pop("fell_over", None)
  cfg.terminations["sit_wave_bad_orientation"] = TerminationTermCfg(
    func=mdp.sit_wave_bad_orientation,
    params={
      "max_roll_deg": 40.0,
      "max_nose_up_deg": 80.0,
      "max_nose_down_deg": 30.0,
    },
  )

  cfg.rewards = {
    "sit_orientation": RewardTermCfg(
      func=mdp.sit_wave_orientation,
      weight=4.0,
      params={"target_pitch_deg": 40.0, "sigma": 0.20},
    ),
    "sit_roll_l2": RewardTermCfg(
      func=mdp.biped_roll_penalty,
      weight=-3.5,
    ),
    "sit_tripod_stance": RewardTermCfg(
      func=mdp.sit_wave_support_stance,
      weight=3.0,
      params={
        "rear_sensor_name": rear_feet_cfg.name,
        "fl_sensor_name": fl_foot_cfg.name,
        "grace_s": 0.3,
      },
    ),
    "sit_fr_contact_penalty": RewardTermCfg(
      func=mdp.sit_wave_fr_contact_penalty,
      weight=-3.0,
      params={"fr_sensor_name": fr_foot_cfg.name, "grace_s": 0.4},
    ),
    "wave_paw_height": RewardTermCfg(
      func=mdp.sit_wave_paw_height,
      weight=4.0,
      params={
        "target_height": 0.62,
        "min_height": 0.15,
        "sigma": 0.12,
        "asset_cfg": SceneEntityCfg("robot", site_names=("FR",), preserve_order=True),
      },
    ),
    "wave_paw_oscillation": RewardTermCfg(
      func=mdp.sit_wave_paw_oscillation,
      weight=5.0,
      params={
        "period": 0.6,
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=("FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"),
          preserve_order=True,
        ),
        "fr_site_cfg": SceneEntityCfg("robot", site_names=("FR",), preserve_order=True),
      },
    ),
    "sit_base_stability": RewardTermCfg(
      func=mdp.sit_wave_base_stability,
      weight=-1.5,
    ),
    "sit_support_hip_reg": RewardTermCfg(
      func=mdp.biped_rear_hip_reg,
      weight=-0.35,
      params={
        "target_pos": (-0.10, 0.10, -0.10),
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=("RL_hip_joint", "RR_hip_joint", "FL_hip_joint"),
          preserve_order=True,
        ),
      },
    ),
    "body_ang_vel": RewardTermCfg(
      func=mdp.biped_body_ang_vel_penalty,
      weight=-0.06,
      params={"grace_s": 0.6},
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-5.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.015),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-100.0),
  }

  return cfg


def unitree_as2_backflip_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 360-deg backflip configuration (47D Flat obs).

  Uses clamped one-shot semicircle phase (period=2.4 s) to sequence:
    0.00..0.35 s: crouch & wind-up
    0.35..0.58 s: explosive upward launch & backward pitch impulse (60/60/90 N·m)
    0.36..1.06 s: airborne 360 deg backward somersault
    1.10..3.20 s: 4-paw upright landing & calm settle (strictly flip-gated)
  """
  cfg = unitree_as2_flat_env_cfg(play=play)
  _apply_as2_sport_hardware_and_dr(cfg)

  # Clamped semicircle phase over 2.4 s distinguishes launch (0,+1) from settle (0,-1).
  cfg.observations["actor"].terms["phase"].func = mdp.oneshot_semicircle_phase
  cfg.observations["actor"].terms["phase"].params = {"period": 2.4}
  cfg.observations["critic"].terms["phase"].func = mdp.oneshot_semicircle_phase
  cfg.observations["critic"].terms["phase"].params = {"period": 2.4}

  # Zero velocity command (stand-in-place acrobatic flip triggered on policy activation).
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
  # Replace point-mass DR with physics-consistent pseudo-inertia DR so training
  # matches unitree_mujoco/unitree_robots/as2/as2.xml's +27% mass AND +34% pitch inertia.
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
  cfg.events["joint_friction"].params["ranges"] = (0.5, 2.2)
  cfg.events["joint_damping"].params["ranges"] = (0.1, 0.55)
  cfg.events["reset_backflip_tracker"] = EventTermCfg(
    func=mdp.reset_backflip_tracker,
    mode="reset",
    params={},
  )
  cfg.events.pop("push_robot", None)

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "backflip_crash": TerminationTermCfg(
      func=mdp.backflip_bad_roll_or_crash,
      params={
        "sensor_name": "nonfoot_ground_touch",
        "max_roll_deg": 55.0,
        "crash_force_threshold": 40.0,
      },
    ),
  }

  cfg.rewards = {
    "backflip_crouch": RewardTermCfg(
      func=mdp.backflip_crouch,
      weight=6.0,
      params={"sensor_name": "feet_ground_contact", "target_z": 0.21},
    ),
    "backflip_launch": RewardTermCfg(
      func=mdp.backflip_launch_impulse,
      weight=12.0,
    ),
    "backflip_air_tuck": RewardTermCfg(
      func=mdp.backflip_air_tuck,
      weight=5.0,
      params={"sensor_name": "feet_ground_contact", "target_calf_rad": -2.45},
    ),
    "backflip_air_height": RewardTermCfg(
      func=mdp.backflip_air_height,
      weight=6.0,
      params={"sensor_name": "feet_ground_contact", "target_peak_z": 0.78},
    ),
    "backflip_rotation": RewardTermCfg(
      func=mdp.backflip_rotation_track,
      weight=18.0,
    ),
    "backflip_landing": RewardTermCfg(
      func=mdp.backflip_landing_settle,
      weight=24.0,
      params={"sensor_name": "feet_ground_contact", "target_z": 0.33},
    ),
    "backflip_land_pose": RewardTermCfg(
      func=mdp.backflip_landing_pose,
      weight=4.5,
    ),
    "backflip_overrot": RewardTermCfg(
      func=mdp.backflip_overrotation_penalty,
      weight=-2.5,
    ),
    "backflip_planar": RewardTermCfg(
      func=mdp.backflip_planar_penalty,
      weight=-1.8,
    ),
    "backflip_symmetry": RewardTermCfg(
      func=mdp.backflip_lr_symmetry_penalty,
      weight=-0.5,
    ),
    "backflip_nonfoot_contact": RewardTermCfg(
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


def unitree_as2_lie_down_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 smooth lie-down / transport crouch-pack configuration (47D Flat obs).

  Folds all 4 legs into a low-profile transport crouch (base_z ~ 0.155 m, total height
  ~ 0.27 m, 4/4 feet planted, 0 falls) that stays rock-steady inside the Kia e-Niro trunk
  even on +-6 deg parked courtyard slopes and cleanly stands back up on policy switch.
  """
  cfg = unitree_as2_flat_env_cfg(play=play)
  _apply_as2_sport_hardware_and_dr(cfg)

  # Zero velocity command (transport crouch-pack holds still regardless of command).
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.80
  twist_cmd.resampling_time_range = (8.0, 8.0)
  twist_cmd.ranges.lin_vel_x = (-0.2, 0.2)
  twist_cmd.ranges.lin_vel_y = (-0.2, 0.2)
  twist_cmd.ranges.ang_vel_z = (-0.2, 0.2)

  cfg.curriculum = {}
  cfg.episode_length_s = 6.0 if not play else int(1e9)
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.12, 0.12)
  # Small random initial roll/pitch (~+-6 deg) so lie-down stays rock-steady on sloped car decks.
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "yaw": (-3.14, 3.14),
    "roll": (-0.10, 0.10),
    "pitch": (-0.10, 0.10),
  }
  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (3.5, 5.5)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.12, 0.12),
      "y": (-0.12, 0.12),
      "z": (-0.04, 0.04),
      "roll": (-0.12, 0.12),
      "pitch": (-0.12, 0.12),
      "yaw": (-0.15, 0.15),
    }

  # Allow deep crouch without false illegal_contact resets; terminate only on rollover.
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation,
      params={"limit_angle": 0.96},  # ~55 deg
    ),
  }

  cfg.rewards = {
    "lie_down_height": RewardTermCfg(
      func=mdp.lie_down_height,
      weight=8.0,
      params={"target_height": 0.155, "sigma": 0.045},
    ),
    "lie_down_pose": RewardTermCfg(
      func=mdp.lie_down_pose,
      weight=6.0,
      params={"target_pos": mdp.LIE_DOWN_TARGET_Q, "std": 0.35},
    ),
    "lie_down_feet": RewardTermCfg(
      func=mdp.lie_down_feet_stance,
      weight=3.0,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "lie_down_upright": RewardTermCfg(
      func=mdp.lie_down_upright,
      weight=3.0,
      params={"sigma": 0.16},
    ),
    "lie_down_calm": RewardTermCfg(
      func=mdp.lie_down_calm,
      weight=4.5,
      params={"crouch_threshold_z": 0.21},
    ),
    "lie_down_soft_descent": RewardTermCfg(
      func=mdp.lie_down_soft_descent,
      weight=-2.0,
      params={"max_descent_speed": 0.35},
    ),
    "nonfoot_scrape": RewardTermCfg(
      func=mdp.trunk_nonfoot_contact_penalty,
      weight=-3.0,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 20.0},
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-6.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.02),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-80.0),
  }

  return cfg


def unitree_as2_trunk_exit_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 Kia e-Niro open-trunk jump-out configuration (234D elevated height_scan).

  Spawns inside the 74.0 cm Kia e-Niro trunk (d_in in [0.28, 0.92] m, facing outward
  yaw = pi +- 0.25 rad, 25% from folded crouch / 75% standing) under the 142 cm roof header
  and 158 cm tailgate latch. Walks to the sill, ducks cleanly beneath overhead obstacles,
  drops 74 cm onto +-6 deg sloped courtyard ground, absorbs impact cleanly, and settles
  upright on 4/4 feet with 0 roof hits and 0 falls.
  """
  cfg = unitree_as2_rough_env_cfg(play=play)
  _apply_as2_sport_hardware_and_dr(cfg)

  cfg.episode_length_s = 6.0 if not play else int(1e9)

  # Exact same 234D elevated height_scan contract as Unitree-AS2-Trunk-Jump.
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
  cfg.scene.terrain.terrain_generator = mdp.make_kia_eniro_trunk_exit_terrain_cfg(
    play=play
  )
  cfg.scene.terrain.max_init_terrain_level = 1 if not play else 0

  # Positive body-X command drives AS2 outward through the open tailgate onto courtyard.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.resampling_time_range = (12.0, 12.0)
  twist_cmd.rel_standing_envs = 0.05 if not play else 0.0
  twist_cmd.ranges.lin_vel_x = (0.8, 1.2)
  twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
  twist_cmd.ranges.ang_vel_z = (0.0, 0.0)

  # Spawn inside trunk facing outward; reset_trunk_exit initializes both base pose and joints.
  cfg.events.pop("reset_robot_joints", None)
  cfg.events["reset_base"] = EventTermCfg(
    func=mdp.reset_trunk_exit,
    mode="reset",
    params={
      "din_range": (0.28, 0.92) if not play else (0.68, 0.68),
      "y_range": (-0.16, 0.16) if not play else (0.0, 0.0),
      "yaw_jitter_rad": 0.25 if not play else 0.0,
      "stand_height": 0.34,
      "crouch_prob": 0.25 if not play else 0.0,
    },
  )
  cfg.events.pop("push_robot", None)
  cfg.events.pop("randomize_terrain", None)

  site_names = ("FR", "FL", "RR", "RL")
  if not play:
    cfg.curriculum = {
      "trunk_exit_levels": CurriculumTermCfg(
        func=mdp.trunk_exit_levels,
        params={
          "overhead_sensor_name": overhead_contact_cfg.name,
          "asset_cfg": SceneEntityCfg(
            "robot", site_names=site_names, preserve_order=True
          ),
        },
      ),
    }
  else:
    cfg.curriculum = {}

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
    "trunk_exit_progress": RewardTermCfg(
      func=mdp.trunk_exit_progress,
      weight=6.0,
      params={"target_din": -1.25, "sigma": 0.70, "command_name": "twist"},
    ),
    "trunk_exit_stay_inside": RewardTermCfg(
      func=mdp.trunk_exit_stay_inside_penalty,
      weight=-1.5,
      params={"command_name": "twist"},
    ),
    "trunk_exit_vel": RewardTermCfg(
      func=mdp.trunk_exit_outward_vel,
      weight=4.5,
      params={"stop_din": -1.05, "max_vel": 2.2, "command_name": "twist"},
    ),
    "trunk_exit_drop_ctrl": RewardTermCfg(
      func=mdp.trunk_exit_drop_control,
      weight=5.0,
      params={"command_name": "twist"},
    ),
    "trunk_exit_feet_landed": RewardTermCfg(
      func=mdp.trunk_exit_feet_on_courtyard,
      weight=10.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
        "command_name": "twist",
      },
    ),
    "trunk_exit_settled": RewardTermCfg(
      func=mdp.trunk_exit_landed_settled,
      weight=20.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      },
    ),
    "overhead_clearance": RewardTermCfg(
      func=mdp.trunk_exit_overhead_clearance_penalty,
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
      weight=-0.35,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 25.0},
    ),
    "trunk_centerline_l2": RewardTermCfg(
      func=mdp.trunk_centerline_align,
      weight=-1.2,
    ),
    "heading_align": RewardTermCfg(
      func=mdp.trunk_exit_heading_align_penalty,
      weight=-1.2,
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
        "command_threshold": 0.1,
      },
    ),
    "stand_still": RewardTermCfg(
      func=mdp.stand_still,
      weight=-1.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
      },
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.2e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-4.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.012),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-40.0),
  }

  return cfg


def unitree_as2_trunk_jump_courtyard_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Courtyard-slope warm-start fine-tune of ``Unitree-AS2-Trunk-Jump`` (234D).

  Preserves exact actor/critic observation dims and 12D action contract so
  ``as2-trunk-jump-v2/model_2000.pt`` loads directly, while focusing terrain columns
  on sloped courtyard approach (+3.90 deg uphill pitch, +3.20 deg roll)
  across full 74 cm+ sills (0.62, 0.70, 0.74, 0.78 m) and approach distances 0.65..1.90 m.
  """
  cfg = unitree_as2_trunk_jump_env_cfg(play=play)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = mdp.make_kia_eniro_trunk_courtyard_terrain_cfg(
    play=play
  )
  # Start near full Kia e-Niro sill height (row 2 = 0.74 m) when warm-starting from v2.
  cfg.scene.terrain.max_init_terrain_level = 3 if not play else 0
  cfg.events["reset_base"].params["dist_behind_range"] = (
    (0.65, 1.90) if not play else (1.20, 1.20)
  )
  return cfg


def _apply_as2_verified_hardware_and_dr(
  cfg: ManagerBasedRlEnvCfg,
  action_scale: float = 0.25,
) -> None:
  """Configure verified AS2 limits (60/60/90 N·m, kp=40/40/60, kd=2/2/3) + sim-to-sim DR.

  Matches ``as2-core`` ``GainProfile::MjlabRl`` + ``TorqueProfile::Hardware`` and bridges
  mjlab AS2 (17.6 kg, zero joint friction/damping) to ``unitree_mujoco`` AS2 (20.7 kg,
  1.0/2.0 frictionloss, 0.2/0.5 damping).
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
      "ranges": (0.0, 3.5),
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.0, 2.0),
    },
  )
  cfg.events["joint_damping"] = EventTermCfg(
    mode="startup",
    func=dr.joint_damping,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_joint",)),
      "operation": "abs",
      "ranges": (0.0, 0.5),
    },
  )


def unitree_as2_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 self-righting recovery configuration (47D proprioceptive obs).

  Recovers from upside-down (roll ~180 deg), left/right side-fall (roll +-90 deg),
  and pitched-over states on flat and sloped (+-12 deg, trained up to 14 deg) ground
  back to stable standing (z_agl >= 0.31 m, g_z <= -0.90) with verified AS2 limits
  ([60, 60, 90] N·m, kp=40/40/60, kd=2.0/2.0/3.0, action_scale=0.50).
  """
  cfg = unitree_as2_flat_env_cfg(play=play)
  _apply_as2_verified_hardware_and_dr(cfg, action_scale=0.50)

  # Flat + sloped planar patches (0, 6, 10, 12, 14 deg) while keeping 47D proprioceptive obs.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = mdp.make_as2_recovery_terrain_cfg(play=play)
  cfg.scene.terrain.max_init_terrain_level = 0
  cfg.sim.njmax = 400
  cfg.sim.mujoco.ccd_iterations = 100
  cfg.sim.contact_sensor_maxmatch = 128

  # Stand-in-place zero velocity command (47D contract: phase = [0, 0] via command_gated).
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
  cfg.episode_length_s = 5.0 if not play else int(1e9)

  # Combined fallen-pose + joint-config reset on flat and sloped patches.
  cfg.events.pop("reset_robot_joints", None)
  cfg.events.pop("randomize_terrain", None)
  cfg.events["reset_base"] = EventTermCfg(
    func=mdp.reset_recovery_pose,
    mode="reset",
    params={},
  )
  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (3.4, 4.4)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.20, 0.20),
      "y": (-0.20, 0.20),
      "z": (-0.05, 0.05),
      "roll": (-0.25, 0.25),
      "pitch": (-0.25, 0.25),
      "yaw": (-0.25, 0.25),
    }

  # Never terminate on orientation or nonfoot contact during self-righting!
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
  }

  cfg.rewards = {
    "recovery_upright": RewardTermCfg(
      func=mdp.recovery_upright,
      weight=8.5,
    ),
    "recovery_height": RewardTermCfg(
      func=mdp.recovery_height,
      weight=7.0,
      params={"target_height": 0.34, "min_height": 0.14, "sigma": 0.065},
    ),
    "recovery_feet_stance": RewardTermCfg(
      func=mdp.recovery_feet_stance,
      weight=3.5,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "recovery_nonfoot": RewardTermCfg(
      func=mdp.recovery_nonfoot_contact_penalty,
      weight=-1.2,
      params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 12.0},
    ),
    "recovery_stand_pose": RewardTermCfg(
      func=mdp.recovery_stand_pose,
      weight=4.5,
      params={"std": 0.45},
    ),
    "recovery_calm": RewardTermCfg(
      func=mdp.recovery_calm,
      weight=4.0,
    ),
    "joint_vel_l2": RewardTermCfg(
      func=mdp.recovery_joint_vel_l2,
      weight=-2.0e-4,
    ),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-1.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-5.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.015),
  }

  return cfg


def unitree_as2_climb_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 precision stair & steep-slope climb configuration (234D).

  Preserves the exact 234D height-scan actor observation contract of ``as2-rough-v2``
  (using ``ElevatedGridPatternCfg(z_offset=1.25)`` so downward rays never start inside
  30 cm stair risers or 25 deg ramps while returning identical ``base_z - hit_z`` values)
  and verified AS2 limits ([60, 60, 90] N·m, kp=40/40/60, kd=2.0/2.0/3.0, action_scale=0.25).
  """
  cfg = unitree_as2_rough_env_cfg(play=play)
  _apply_as2_verified_hardware_and_dr(cfg, action_scale=0.35)

  # Elevated ray launch (z_offset=1.25 m) prevents underground ray spawn on 30 cm stairs /
  # 25 deg ramps while preserving exact base_z - hit_z 187D height_scan semantics.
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

  # Dedicated torso-only crash contact sensor (allows light shin brush on 30 cm steps).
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
  cfg.scene.terrain.terrain_generator = mdp.make_as2_climb_terrain_cfg(play=play)
  cfg.scene.terrain.max_init_terrain_level = 1 if not play else 0
  cfg.episode_length_s = 12.0 if not play else int(1e9)

  # Spawn facing +X straight into stairs/ramps (small yaw/y jitter) so robot immediately climbs!
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.20, 0.20),
    "y": (-0.60, 0.60),
    "z": (0.0, 0.0),
    "yaw": (-0.30, 0.30),
  }

  # Precision climb command range: vx <= 0.8 m/s, vy <= 0.4 m/s, vyaw <= 1.0 rad/s.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.02
  twist_cmd.resampling_time_range = (8.0, 12.0)
  twist_cmd.ranges.lin_vel_x = (0.35, 0.8)
  twist_cmd.ranges.lin_vel_y = (-0.20, 0.20)
  twist_cmd.ranges.ang_vel_z = (-0.35, 0.35)

  # Smooth 6-row stair/ramp curriculum (12->30 cm, 15->26.5 deg): promote on >= 2.2 m +X climb.
  if not play:
    cfg.curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=mdp.climb_corridor_levels,
        params={},
      ),
    }
  else:
    cfg.curriculum = {}

  cfg.events["reset_robot_joints"].params["position_range"] = (-0.08, 0.08)
  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (6.0, 9.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.25, 0.25),
      "y": (-0.25, 0.25),
      "z": (-0.10, 0.10),
      "roll": (-0.25, 0.25),
      "pitch": (-0.25, 0.25),
      "yaw": (-0.35, 0.35),
    }

  # Terminate only on severe rollover (>75 deg) or hard torso crash (>= 55 N).
  cfg.terminations["fell_over"].params["limit_angle"] = 1.31  # 75 deg
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": base_crash_cfg.name, "force_threshold": 55.0},
  )

  # Precision stair & steep-slope reward suite (yaw-locked velocity + upward climb rate).
  site_names = ("FR", "FL", "RR", "RL")
  cfg.rewards["track_linear_velocity"] = RewardTermCfg(
    func=mdp.track_linear_velocity_climb,
    weight=6.5,
    params={"command_name": "twist", "std": 0.40},
  )
  cfg.rewards["climb_upward_progress"] = RewardTermCfg(
    func=mdp.climb_upward_progress,
    weight=4.5,
    params={"command_name": "twist"},
  )
  cfg.rewards["track_angular_velocity"].weight = 3.5
  cfg.rewards["track_angular_velocity"].params["std"] = 0.28
  cfg.rewards["body_orientation_l2"] = RewardTermCfg(
    func=mdp.climb_roll_and_excess_pitch_l2,
    weight=-0.9,
    params={"free_pitch_deg": 35.0},
  )
  cfg.rewards["climb_base_clearance"] = RewardTermCfg(
    func=mdp.climb_base_clearance,
    weight=2.4,
    params={
      "target_height": 0.36,
      "sigma": 0.065,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
    },
  )
  cfg.rewards["nonfoot_scrape"] = RewardTermCfg(
    func=mdp.climb_nonfoot_contact_penalty,
    weight=-0.15,
    params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 25.0},
  )
  cfg.rewards["pose"].weight = 0.12
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.32,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.90,
    r".*(FR|FL|RR|RL)_calf_joint.*": 1.05,
  }
  cfg.rewards["pose"].params["std_running"] = cfg.rewards["pose"].params["std_walking"]
  # Remove rigid 0.6 s trot clock so AS2 freely adapts front-then-hind climb cadence on 30 cm steps.
  cfg.rewards.pop("foot_gait", None)
  cfg.rewards["foot_clearance"].params["target_height"] = 0.24
  cfg.rewards["foot_clearance"].weight = -0.10
  cfg.rewards["foot_slip"].weight = -0.10
  cfg.rewards["action_rate_l2"].weight = -0.010
  cfg.rewards["soft_landing"].weight = -1e-4
  cfg.rewards["is_terminated"].weight = -8.0

  return cfg


def unitree_as2_climb_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Smooth, bidirectional Unitree AS2 stair & steep-slope climb configuration (234D).

  Preserves the exact 234D ``ElevatedGridPatternCfg(z_offset=1.25)`` observation contract,
  verified AS2 gains (kp=40/40/60, kd=2/2/3), [60, 60, 90] N·m limits, and action_scale=0.35.
  Fixes all v1 roughness failure modes:
    - Bidirectional corridors: ascending stairs (18-30 cm with dedicated 27-30 cm slice),
      descending stairs (16-24 cm), up-and-over stair bridges (16-24 cm), and ascending +
      descending 16-25.5 deg ramps with +-27 deg yaw jitter.
    - Bidirectional + straight-forward + mid-stair stop-hold command mix: vx in (-0.15, 0.85),
      vy in (-0.25, 0.25), vyaw in (-0.65, 0.65), rel_standing_envs=0.20,
      rel_forward_envs=0.50, resampling_time_range=(2.5, 5.0).
    - Combines yaw-locked bidirectional velocity tracking, gentle ``climb_upward_progress``
      (zero on descent and standstill), ``standstill_calm`` (threshold=0.10), ``feet_stumble``,
      ``foot_clearance``, ``nonfoot_scrape``, and ``torque_headroom`` regularization.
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
  cfg.scene.terrain.terrain_generator = mdp.make_as2_climb_v2_terrain_cfg(play=play)
  cfg.scene.terrain.max_init_terrain_level = None
  cfg.episode_length_s = 14.0 if not play else int(1e9)

  # +-27 deg yaw jitter (+-0.48 rad) across straight and angled approaches.
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.10, 0.10),
    "y": (-0.70, 0.70),
    "z": (0.0, 0.0),
    "yaw": (-0.48, 0.48),
  }

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.20
  twist_cmd.rel_forward_envs = 0.50
  twist_cmd.resampling_time_range = (2.5, 5.0)
  twist_cmd.ranges.lin_vel_x = (-0.15, 0.85)
  twist_cmd.ranges.lin_vel_y = (-0.25, 0.25)
  twist_cmd.ranges.ang_vel_z = (-0.65, 0.65)

  # Full 6-row terrain distribution every iter (no demotion trap from reverse/standstill envs).
  cfg.curriculum = {}

  cfg.events["reset_robot_joints"].params["position_range"] = (-0.08, 0.08)
  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (6.0, 9.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.22, 0.22),
      "y": (-0.22, 0.22),
      "z": (-0.08, 0.08),
      "roll": (-0.22, 0.22),
      "pitch": (-0.22, 0.22),
      "yaw": (-0.30, 0.30),
    }

  cfg.terminations["fell_over"].params["limit_angle"] = 1.31  # 75 deg
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": base_crash_cfg.name, "force_threshold": 55.0},
  )

  site_names = ("FR", "FL", "RR", "RL")
  cfg.rewards["track_linear_velocity"] = RewardTermCfg(
    func=mdp.track_linear_velocity_climb_v2,
    weight=9.0,
    params={"command_name": "twist", "std_tight": 0.28, "std_wide": 0.45},
  )
  cfg.rewards["climb_upward_progress"] = RewardTermCfg(
    func=mdp.climb_upward_progress,
    weight=2.2,
    params={"command_name": "twist"},
  )
  cfg.rewards["track_angular_velocity"].weight = 3.2
  cfg.rewards["track_angular_velocity"].params["std"] = 0.28
  cfg.rewards["standstill_calm"] = RewardTermCfg(
    func=mdp.climb_v2_standstill_calm,
    weight=4.0,
    params={"command_name": "twist", "command_threshold": 0.10},
  )
  cfg.rewards["body_orientation_l2"] = RewardTermCfg(
    func=mdp.climb_roll_and_excess_pitch_l2,
    weight=-1.0,
    params={"free_pitch_deg": 34.0},
  )
  cfg.rewards["body_ang_vel"].weight = -0.08
  cfg.rewards["climb_base_clearance"] = RewardTermCfg(
    func=mdp.climb_base_clearance,
    weight=2.0,
    params={
      "target_height": 0.35,
      "sigma": 0.065,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
    },
  )
  cfg.rewards["feet_stumble"] = RewardTermCfg(
    func=mdp.climb_v2_feet_stumble,
    weight=-0.10,
    params={"sensor_name": "feet_ground_contact", "ratio": 2.2, "min_xy_force_n": 12.0},
  )
  cfg.rewards["nonfoot_scrape"] = RewardTermCfg(
    func=mdp.climb_nonfoot_contact_penalty,
    weight=-0.15,
    params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 25.0},
  )
  cfg.rewards["pose"].weight = 0.12
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.32,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.90,
    r".*(FR|FL|RR|RL)_calf_joint.*": 1.05,
  }
  cfg.rewards["pose"].params["std_running"] = cfg.rewards["pose"].params["std_walking"]
  cfg.rewards.pop("foot_gait", None)
  cfg.rewards.pop("stand_still", None)
  cfg.rewards["foot_clearance"].params["target_height"] = 0.24
  cfg.rewards["foot_clearance"].weight = -0.12
  cfg.rewards["foot_slip"].weight = -0.12
  cfg.rewards["dof_torques_l2"] = RewardTermCfg(
    func=mdp.joint_torques_l2,
    weight=-2.0e-5,
  )
  cfg.rewards["torque_headroom"] = RewardTermCfg(
    func=mdp.climb_v2_torque_headroom,
    weight=-0.8,
    params={"margin": 0.86},
  )
  cfg.rewards["action_l2"] = RewardTermCfg(
    func=mdp.climb_v2_action_l2,
    weight=-0.015,
  )
  cfg.rewards["action_rate_l2"].weight = -0.016
  cfg.rewards["action_acc_l2"] = RewardTermCfg(
    func=mdp.action_acc_l2,
    weight=-0.002,
  )
  cfg.rewards["joint_acc_l2"].weight = -1.5e-7
  cfg.rewards["soft_landing"].weight = -1.5e-4
  cfg.rewards["is_terminated"].weight = -10.0

  return cfg


def unitree_as2_rough_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree AS2 Rough V3 high-speed sprint + zero-fall emergency braking config (234D).

  Preserves the exact 234D ``ElevatedGridPatternCfg(z_offset=1.25)`` observation contract,
  ``command_gated`` 0.6 s phase, verified AS2 gains (kp=40/40/60, kd=2/2/3), [60, 60, 90] N·m
  torque limits, ``action_scale=0.35``, and full 20.7 kg / friction / damping sim-to-sim DR.
  Trains high-speed rough locomotion (vx up to 3.8 m/s) with rapid sprint-to-stop transitions
  (``rel_standing_envs=0.25``, ``resampling=(1.8, 4.0)``) and ``rough_v3_braking_calm`` so
  instant throttle cuts from 3.2+ m/s to 0.0 m/s decelerate upright with zero flips.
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

  assert cfg.scene.terrain is not None
  assert cfg.scene.terrain.terrain_generator is not None
  cfg.scene.terrain.terrain_generator = replace(
    cfg.scene.terrain.terrain_generator,
    num_rows=6,
    num_cols=10,
    border_width=8.0,
  )
  cfg.scene.terrain.max_init_terrain_level = 2 if not play else 0
  cfg.sim.njmax = 600
  cfg.sim.mujoco.ccd_iterations = 200
  cfg.sim.contact_sensor_maxmatch = 200
  cfg.episode_length_s = 16.0 if not play else int(1e9)

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.heading_command = False
  twist_cmd.ranges.heading = None
  twist_cmd.rel_standing_envs = 0.20
  twist_cmd.rel_forward_envs = 0.35
  twist_cmd.resampling_time_range = (2.5, 5.0)
  twist_cmd.ranges.lin_vel_x = (-1.5, 3.8)
  twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
  twist_cmd.ranges.ang_vel_z = (-2.0, 2.0)

  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=mdp.rough_v3_terrain_levels,
      params={},
    )
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {
        "step": 0,
        "lin_vel_x": (-1.0, 2.0),
        "lin_vel_y": (-0.7, 0.7),
        "ang_vel_z": (-1.4, 1.4),
      },
      {
        "step": 200 * 24,
        "lin_vel_x": (-1.3, 3.0),
        "lin_vel_y": (-0.9, 0.9),
        "ang_vel_z": (-1.8, 1.8),
      },
      {
        "step": 450 * 24,
        "lin_vel_x": (-1.5, 3.8),
        "lin_vel_y": (-1.0, 1.0),
        "ang_vel_z": (-2.0, 2.0),
      },
    ]

  cfg.events["reset_robot_joints"].params["position_range"] = (-0.08, 0.08)
  if not play and "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (6.0, 9.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.75, 0.75),
      "y": (-0.75, 0.75),
      "z": (-0.30, 0.30),
      "roll": (-0.50, 0.50),
      "pitch": (-0.50, 0.50),
      "yaw": (-0.75, 0.75),
    }

  cfg.rewards["track_linear_velocity"] = RewardTermCfg(
    func=mdp.track_linear_velocity_rough_v3,
    weight=8.5,
    params={"command_name": "twist", "std_tight": 0.50, "std_wide": 1.60},
  )
  cfg.rewards["track_angular_velocity"].weight = 2.5
  cfg.rewards["track_angular_velocity"].params["std"] = 0.60
  cfg.rewards["braking_calm"] = RewardTermCfg(
    func=mdp.rough_v3_braking_calm,
    weight=2.8,
    params={"command_name": "twist", "command_threshold": 0.10},
  )
  cfg.rewards["body_orientation_l2"] = RewardTermCfg(
    func=mdp.rough_v3_orientation_l2,
    weight=-2.0,
    params={
      "command_name": "twist",
      "command_threshold": 0.10,
      "brake_pitch_mult": 3.0,
    },
  )
  cfg.rewards["pose"].weight = 0.35
  cfg.rewards["pose"].params["walking_threshold"] = 0.1
  cfg.rewards["pose"].params["running_threshold"] = 1.0
  cfg.rewards["pose"].params["std_standing"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.06,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.12,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.18,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.18,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.40,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.55,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.85,
    r".*(FR|FL|RR|RL)_calf_joint.*": 1.05,
  }

  # Remove rigid 0.6 s trot clock and fixed clearance so AS2 gallops cleanly at 3.0-3.8 m/s.
  cfg.rewards.pop("foot_gait", None)
  cfg.rewards.pop("foot_clearance", None)
  cfg.rewards.pop("stand_still", None)
  cfg.rewards["foot_slip"].weight = -0.10
  cfg.rewards["action_rate_l2"].weight = -0.015
  cfg.rewards["soft_landing"].weight = -1e-4
  cfg.rewards["angular_momentum"].weight = -0.02
  cfg.rewards["torque_headroom"] = RewardTermCfg(
    func=mdp.climb_v2_torque_headroom,
    weight=-0.5,
    params={"margin": 0.88},
  )
  cfg.rewards["is_terminated"].weight = -25.0
  cfg.terminations["illegal_contact"].params["force_threshold"] = 30.0

  return cfg
