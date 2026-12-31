"""Apache-2.0 acrobatic front-flip and recessed-trench gap-jump MDP terms for Unitree AS2.

Tasks:
  1. ``Unitree-AS2-Front-Flip`` (47D proprioceptive obs -> 12D action):
     Full 360 deg forward pitch somersault (+2*pi about +Y) from standing using
     clamped one-shot semicircle phase (period=2.4 s) and landing upright on all
     4 feet (z >= 0.28 m, g_z <= -0.90) with verified AS2 hardware limits
     (kp=40/40/60, kd=2/2/3, effort=[60, 60, 90] N·m).
  2. ``Unitree-AS2-Gap-Jump`` (234D elevated height_scan obs -> 12D action):
     Forward running or short-runup leap across 0.30..0.88 m wide recessed
     concrete trench gaps (depth 0.65..0.95 m) along straight corridors with
     yaw-locked forward progress, mid-air trench clearance, and clean far-lip
     landing.

Body frame convention (verified against ``as2.xml``):
  +X forward (nose/LiDAR), +Y left (FL/RL), +Z up.
  - Forward pitch (nose-DOWN) by +alpha about +Y:
      projected_gravity_b = [+sin(alpha), 0, -cos(alpha)]
      root_link_ang_vel_b[:, 1] > 0
  - Verify quadrants:
      alpha = 0      (upright)   -> [ 0, 0, -1]
      alpha = pi/2   (nose-down) -> [+1, 0,  0]
      alpha = pi     (inverted)  -> [ 0, 0, +1]
      alpha = 3*pi/2 (nose-up)   -> [-1, 0,  0]
      alpha = 2*pi   (upright)   -> [ 0, 0, -1]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


# ---------------------------------------------------------------------------
# 1. Front Flip (timed crouch -> explosive +360 deg forward flip -> 4-paw settle)
# ---------------------------------------------------------------------------

_FF_CROUCH_END_S: float = 0.30
_FF_ROT_START_S: float = 0.30
_FF_ROT_END_S: float = 1.00
_FF_LAND_START_S: float = 1.04


def _ensure_frontflip_tracker(env: ManagerBasedRlEnv) -> None:
  """Allocate and update per-env cumulative forward-pitch tracker once per step."""
  if not hasattr(env, "_ff_cum_pitch"):
    env._ff_cum_pitch = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    env._ff_reached_inverted = torch.zeros(
      env.num_envs, device=env.device, dtype=torch.bool
    )
    env._ff_peak_height = torch.zeros(
      env.num_envs, device=env.device, dtype=torch.float32
    )
    env._ff_peak_omega = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    env._ff_last_step = -1

  if env._ff_last_step == env.common_step_counter:
    return
  env._ff_last_step = env.common_step_counter

  fresh = env.episode_length_buf <= 1
  if torch.any(fresh):
    env._ff_cum_pitch[fresh] = 0.0
    env._ff_reached_inverted[fresh] = False
    env._ff_peak_height[fresh] = 0.0
    env._ff_peak_omega[fresh] = 0.0

  asset: Entity = env.scene["robot"]
  # Forward somersault pitches nose DOWN (+Y rotation), so ang_vel_b[:, 1] > 0.
  fwd_omega = asset.data.root_link_ang_vel_b[:, 1]
  env._ff_cum_pitch += fwd_omega * env.step_dt

  g_b = asset.data.projected_gravity_b
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  env._ff_reached_inverted |= (g_b[:, 2] > 0.60) & (env._ff_cum_pitch > 2.2)
  env._ff_peak_height = torch.maximum(env._ff_peak_height, z)
  env._ff_peak_omega = torch.maximum(env._ff_peak_omega, fwd_omega)

  env.extras["log"]["Metrics/frontflip_cum_deg"] = torch.rad2deg(
    torch.mean(env._ff_cum_pitch)
  )
  env.extras["log"]["Metrics/frontflip_inverted_rate"] = (
    env._ff_reached_inverted.float().mean()
  )
  env.extras["log"]["Metrics/frontflip_peak_z_m"] = torch.mean(env._ff_peak_height)
  env.extras["log"]["Metrics/frontflip_peak_omega"] = torch.mean(env._ff_peak_omega)


def reset_frontflip_tracker(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
) -> None:
  """Event callback: reset cumulative front-flip rotation metrics on episode reset."""
  if not hasattr(env, "_ff_cum_pitch"):
    return
  env._ff_cum_pitch[env_ids] = 0.0
  env._ff_reached_inverted[env_ids] = False
  env._ff_peak_height[env_ids] = 0.0
  env._ff_peak_omega[env_ids] = 0.0


def _frontflip_ref_angle(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Smooth C1 reference forward rotation alpha_ref(t) in [0, 2*pi] and its rate."""
  dur = _FF_ROT_END_S - _FF_ROT_START_S
  s = torch.clamp((t - _FF_ROT_START_S) / dur, 0.0, 1.0)
  alpha = (2.0 * math.pi) * 0.5 * (1.0 - torch.cos(math.pi * s))
  d_alpha = (
    (math.pi * math.pi / dur)
    * torch.sin(math.pi * s)
    * ((t >= _FF_ROT_START_S) & (t <= _FF_ROT_END_S)).float()
  )
  return alpha, d_alpha


def frontflip_crouch(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  target_z: float = 0.21,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 1 (0..0.30 s): crouch low with 4 feet grounded to load spring energy."""
  _ensure_frontflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = (t < _FF_CROUCH_END_S).float()

  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  upright = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.75) / 0.25, 0.0, 1.0)
  feet_frac = (sensor.data.found > 0).float().mean(dim=-1)
  crouch_z = torch.exp(-torch.square((z - target_z) / 0.07))
  no_early_hop = torch.exp(
    -torch.square(torch.clamp(asset.data.root_link_lin_vel_w[:, 2] - 0.3, min=0.0) / 0.8)
  )
  return in_stage * upright * no_early_hop * (0.45 * feet_frac + 0.55 * crouch_z)


def frontflip_launch_impulse(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 2 (0.28..0.60 s): explosive upward launch + strong forward pitch impulse."""
  _ensure_frontflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = ((t >= 0.28) & (t <= 0.60)).float()

  vz = torch.clamp(asset.data.root_link_lin_vel_w[:, 2], 0.0, 2.8) / 2.2
  fwd_omega = torch.clamp(asset.data.root_link_ang_vel_b[:, 1], 0.0, 16.0) / 11.0
  return in_stage * (0.30 * vz + 0.55 * fwd_omega + 0.15 * torch.minimum(vz, fwd_omega))


def frontflip_air_tuck(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  target_calf_rad: float = -2.45,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 3 (0.40..0.92 s): tuck all 4 calves tightly in midair to halve pitch inertia."""
  _ensure_frontflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = ((t >= 0.40) & (t <= 0.92)).float()
  airborne = (sensor.data.found <= 0).float().mean(dim=-1)
  # Natural joint order: calf indices are 2, 5, 8, 11.
  q_calf = asset.data.joint_pos[:, (2, 5, 8, 11)]
  tuck = torch.exp(-torch.mean(torch.square((q_calf - target_calf_rad) / 0.55), dim=-1))
  return in_stage * airborne * tuck


def frontflip_air_height(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  target_peak_z: float = 0.78,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 3 (0.38..1.00 s): clean airborne apex (~0.78 m) with all 4 feet off ground."""
  _ensure_frontflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = ((t >= 0.38) & (t <= 1.00)).float()

  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  h_ramp = torch.clamp((z - 0.35) / (target_peak_z - 0.35), 0.0, 1.0)
  h_peak = torch.exp(-torch.square((z - target_peak_z) / 0.28))
  airborne = (sensor.data.found <= 0).float().mean(dim=-1)
  in_peak = ((t >= 0.44) & (t <= 0.90)).float()
  return in_stage * (0.35 * h_ramp + 0.30 * h_peak + 0.35 * in_peak * airborne)


def frontflip_rotation_track(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 3 (0.30..1.10 s): monotonic +360 deg forward spin + exact gravity trajectory."""
  _ensure_frontflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = ((t >= _FF_ROT_START_S) & (t <= 1.10)).float()

  alpha_ref, d_alpha_ref = _frontflip_ref_angle(t)
  # Forward pitch (+alpha about +Y): g_b = [+sin(alpha), 0, -cos(alpha)].
  g_ref = torch.stack(
    (torch.sin(alpha_ref), torch.zeros_like(alpha_ref), -torch.cos(alpha_ref)),
    dim=-1,
  )
  g_b = asset.data.projected_gravity_b
  g_err_sq = torch.sum(torch.square(g_b - g_ref), dim=-1)
  g_track = torch.exp(-g_err_sq / (0.50**2))

  mono_prog = torch.clamp(env._ff_cum_pitch / (2.0 * math.pi), 0.0, 1.0)
  over_pen = torch.clamp((env._ff_cum_pitch - 6.65) / 1.5, 0.0, 1.0)
  mono_score = torch.clamp(mono_prog - over_pen, 0.0, 1.0)

  fwd_omega = asset.data.root_link_ang_vel_b[:, 1]
  omega_track = torch.exp(-torch.square((fwd_omega - d_alpha_ref) / 6.0))

  return in_stage * (0.35 * g_track + 0.45 * mono_score + 0.20 * omega_track)


def frontflip_landing_settle(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  target_z: float = 0.33,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 4 (t >= 1.04 s): upright 4-paw settle strictly gated on completed forward flip."""
  _ensure_frontflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = (t >= _FF_LAND_START_S).float()

  did_flip = (
    env._ff_reached_inverted
    & (env._ff_cum_pitch >= 5.25)
    & (env._ff_cum_pitch <= 7.55)
  ).float()

  upright_cos = -asset.data.projected_gravity_b[:, 2]
  upright = torch.clamp((upright_cos - 0.70) / 0.30, 0.0, 1.0)
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  h_score = torch.exp(-torch.square((z - target_z) / 0.09))
  feet_frac = (sensor.data.found > 0).float().mean(dim=-1)
  all4 = (sensor.data.found > 0).all(dim=-1).float()
  lin_spd = torch.norm(asset.data.root_link_lin_vel_w, dim=-1)
  ang_spd = torch.norm(asset.data.root_link_ang_vel_b, dim=-1)
  calm = torch.exp(-torch.square(lin_spd / 0.6) - torch.square(ang_spd / 1.5))

  landed_clean = (
    (did_flip > 0.5) & (upright_cos > 0.90) & (feet_frac >= 0.75) & (z >= 0.28) & (t >= 1.35)
  ).float()
  env.extras["log"]["Metrics/frontflip_clean_land_rate"] = landed_clean.mean()

  return (
    in_stage
    * did_flip
    * upright
    * (0.25 + 0.25 * h_score + 0.20 * feet_frac + 0.15 * all4 + 0.15 * calm)
  )


def frontflip_landing_pose(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Post-landing default standing joint pose reward (strictly gated on completed flip)."""
  _ensure_frontflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = (t >= 1.08).float()
  did_flip = (env._ff_reached_inverted & (env._ff_cum_pitch >= 5.25)).float()
  q_err = asset.data.joint_pos - asset.data.default_joint_pos
  return in_stage * did_flip * torch.exp(-torch.mean(torch.square(q_err / 0.45), dim=-1))


def frontflip_overrotation_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excess spin past +360 deg and residual angular velocity after landing."""
  _ensure_frontflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = (t >= _FF_LAND_START_S).float()
  excess = torch.clamp(env._ff_cum_pitch - (2.0 * math.pi + 0.30), min=0.0)
  spin_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b), dim=-1)
  return in_stage * (2.5 * torch.square(excess) + 0.08 * spin_sq)


def frontflip_bad_roll_or_crash(
  env: ManagerBasedRlEnv,
  sensor_name: str = "nonfoot_ground_touch",
  max_roll_deg: float = 55.0,
  crash_force_threshold: float = 40.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate on severe sideways roll, hard body crash, or failed post-landing upright."""
  _ensure_frontflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  g = asset.data.projected_gravity_b
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]

  bad_roll = torch.abs(g[:, 1]) > math.sin(math.radians(max_roll_deg))

  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    hard_hit = (
      (torch.norm(data.force_history, dim=-1) > crash_force_threshold)
      .any(dim=-1)
      .any(dim=-1)
    )
  else:
    assert data.found is not None
    hard_hit = (data.found > 0).any(dim=-1)
  crashed = hard_hit & (t > 0.25)

  low_crash = (z < 0.14) & (t > 0.48)
  failed_land = (t > 1.55) & (-g[:, 2] < 0.65)
  return bad_roll | crashed | low_crash | failed_land


# ---------------------------------------------------------------------------
# 2. Recessed-Trench Gap Jump (234D elevated height_scan, straight corridors)
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class StraightGapCorridorTerrainCfg(SubTerrainCfg):
  """Straight concrete corridor with two consecutive recessed abyss trenches.

  No flat circling pit: AS2 spawns on the approach runway facing +X and must
  read the 187D elevated height_scan to time explosive horizontal leaps across
  two recessed concrete trenches (0.30..0.88 m wide, 0.65..0.95 m deep).
  """

  gap_width_range: tuple[float, float] = (0.30, 0.85)
  pit_depth: float = 0.75
  gap1_x0: float = 2.80
  mid_pad_len: float = 2.60
  origin_x: float = 1.15

  def gap_intervals_rel(self, difficulty: float) -> tuple[float, float, float, float]:
    """Return (dx1_0, dx1_1, dx2_0, dx2_1) relative to spawn origin_x."""
    d = max(0.0, min(1.0, float(difficulty)))
    gap_w = self.gap_width_range[0] + d * (self.gap_width_range[1] - self.gap_width_range[0])
    x1_0 = self.gap1_x0
    x1_1 = x1_0 + gap_w
    x2_0 = x1_1 + self.mid_pad_len
    x2_1 = x2_0 + gap_w
    return (
      x1_0 - self.origin_x,
      x1_1 - self.origin_x,
      x2_0 - self.origin_x,
      x2_1 - self.origin_x,
    )

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    sx, sy = self.size
    y_c = 0.5 * sy
    d = max(0.0, min(1.0, float(difficulty)))
    gap_w = self.gap_width_range[0] + d * (self.gap_width_range[1] - self.gap_width_range[0])

    x1_0 = self.gap1_x0
    x1_1 = x1_0 + gap_w
    x2_0 = x1_1 + self.mid_pad_len
    x2_1 = min(sx - 1.40, x2_0 + gap_w)

    slab_thick = self.pit_depth + 0.24
    slab_zc = -0.5 * slab_thick
    slab_hz = 0.5 * slab_thick
    pit_floor_zc = -self.pit_depth - 0.12
    pit_floor_hz = 0.12

    geoms: list[TerrainGeometry] = []

    def _add_slab(xa: float, xb: float, color: tuple[float, float, float, float]) -> None:
      length = max(0.10, xb - xa)
      g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.5 * (xa + xb), y_c, slab_zc),
        size=(0.5 * length, 0.5 * sy, slab_hz),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g, color=color))

    def _add_pit_floor(xa: float, xb: float) -> None:
      length = max(0.10, xb - xa)
      g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.5 * (xa + xb), y_c, pit_floor_zc),
        size=(0.5 * length + 0.02, 0.5 * sy, pit_floor_hz),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g, color=(0.08, 0.36, 0.42, 1.0)))

    # Approach slab, Trench 1 floor, Mid landing slab, Trench 2 floor, Far slab.
    _add_slab(0.0, x1_0, (0.34, 0.38, 0.44, 1.0))
    _add_pit_floor(x1_0, x1_1)
    _add_slab(x1_1, x2_0, (0.32, 0.44, 0.52, 1.0))
    _add_pit_floor(x2_0, x2_1)
    _add_slab(x2_1, sx, (0.24, 0.54, 0.40, 1.0))

    origin = np.array([self.origin_x, y_c, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geoms)


def make_as2_gap_jump_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Build 6-row curriculum straight-corridor trench generator (0.30 -> 0.88 m gaps)."""
  return TerrainGeneratorCfg(
    size=(10.5, 4.0),
    border_width=2.0,
    num_rows=6 if not play else 3,
    num_cols=5,
    curriculum=not play,
    sub_terrains={
      "gap_std_75": StraightGapCorridorTerrainCfg(
        proportion=0.30,
        gap_width_range=(0.30, 0.85),
        pit_depth=0.75,
        gap1_x0=2.80,
        mid_pad_len=2.60,
      ),
      "gap_wide_88": StraightGapCorridorTerrainCfg(
        proportion=0.25,
        gap_width_range=(0.35, 0.88),
        pit_depth=0.80,
        gap1_x0=2.65,
        mid_pad_len=2.85,
      ),
      "gap_depth_65": StraightGapCorridorTerrainCfg(
        proportion=0.20,
        gap_width_range=(0.32, 0.82),
        pit_depth=0.65,
        gap1_x0=2.95,
        mid_pad_len=2.45,
      ),
      "gap_depth_95": StraightGapCorridorTerrainCfg(
        proportion=0.15,
        gap_width_range=(0.32, 0.84),
        pit_depth=0.95,
        gap1_x0=2.75,
        mid_pad_len=2.70,
      ),
      "gap_short_run": StraightGapCorridorTerrainCfg(
        proportion=0.10,
        gap_width_range=(0.30, 0.80),
        pit_depth=0.75,
        gap1_x0=2.30,
        mid_pad_len=2.50,
      ),
    },
    add_lights=True,
  )


def _get_env_gap_intervals(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Return [B, 4] tensor of (dx1_0, dx1_1, dx2_0, dx2_1) relative to env_origins[:, 0]."""
  if not hasattr(env, "_gap_interval_table"):
    terrain = env.scene.terrain
    assert terrain is not None and terrain.cfg.terrain_generator is not None
    gen = terrain.cfg.terrain_generator
    num_rows = gen.num_rows
    sub_cfgs = list(gen.sub_terrains.values())
    num_cols = len(sub_cfgs)
    lo, hi = gen.difficulty_range
    table = torch.zeros((num_rows, num_cols, 4), device=env.device, dtype=torch.float32)
    for r in range(num_rows):
      t = r / max(num_rows - 1, 1)
      diff = lo + (hi - lo) * t
      for c, scfg in enumerate(sub_cfgs):
        assert isinstance(scfg, StraightGapCorridorTerrainCfg)
        table[r, c] = torch.tensor(
          scfg.gap_intervals_rel(diff), device=env.device, dtype=torch.float32
        )
    env._gap_interval_table = table

  terrain = env.scene.terrain
  assert terrain is not None
  table = env._gap_interval_table
  rows = (
    torch.clamp(terrain.terrain_levels.long(), 0, table.shape[0] - 1)
    if terrain.terrain_levels is not None
    else torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
  )
  cols = (
    torch.clamp(terrain.terrain_types.long(), 0, table.shape[1] - 1)
    if terrain.terrain_types is not None
    else torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
  )
  return table[rows, cols]


def gap_corridor_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Promote envs up the 0.30 -> 0.88 m trench curriculum on clean far-lip crossing."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  intervals = _get_env_gap_intervals(env)[env_ids]
  dx = asset.data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
  z = asset.data.root_link_pos_w[env_ids, 2] - env.scene.env_origins[env_ids, 2]

  # Promote when robot cleanly crosses Trench 1 (+0.55 m onto concrete pad) without pit fall.
  move_up = (dx > intervals[:, 1] + 0.55) & (z > 0.16)
  # Demote when robot stalls before Trench 1 or drops into pit.
  move_down = ((dx < intervals[:, 0] + 0.15) | (z < 0.05)) & (~move_up)
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)
  terrain.update_env_origins(env_ids, move_up, move_down)
  return torch.mean(terrain.terrain_levels.float())


def gap_pit_fall(
  env: ManagerBasedRlEnv,
  min_z: float = -0.10,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate immediately if base drops into the recessed trench."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return z < min_z


def gap_track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float = 0.45,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Yaw-locked horizontal velocity tracking that allows free burst speed across trenches."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None

  quat_w = asset.data.root_link_quat_w
  fwd_b = torch.zeros(env.num_envs, 3, device=env.device, dtype=quat_w.dtype)
  fwd_b[:, 0] = 1.0
  fwd_w = quat_apply(quat_w, fwd_b)
  fwd_xy = fwd_w[:, :2]
  fwd_xy = fwd_xy / torch.clamp(torch.norm(fwd_xy, dim=-1, keepdim=True), min=1e-6)
  left_xy = torch.stack((-fwd_xy[:, 1], fwd_xy[:, 0]), dim=-1)

  vel_xy_w = asset.data.root_link_lin_vel_w[:, :2]
  v_fwd = torch.sum(vel_xy_w * fwd_xy, dim=-1)
  v_left = torch.sum(vel_xy_w * left_xy, dim=-1)

  # Inside takeoff/flight zone of either trench, allow forward burst up to 2.5 m/s
  # without penalty so low-to-moderate cmd_vx still triggers an explosive clear leap.
  intervals = _get_env_gap_intervals(env)
  dx = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
  in_leap_zone = (
    ((dx >= intervals[:, 0] - 0.55) & (dx <= intervals[:, 1] + 0.35))
    | ((dx >= intervals[:, 2] - 0.55) & (dx <= intervals[:, 3] + 0.35))
  )
  cmd_vx = command[:, 0]
  burst_target = torch.clamp(v_fwd, min=cmd_vx, max=torch.clamp(cmd_vx + 1.2, max=2.5))
  eff_target_vx = torch.where(in_leap_zone & (cmd_vx > 0.25), burst_target, cmd_vx)

  xy_err_sq = torch.square(eff_target_vx - v_fwd) + torch.square(command[:, 1] - v_left)
  wz_err_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2] - command[:, 2])
  yaw_ok = torch.exp(-wz_err_sq / (0.32**2))

  cmd_speed = torch.norm(command[:, :2], dim=-1)
  moving = (cmd_speed > 0.15).float()
  progress_ratio = torch.clamp(v_fwd / torch.clamp(cmd_vx, min=0.4), -0.4, 1.35)
  stall_pen = moving * (cmd_vx > 0.25).float() * torch.clamp(0.40 - progress_ratio, min=0.0)

  env.extras["log"]["Metrics/gap_vx_mean"] = torch.mean(v_fwd)
  env.extras["log"]["Metrics/gap_dx_mean"] = torch.mean(dx)
  return yaw_ok * (torch.exp(-xy_err_sq / (std**2)) + 0.55 * moving * progress_ratio) - 0.90 * stall_pen


def gap_forward_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward straight +X corridor velocity gated on upright yaw-locked heading."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  moving = (command[:, 0] > 0.25).float()
  wz_err_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2] - command[:, 2])
  yaw_ok = torch.exp(-wz_err_sq / (0.35**2))
  upright = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.55) / 0.45, 0.0, 1.0)
  vx_w = torch.clamp(asset.data.root_link_lin_vel_w[:, 0], 0.0, 2.6) / 1.8
  return moving * yaw_ok * upright * vx_w


def gap_clearance_bonus(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward high parabolic base lift & foot clearance while crossing a recessed trench."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  moving = (command[:, 0] > 0.25).float()

  intervals = _get_env_gap_intervals(env)
  orig_x = env.scene.env_origins[:, 0]
  orig_z = env.scene.env_origins[:, 2]

  base_dx = asset.data.root_link_pos_w[:, 0] - orig_x
  base_z = asset.data.root_link_pos_w[:, 2] - orig_z

  base_over_gap = (
    ((base_dx >= intervals[:, 0] - 0.15) & (base_dx <= intervals[:, 1] + 0.15))
    | ((base_dx >= intervals[:, 2] - 0.15) & (base_dx <= intervals[:, 3] + 0.15))
  ).float()

  # Reward base elevation above 0.36 m (peak at ~0.55 m) and forward air speed over trench.
  base_lift = torch.clamp((base_z - 0.32) / 0.22, 0.0, 1.2)
  vx_air = torch.clamp(asset.data.root_link_lin_vel_w[:, 0], 0.0, 2.6) / 1.6

  # Foot clearance for feet currently suspended horizontally over either trench.
  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids]  # [B, 4, 3]
  foot_dx = foot_pos[:, :, 0] - orig_x.unsqueeze(-1)
  foot_z = foot_pos[:, :, 2] - orig_z.unsqueeze(-1)
  foot_in_gap = (
    ((foot_dx >= intervals[:, 0:1] + 0.02) & (foot_dx <= intervals[:, 1:2] - 0.02))
    | ((foot_dx >= intervals[:, 2:3] + 0.02) & (foot_dx <= intervals[:, 3:4] - 0.02))
  ).float()
  foot_clear = torch.clamp((foot_z - 0.02) / 0.16, 0.0, 1.0)
  foot_clear_mean = (foot_in_gap * foot_clear).sum(dim=-1) / torch.clamp(
    foot_in_gap.sum(dim=-1), min=1.0
  )
  any_foot_over = (foot_in_gap.sum(dim=-1) > 0.5).float()

  return moving * (
    base_over_gap * (0.45 * base_lift + 0.35 * vx_air)
    + 0.60 * any_foot_over * foot_clear_mean
  )


def gap_foot_dip_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Strong penalty if any foot drops below concrete deck level (z < -0.02 m) over a trench."""
  asset: Entity = env.scene[asset_cfg.name]
  intervals = _get_env_gap_intervals(env)
  orig_x = env.scene.env_origins[:, 0:1]
  orig_z = env.scene.env_origins[:, 2:3]

  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids]
  foot_dx = foot_pos[:, :, 0] - orig_x
  foot_z = foot_pos[:, :, 2] - orig_z

  foot_in_gap = (
    ((foot_dx >= intervals[:, 0:1] + 0.02) & (foot_dx <= intervals[:, 1:2] - 0.02))
    | ((foot_dx >= intervals[:, 2:3] + 0.02) & (foot_dx <= intervals[:, 3:4] - 0.02))
  ).float()
  dip = torch.clamp(-0.02 - foot_z, min=0.0)
  return (foot_in_gap * (dip + 0.25 * (foot_z < -0.04).float())).sum(dim=-1)


def gap_crossed_bonus(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward clean upright landing on the concrete pad past Trench 1 and Trench 2."""
  asset: Entity = env.scene[asset_cfg.name]
  intervals = _get_env_gap_intervals(env)
  orig_x = env.scene.env_origins[:, 0]
  orig_z = env.scene.env_origins[:, 2]

  base_dx = asset.data.root_link_pos_w[:, 0] - orig_x
  base_z = asset.data.root_link_pos_w[:, 2] - orig_z
  upright = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.70) / 0.30, 0.0, 1.0)
  above_deck = (base_z >= 0.24).float()

  foot_dx = asset.data.site_pos_w[:, asset_cfg.site_ids, 0] - orig_x.unsqueeze(-1)
  all_past_1 = (foot_dx > intervals[:, 1:2] + 0.05).all(dim=-1).float()
  all_past_2 = (foot_dx > intervals[:, 3:4] + 0.05).all(dim=-1).float()

  cleared_1 = ((base_dx > intervals[:, 1] + 0.25) & (base_z >= 0.24)).float()
  cleared_2 = ((base_dx > intervals[:, 3] + 0.25) & (base_z >= 0.24)).float()
  env.extras["log"]["Metrics/gap_cleared1_rate"] = cleared_1.mean()
  env.extras["log"]["Metrics/gap_cleared2_rate"] = cleared_2.mean()

  return upright * above_deck * (0.60 * cleared_1 + 0.40 * all_past_1 + 0.80 * cleared_2 + 0.40 * all_past_2)


def gap_roll_and_excess_pitch_l2(
  env: ManagerBasedRlEnv,
  free_pitch_deg: float = 26.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize roll while allowing dynamic takeoff/landing pitch up to ~26 deg."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  roll_sq = torch.square(g[:, 1])
  pitch_excess = torch.clamp(
    torch.abs(g[:, 0]) - math.sin(math.radians(free_pitch_deg)), min=0.0
  )
  return 2.2 * roll_sq + 1.8 * torch.square(pitch_excess)


def gap_base_height_on_deck(
  env: ManagerBasedRlEnv,
  target_height: float = 0.34,
  sigma: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep healthy ~0.34 m standing/running height on concrete pads (off during leap)."""
  asset: Entity = env.scene[asset_cfg.name]
  intervals = _get_env_gap_intervals(env)
  dx = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  in_leap_zone = (
    ((dx >= intervals[:, 0] - 0.35) & (dx <= intervals[:, 1] + 0.30))
    | ((dx >= intervals[:, 2] - 0.35) & (dx <= intervals[:, 3] + 0.30))
  )
  on_deck = (~in_leap_zone).float()
  return on_deck * torch.exp(-torch.square((z - target_height) / sigma))
