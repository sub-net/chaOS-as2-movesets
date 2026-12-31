"""Apache-2.0 self-righting recovery and precision climb MDP terms for Unitree AS2.

Tasks:
  1. ``Unitree-AS2-Recovery`` (47D proprioceptive obs -> 12D action):
     Self-righting from upside-down (roll ~180 deg), side-fall (roll +-90 deg),
     and pitched-over states on flat and sloped (+-12 deg, trained up to 14 deg)
     ground back to stable standing (z_agl >= 0.31 m, g_z <= -0.90).
  2. ``Unitree-AS2-Climb`` (234D height_scan obs -> 12D action):
     Precision stair (18-30 cm steps) and steep-slope / berm climb (15-25 deg,
     trained up to 26.1 deg) with command range vx <= 0.8 m/s, vy <= 0.4 m/s,
     vyaw <= 1.0 rad/s.

Body frame convention (verified against ``as2.xml``):
  +X forward (nose/LiDAR), +Y left (FL/RL), +Z up.
  In upright standing on level ground, ``projected_gravity_b = [0, 0, -1]``.
  Upside-down (roll = 180 deg) gives ``projected_gravity_b = [0, 0, +1]``.
  Left/right side-fall (roll = +-90 deg) gives ``projected_gravity_b = [0, +-1, 0]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

import mjlab.terrains as terrain_gen
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# Flat + sloped planar patches for 47D self-righting recovery (random yaw covers
# every uphill, downhill, and side-slope combination).
RECOVERY_SLOPE_DEGS: tuple[float, ...] = (0.0, 0.0, 6.0, 10.0, 12.0, 14.0)
RECOVERY_PATCH_SIZE: tuple[float, float] = (8.0, 8.0)


@dataclass(kw_only=True)
class RecoverySlopeTerrainCfg(SubTerrainCfg):
  """Large planar sloped box patch for 47D self-righting on flat & +-12 deg slopes."""

  slope_deg: float = 0.0

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    sx, sy = self.size
    cx, cy = 0.5 * sx, 0.5 * sy
    theta = math.radians(self.slope_deg)
    thick = 0.40

    # Rotation Ry(-theta): local +X rises along +Z by tan(theta).
    # Top face passes cleanly through (cx, cy, 0.0).
    q_slope = (math.cos(-0.5 * theta), 0.0, math.sin(-0.5 * theta), 0.0)
    # Center lies along -normal by thick/2: normal = (-sin(theta), 0, cos(theta)).
    pos = (
      cx + 0.5 * thick * math.sin(theta),
      cy,
      -0.5 * thick * math.cos(theta),
    )
    geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=pos,
      quat=q_slope,
      size=(0.5 * sx + 0.4, 0.5 * sy + 0.4, 0.5 * thick),
      group=0,
    )
    shade = 0.36 + 0.015 * self.slope_deg
    color = (shade, 0.42, 0.48 - 0.01 * self.slope_deg, 1.0)
    origin = np.array([cx, cy, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, color=color)])


def make_as2_recovery_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Build flat + sloped (+-12 deg, up to 14 deg) terrain grid for AS2 self-righting."""
  sub_terrains: dict[str, SubTerrainCfg] = {}
  for idx, slope_deg in enumerate(RECOVERY_SLOPE_DEGS):
    sub_terrains[f"slope_{idx}_{int(round(slope_deg))}deg"] = RecoverySlopeTerrainCfg(
      proportion=1.0,
      slope_deg=slope_deg,
    )
  return TerrainGeneratorCfg(
    size=RECOVERY_PATCH_SIZE,
    border_width=2.0,
    num_rows=1,
    num_cols=len(RECOVERY_SLOPE_DEGS),
    curriculum=False,
    sub_terrains=sub_terrains,
    add_lights=True,
  )


def _recovery_slope_rad_per_env(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Return per-env terrain pitch slope angle (rad) matching ``RECOVERY_SLOPE_DEGS``."""
  if not hasattr(env, "_recovery_slope_table"):
    env._recovery_slope_table = torch.tensor(
      [math.radians(d) for d in RECOVERY_SLOPE_DEGS],
      device=env.device,
      dtype=torch.float32,
    )
  terrain = env.scene.terrain
  if terrain is None or terrain.terrain_types is None:
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
  col_idx = torch.clamp(terrain.terrain_types.long(), 0, len(RECOVERY_SLOPE_DEGS) - 1)
  return env._recovery_slope_table[col_idx]


def _recovery_surface_z(env: ManagerBasedRlEnv, xy_w: torch.Tensor) -> torch.Tensor:
  """Exact analytical ground surface elevation z(x, y) for each recovery env."""
  origins = env.scene.env_origins
  theta = _recovery_slope_rad_per_env(env)
  dx = xy_w[:, 0] - origins[:, 0]
  return origins[:, 2] + dx * torch.tan(theta)


def reset_recovery_pose(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Reset AS2 into diverse fallen states on flat and sloped (+-12 deg) ground.

  Mixture:
    - 35% upside-down (roll ~180 deg +- 32 deg, pitch +- 20 deg)
    - 35% left/right side-fall (roll ~+-90 deg +- 28 deg, pitch +- 22 deg)
    - 18% pitched-over (nose-down / tail-down / tumbled pitch +- 60..145 deg)
    - 12% low crouched / tilted states (roll/pitch +- 35 deg)
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(device=env.device, dtype=torch.long)
  n = int(env_ids.shape[0])
  if n == 0:
    return

  asset: Entity = env.scene[asset_cfg.name]
  device = env.device

  # Sample XY near patch center and compute exact local slope surface height.
  origins = env.scene.env_origins[env_ids]
  dx = torch.empty(n, device=device).uniform_(-0.8, 0.8)
  dy = torch.empty(n, device=device).uniform_(-0.8, 0.8)
  x = origins[:, 0] + dx
  y = origins[:, 1] + dy

  theta_all = _recovery_slope_rad_per_env(env)
  theta = theta_all[env_ids]
  z_surf = origins[:, 2] + dx * torch.tan(theta)

  # Sample fall category per env.
  u = torch.rand(n, device=device)
  roll = torch.zeros(n, device=device)
  pitch = torch.zeros(n, device=device)
  yaw = torch.empty(n, device=device).uniform_(-math.pi, math.pi)
  z_clear = torch.full((n,), 0.24, device=device)

  # 1) Upside-down (~35%): roll ~ 180 deg.
  m_inv = u < 0.35
  n_inv = int(m_inv.sum().item())
  if n_inv > 0:
    roll[m_inv] = math.pi + torch.empty(n_inv, device=device).uniform_(-0.55, 0.55)
    pitch[m_inv] = torch.empty(n_inv, device=device).uniform_(-0.35, 0.35)
    z_clear[m_inv] = torch.empty(n_inv, device=device).uniform_(0.22, 0.30)

  # 2) Side-fall (~35%): roll ~ +-90 deg.
  m_side = (u >= 0.35) & (u < 0.70)
  n_side = int(m_side.sum().item())
  if n_side > 0:
    side_sign = torch.where(
      torch.rand(n_side, device=device) < 0.5,
      torch.ones(n_side, device=device),
      -torch.ones(n_side, device=device),
    )
    roll[m_side] = side_sign * (
      0.5 * math.pi + torch.empty(n_side, device=device).uniform_(-0.48, 0.48)
    )
    pitch[m_side] = torch.empty(n_side, device=device).uniform_(-0.38, 0.38)
    z_clear[m_side] = torch.empty(n_side, device=device).uniform_(0.22, 0.30)

  # 3) Pitched-over (~18%): nose-down / tail-down / tumbled.
  m_pitch = (u >= 0.70) & (u < 0.88)
  n_pitch = int(m_pitch.sum().item())
  if n_pitch > 0:
    p_sign = torch.where(
      torch.rand(n_pitch, device=device) < 0.5,
      torch.ones(n_pitch, device=device),
      -torch.ones(n_pitch, device=device),
    )
    pitch[m_pitch] = p_sign * torch.empty(n_pitch, device=device).uniform_(1.05, 2.55)
    roll[m_pitch] = torch.empty(n_pitch, device=device).uniform_(-0.55, 0.55)
    z_clear[m_pitch] = torch.empty(n_pitch, device=device).uniform_(0.26, 0.34)

  # 4) Crouched / partially tilted (~12%): smooth stand-up & hold.
  m_low = u >= 0.88
  n_low = int(m_low.sum().item())
  if n_low > 0:
    roll[m_low] = torch.empty(n_low, device=device).uniform_(-0.60, 0.60)
    pitch[m_low] = torch.empty(n_low, device=device).uniform_(-0.60, 0.60)
    z_clear[m_low] = torch.empty(n_low, device=device).uniform_(0.24, 0.34)

  # Clear along sloped surface normal so legs/LiDAR never clip into tilted box.
  z = z_surf + z_clear / torch.clamp(torch.cos(theta), min=0.5)
  quat = quat_from_euler_xyz(roll, pitch, yaw)
  root_pose = torch.cat((torch.stack((x, y, z), dim=-1), quat), dim=-1)

  # Mild initial velocity jitter (tumbling residual).
  root_vel = torch.zeros(n, 6, device=device)
  root_vel[:, 0] = torch.empty(n, device=device).uniform_(-0.25, 0.25)
  root_vel[:, 1] = torch.empty(n, device=device).uniform_(-0.25, 0.25)
  root_vel[:, 3] = torch.empty(n, device=device).uniform_(-0.6, 0.6)
  root_vel[:, 4] = torch.empty(n, device=device).uniform_(-0.6, 0.6)

  asset.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

  # Randomize initial joints across realistic fallen configurations (folded / splayed).
  default_q = asset.data.default_joint_pos[env_ids].clone()
  jitter = torch.empty_like(default_q).uniform_(-0.65, 0.65)
  # Extra tucking/splaying variety on 40% of envs.
  m_fold = torch.rand(n, device=device) < 0.40
  if torch.any(m_fold):
    jitter[m_fold, 1::3] = torch.empty(int(m_fold.sum().item()), 4, device=device).uniform_(
      -0.8, 1.0
    )
    jitter[m_fold, 2::3] = torch.empty(int(m_fold.sum().item()), 4, device=device).uniform_(
      -0.85, 0.65
    )
  q_init = default_q + jitter
  soft_limits = asset.data.soft_joint_pos_limits[env_ids]
  q_init = torch.clamp(q_init, soft_limits[..., 0], soft_limits[..., 1])
  dq_init = torch.empty_like(q_init).uniform_(-0.4, 0.4)
  asset.write_joint_state_to_sim(q_init, dq_init, env_ids=env_ids)


def recovery_upright(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Continuous uprightness reward with non-zero gradient from inverted (g_z=+1) to upright (-1)."""
  asset: Entity = env.scene[asset_cfg.name]
  g_z = asset.data.projected_gravity_b[:, 2]
  # Linear progress in [0, 1] everywhere from 180 deg (0.0) -> 90 deg (0.5) -> 0 deg (1.0).
  linear = torch.clamp(0.5 * (1.0 - g_z), 0.0, 1.0)
  # Sharp bonus near true upright (g_z -> -1.0).
  peak = torch.exp(-torch.square((1.0 + g_z) / 0.25))
  env.extras["log"]["Metrics/recovery_gz_mean"] = torch.mean(g_z)
  env.extras["log"]["Metrics/recovery_upright_rate"] = (g_z <= -0.90).float().mean()
  return 0.45 * linear + 0.55 * peak


def recovery_height(
  env: ManagerBasedRlEnv,
  target_height: float = 0.34,
  min_height: float = 0.14,
  sigma: float = 0.065,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Upright-gated base height AGL above local flat or sloped surface."""
  asset: Entity = env.scene[asset_cfg.name]
  g_z = asset.data.projected_gravity_b[:, 2]
  upright_gate = torch.clamp((-g_z - 0.50) / 0.42, 0.0, 1.0)

  pos_w = asset.data.root_link_pos_w
  z_agl = pos_w[:, 2] - _recovery_surface_z(env, pos_w[:, :2])

  linear = torch.clamp((z_agl - min_height) / (target_height - min_height), 0.0, 1.0)
  peak = torch.exp(-torch.square((z_agl - target_height) / sigma))
  above_31 = (z_agl >= 0.31).float()

  env.extras["log"]["Metrics/recovery_z_agl_m"] = torch.mean(z_agl)
  env.extras["log"]["Metrics/recovery_height_ok_rate"] = (
    (z_agl >= 0.31) & (g_z <= -0.90)
  ).float().mean()
  return upright_gate * (0.35 * linear + 0.45 * peak + 0.20 * above_31)


def recovery_feet_stance(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward planting all 4 feet cleanly once rolling upright."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  g_z = asset.data.projected_gravity_b[:, 2]
  upright_gate = torch.clamp((-g_z - 0.55) / 0.35, 0.0, 1.0)
  feet_frac = (sensor.data.found > 0).float().mean(dim=-1)
  all4 = (sensor.data.found > 0).all(dim=-1).float()

  pos_w = asset.data.root_link_pos_w
  z_agl = pos_w[:, 2] - _recovery_surface_z(env, pos_w[:, :2])
  recovered = ((g_z <= -0.90) & (z_agl >= 0.31) & (feet_frac >= 0.75)).float()
  env.extras["log"]["Metrics/recovery_success_rate"] = recovered.mean()
  return upright_gate * (0.65 * feet_frac + 0.35 * all4)


def recovery_nonfoot_contact_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "nonfoot_ground_touch",
  force_threshold: float = 12.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Upright-weighted nonfoot contact penalty: free to brace while rolling, lift off once upright."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    hits = (force_mag > force_threshold).any(dim=-1).float().sum(dim=-1)
  else:
    assert data.found is not None
    hits = (data.found > 0).float().sum(dim=-1)
  g_z = asset.data.projected_gravity_b[:, 2]
  upright_gate = torch.clamp((-g_z - 0.45) / 0.45, 0.0, 1.0)
  return hits * (0.15 + 0.85 * upright_gate)


def recovery_stand_pose(
  env: ManagerBasedRlEnv,
  std: float = 0.45,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward returning smoothly to default standing joint angles once upright."""
  asset: Entity = env.scene[asset_cfg.name]
  g_z = asset.data.projected_gravity_b[:, 2]
  pos_w = asset.data.root_link_pos_w
  z_agl = pos_w[:, 2] - _recovery_surface_z(env, pos_w[:, :2])
  gate = torch.clamp((-g_z - 0.70) / 0.25, 0.0, 1.0) * torch.clamp(
    (z_agl - 0.22) / 0.09, 0.0, 1.0
  )
  q_err = asset.data.joint_pos - asset.data.default_joint_pos
  return gate * torch.exp(-torch.mean(torch.square(q_err / std), dim=-1))


def recovery_calm(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward settling calmly with minimal drift/jitter once standing upright."""
  asset: Entity = env.scene[asset_cfg.name]
  g_z = asset.data.projected_gravity_b[:, 2]
  pos_w = asset.data.root_link_pos_w
  z_agl = pos_w[:, 2] - _recovery_surface_z(env, pos_w[:, :2])
  gate = ((g_z <= -0.88) & (z_agl >= 0.30)).float()
  v_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_w), dim=-1)
  w_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b), dim=-1)
  dq_sq = torch.mean(torch.square(asset.data.joint_vel), dim=-1)
  return gate * torch.exp(-v_sq / 0.35 - w_sq / 1.0 - dq_sq / 4.0)


def recovery_joint_vel_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Mild joint velocity regularization for hardware-safe self-righting speeds."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.joint_vel), dim=-1)


# ---------------------------------------------------------------------------
# 2. Precision Stair (18-30 cm) & Steep Slope / Berm (15-25 deg) Climb (234D)
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class StraightStairClimbTerrainCfg(SubTerrainCfg):
  """Continuous straight ascending/descending staircase corridor (no flat pit to circle in).

  Starts with a launch pad at x=0..pad_len, immediately followed by consecutive stairs
  along +X spanning 12..30 cm risers and 28..40 cm treads.
  """

  step_height_range: tuple[float, float] = (0.16, 0.30)
  step_width: float = 0.36
  descending: bool = False
  pad_len: float = 1.40
  tail_margin: float = 1.60
  max_steps: int | None = None
  spawn_back_offset: float = 0.55

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    sx, sy = self.size
    y_c = 0.5 * sy
    step_h = self.step_height_range[0] + difficulty * (
      self.step_height_range[1] - self.step_height_range[0]
    )
    geoms: list[TerrainGeometry] = []

    pad_len = self.pad_len
    n_steps = max(4, int((sx - pad_len - self.tail_margin) / self.step_width))
    if self.max_steps is not None:
      n_steps = min(self.max_steps, n_steps)
    total_h = n_steps * step_h
    spawn_x = max(0.85, pad_len - self.spawn_back_offset)

    if not self.descending:
      # Approach floor strictly inside [0, pad_len], top at z=0.
      g_pad = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.5 * pad_len, y_c, -0.20),
        size=(0.5 * pad_len, 0.5 * sy, 0.20),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_pad, color=(0.34, 0.38, 0.44, 1.0)))
      for k in range(n_steps):
        h = (k + 1) * step_h
        x_c = pad_len + (k + 0.5) * self.step_width
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=(x_c, y_c, 0.5 * h - 0.10),
          size=(0.5 * self.step_width, 0.5 * sy, 0.5 * h + 0.10),
          group=0,
        )
        shade = 0.28 + 0.04 * (k % 3)
        geoms.append(TerrainGeometry(geom=g, color=(shade, 0.44 + 0.02 * k, 0.56, 1.0)))
      top_x0 = pad_len + n_steps * self.step_width
      top_len = max(0.8, sx - top_x0)
      g_top = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(top_x0 + 0.5 * top_len, y_c, 0.5 * total_h - 0.10),
        size=(0.5 * top_len, 0.5 * sy, 0.5 * total_h + 0.10),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_top, color=(0.24, 0.56, 0.38, 1.0)))
      origin = np.array([spawn_x, y_c, 0.0], dtype=np.float64)
    else:
      # Top launch pad strictly inside [0, pad_len] (top at z = total_h), descending along +X.
      g_pad = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.5 * pad_len, y_c, 0.5 * total_h - 0.10),
        size=(0.5 * pad_len, 0.5 * sy, 0.5 * total_h + 0.10),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_pad, color=(0.24, 0.56, 0.38, 1.0)))
      for k in range(n_steps):
        h = max(0.05, total_h - (k + 1) * step_h)
        x_c = pad_len + (k + 0.5) * self.step_width
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=(x_c, y_c, 0.5 * h - 0.10),
          size=(0.5 * self.step_width, 0.5 * sy, 0.5 * h + 0.10),
          group=0,
        )
        shade = 0.30 + 0.04 * (k % 3)
        geoms.append(TerrainGeometry(geom=g, color=(shade, 0.42, 0.54, 1.0)))
      bot_x0 = pad_len + n_steps * self.step_width
      bot_len = max(0.8, sx - bot_x0)
      g_bot = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(bot_x0 + 0.5 * bot_len, y_c, -0.20),
        size=(0.5 * bot_len, 0.5 * sy, 0.20),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_bot, color=(0.34, 0.38, 0.44, 1.0)))
      origin = np.array([spawn_x, y_c, total_h], dtype=np.float64)

    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class StairBridgeTerrainCfg(SubTerrainCfg):
  """Up-and-over stair bridge corridor strictly inside [0, sx]: pad -> up -> deck -> down -> exit."""

  step_height_range: tuple[float, float] = (0.14, 0.26)
  step_width: float = 0.34
  num_steps_per_side: int = 5
  deck_len: float = 1.40
  pad_len: float = 3.20

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    sx, sy = self.size
    y_c = 0.5 * sy
    step_h = self.step_height_range[0] + difficulty * (
      self.step_height_range[1] - self.step_height_range[0]
    )
    n_steps = self.num_steps_per_side
    top_h = n_steps * step_h
    geoms: list[TerrainGeometry] = []

    pad_len = self.pad_len
    spawn_x = max(0.85, pad_len - 0.55)

    # Approach pad strictly inside [0, pad_len].
    g_pad = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(0.5 * pad_len, y_c, -0.20),
      size=(0.5 * pad_len, 0.5 * sy, 0.20),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_pad, color=(0.34, 0.38, 0.44, 1.0)))

    # Ascending steps.
    for k in range(n_steps):
      h = (k + 1) * step_h
      x_c = pad_len + (k + 0.5) * self.step_width
      g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(x_c, y_c, 0.5 * h - 0.10),
        size=(0.5 * self.step_width, 0.5 * sy, 0.5 * h + 0.10),
        group=0,
      )
      shade = 0.28 + 0.04 * (k % 3)
      geoms.append(TerrainGeometry(geom=g, color=(shade, 0.46 + 0.02 * k, 0.56, 1.0)))

    # Flat top bridge deck.
    deck_x0 = pad_len + n_steps * self.step_width
    g_deck = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(deck_x0 + 0.5 * self.deck_len, y_c, 0.5 * top_h - 0.10),
      size=(0.5 * self.deck_len, 0.5 * sy, 0.5 * top_h + 0.10),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_deck, color=(0.24, 0.56, 0.38, 1.0)))

    # Descending steps.
    dn_x0 = deck_x0 + self.deck_len
    for k in range(n_steps - 1):
      h = max(0.05, top_h - (k + 1) * step_h)
      x_c = dn_x0 + (k + 0.5) * self.step_width
      g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(x_c, y_c, 0.5 * h - 0.10),
        size=(0.5 * self.step_width, 0.5 * sy, 0.5 * h + 0.10),
        group=0,
      )
      shade = 0.30 + 0.04 * (k % 3)
      geoms.append(TerrainGeometry(geom=g, color=(shade, 0.42, 0.54, 1.0)))

    # Exit landing pad strictly inside [exit_x0, sx].
    exit_x0 = dn_x0 + (n_steps - 1) * self.step_width
    exit_len = max(1.0, sx - exit_x0)
    g_exit = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(exit_x0 + 0.5 * exit_len, y_c, -0.20),
      size=(0.5 * exit_len, 0.5 * sy, 0.20),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_exit, color=(0.34, 0.38, 0.44, 1.0)))

    origin = np.array([spawn_x, y_c, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class StraightRampBermTerrainCfg(SubTerrainCfg):
  """Continuous straight steep ramp / berm corridor strictly inside [0, sx]."""

  slope_deg_range: tuple[float, float] = (14.0, 26.5)
  descending: bool = False
  pad_len: float = 1.30
  tail_margin: float = 1.50
  max_ramp_run: float | None = None

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    sx, sy = self.size
    y_c = 0.5 * sy
    deg = self.slope_deg_range[0] + difficulty * (
      self.slope_deg_range[1] - self.slope_deg_range[0]
    )
    theta = math.radians(deg)
    geoms: list[TerrainGeometry] = []

    pad_len = self.pad_len
    ramp_run = sx - pad_len - self.tail_margin
    if self.max_ramp_run is not None:
      ramp_run = min(self.max_ramp_run, ramp_run)
    ramp_len = ramp_run / math.cos(theta)
    top_h = ramp_run * math.tan(theta)
    thick = 0.32
    spawn_x = max(0.80, pad_len - 0.50)

    if not self.descending:
      g_pad = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.5 * pad_len, y_c, -0.20),
        size=(0.5 * pad_len, 0.5 * sy, 0.20),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_pad, color=(0.34, 0.38, 0.44, 1.0)))
      q_up = (math.cos(-0.5 * theta), 0.0, math.sin(-0.5 * theta), 0.0)
      mid_x = pad_len + 0.5 * ramp_run
      mid_z = 0.5 * top_h
      g_ramp = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(mid_x + 0.5 * thick * math.sin(theta), y_c, mid_z - 0.5 * thick * math.cos(theta)),
        quat=q_up,
        size=(0.5 * ramp_len, 0.5 * sy, 0.5 * thick),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_ramp, color=(0.32, 0.48, 0.62, 1.0)))
      top_x0 = pad_len + ramp_run
      top_len = max(0.8, sx - top_x0)
      g_top = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(top_x0 + 0.5 * top_len, y_c, top_h - 0.20),
        size=(0.5 * top_len, 0.5 * sy, 0.20),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_top, color=(0.24, 0.56, 0.38, 1.0)))
      origin = np.array([spawn_x, y_c, 0.0], dtype=np.float64)
    else:
      g_pad = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.5 * pad_len, y_c, top_h - 0.20),
        size=(0.5 * pad_len, 0.5 * sy, 0.20),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_pad, color=(0.24, 0.56, 0.38, 1.0)))
      q_dn = (math.cos(0.5 * theta), 0.0, math.sin(0.5 * theta), 0.0)
      mid_x = pad_len + 0.5 * ramp_run
      mid_z = 0.5 * top_h
      g_ramp = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(mid_x - 0.5 * thick * math.sin(theta), y_c, mid_z - 0.5 * thick * math.cos(theta)),
        quat=q_dn,
        size=(0.5 * ramp_len, 0.5 * sy, 0.5 * thick),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_ramp, color=(0.36, 0.44, 0.58, 1.0)))
      bot_x0 = pad_len + ramp_run
      bot_len = max(0.8, sx - bot_x0)
      g_bot = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(bot_x0 + 0.5 * bot_len, y_c, -0.20),
        size=(0.5 * bot_len, 0.5 * sy, 0.20),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_bot, color=(0.34, 0.38, 0.44, 1.0)))
      origin = np.array([spawn_x, y_c, top_h], dtype=np.float64)

    return TerrainOutput(origin=origin, geometries=geoms)


def make_as2_climb_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Build 6-row curriculum corridor generator for 12->30 cm stairs & 15->26.5 deg ramps."""
  return TerrainGeneratorCfg(
    size=(7.5, 4.0),
    border_width=2.0,
    num_rows=6 if not play else 3,
    num_cols=10 if not play else 5,
    curriculum=not play,
    sub_terrains={
      "stairs_up_36": StraightStairClimbTerrainCfg(
        proportion=0.40,
        step_height_range=(0.12, 0.30),
        step_width=0.36,
        descending=False,
      ),
      "stairs_up_32": StraightStairClimbTerrainCfg(
        proportion=0.20,
        step_height_range=(0.12, 0.28),
        step_width=0.32,
        descending=False,
      ),
      "stairs_down": StraightStairClimbTerrainCfg(
        proportion=0.10,
        step_height_range=(0.12, 0.26),
        step_width=0.36,
        descending=True,
      ),
      "ramp_up": StraightRampBermTerrainCfg(
        proportion=0.20,
        slope_deg_range=(15.0, 26.5),
        descending=False,
      ),
      "ramp_down": StraightRampBermTerrainCfg(
        proportion=0.10,
        slope_deg_range=(15.0, 25.0),
        descending=True,
      ),
    },
    add_lights=True,
  )


def climb_corridor_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Promote envs up the 12->30 cm stair & 15->26.5 deg ramp ladder on >= 2.2 m +X climb."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  dx = asset.data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
  move_up = dx > 2.2
  move_down = (dx < 0.7) & (~move_up)
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)
  terrain.update_env_origins(env_ids, move_up, move_down)
  return torch.mean(terrain.terrain_levels.float())


def track_linear_velocity_climb(
  env: ManagerBasedRlEnv,
  std: float = 0.40,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Yaw-locked horizontal velocity tracking without penalizing vertical climb v_z.

  Gating by ``yaw_ok = exp(-(w_z - cmd_vyaw)^2 / 0.35^2)`` completely eliminates
  yaw-dodging at stair/ramp edges while preserving full (vx, vy, vyaw) tracking.
  """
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
  xy_err_sq = torch.square(command[:, 0] - v_fwd) + torch.square(command[:, 1] - v_left)

  # Strict yaw-rate fidelity gate: dodging stairs by spinning kills velocity reward!
  wz_err_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2] - command[:, 2])
  yaw_ok = torch.exp(-wz_err_sq / (0.35**2))

  # Anti-stall directional progress.
  cmd_xy = command[:, :2]
  cmd_speed = torch.norm(cmd_xy, dim=-1)
  cmd_dir = cmd_xy / torch.clamp(cmd_speed.unsqueeze(-1), min=1e-6)
  v_along = v_fwd * cmd_dir[:, 0] + v_left * cmd_dir[:, 1]
  moving = (cmd_speed > 0.15).float()
  progress_ratio = torch.clamp(v_along / torch.clamp(cmd_speed, min=0.25), -0.5, 1.15)
  stall_pen = moving * torch.clamp(0.45 - progress_ratio, min=0.0)

  z_gain = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] - 0.32
  env.extras["log"]["Metrics/climb_vx_mean"] = torch.mean(v_fwd)
  env.extras["log"]["Metrics/climb_vel_err_mean"] = torch.mean(
    torch.sqrt(xy_err_sq + 1e-8)
  )
  env.extras["log"]["Metrics/climb_z_gain_m"] = torch.mean(z_gain)
  return yaw_ok * (torch.exp(-xy_err_sq / (std**2)) + 0.60 * moving * progress_ratio) - 0.90 * stall_pen


def climb_upward_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward positive vertical climb rate when actively moving forward without yaw-dodging."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  cmd_speed = torch.norm(command[:, :2], dim=-1)
  moving = (cmd_speed > 0.15).float()
  wz_err_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2] - command[:, 2])
  yaw_ok = torch.exp(-wz_err_sq / (0.40**2))
  vz_up = torch.clamp(asset.data.root_link_lin_vel_w[:, 2], 0.0, 0.7)
  return moving * yaw_ok * vz_up


def climb_roll_and_excess_pitch_l2(
  env: ManagerBasedRlEnv,
  free_pitch_deg: float = 28.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Strongly penalize roll while permitting natural body pitch up to ~28 deg on steep ramps/stairs."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  roll_sq = torch.square(g[:, 1])
  pitch_excess = torch.clamp(
    torch.abs(g[:, 0]) - math.sin(math.radians(free_pitch_deg)), min=0.0
  )
  return 2.0 * roll_sq + 2.0 * torch.square(pitch_excess)


def climb_base_clearance(
  env: ManagerBasedRlEnv,
  target_height: float = 0.34,
  sigma: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep healthy base height above the mean foot elevation on stairs and 25 deg ramps."""
  asset: Entity = env.scene[asset_cfg.name]
  foot_z_mean = asset.data.site_pos_w[:, asset_cfg.site_ids, 2].mean(dim=-1)
  rel_z = asset.data.root_link_pos_w[:, 2] - foot_z_mean
  env.extras["log"]["Metrics/climb_rel_z_m"] = torch.mean(rel_z)
  return torch.exp(-torch.square((rel_z - target_height) / sigma))


def climb_nonfoot_contact_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "nonfoot_ground_touch",
  force_threshold: float = 15.0,
) -> torch.Tensor:
  """Smoothly penalize shins/thighs/belly scraping stair risers without brittle termination."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    return (force_mag > force_threshold).any(dim=-1).float().sum(dim=-1)
  assert data.found is not None
  return (data.found > 0).float().sum(dim=-1)


# ---------------------------------------------------------------------------
# 3. Smooth Bidirectional Stair & Steep-Slope Climb V2 (234D)
# ---------------------------------------------------------------------------


def make_as2_climb_v2_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Bidirectional full-envelope terrain grid for smooth AS2 Climb V2.

  Uses ``curriculum=False`` across 6 difficulty rows (27->30 cm high-riser ascending stairs,
  18->26 cm standard ascending stairs, 16->24 cm descending stairs, up-and-over stair
  bridges, and 16->25.5 deg ramps) so every training batch practices the full height/slope
  envelope simultaneously without negative-vx reverse/standstill curriculum demotion traps.
  """
  return TerrainGeneratorCfg(
    size=(12.0, 4.5),
    border_width=2.0,
    num_rows=6 if not play else 3,
    num_cols=12 if not play else 6,
    curriculum=False,
    sub_terrains={
      "stairs_up_30": StraightStairClimbTerrainCfg(
        proportion=0.22,
        step_height_range=(0.27, 0.30),
        step_width=0.34,
        descending=False,
        pad_len=2.80,
        tail_margin=2.20,
        max_steps=8,
        spawn_back_offset=0.38,
      ),
      "stairs_up_20_26": StraightStairClimbTerrainCfg(
        proportion=0.22,
        step_height_range=(0.18, 0.26),
        step_width=0.34,
        descending=False,
        pad_len=2.80,
        tail_margin=2.20,
        max_steps=8,
        spawn_back_offset=0.38,
      ),
      "stairs_down_34": StraightStairClimbTerrainCfg(
        proportion=0.22,
        step_height_range=(0.16, 0.24),
        step_width=0.34,
        descending=True,
        pad_len=2.80,
        tail_margin=2.20,
        max_steps=8,
        spawn_back_offset=0.38,
      ),
      "stair_bridge": StairBridgeTerrainCfg(
        proportion=0.14,
        step_height_range=(0.16, 0.24),
        step_width=0.34,
        num_steps_per_side=5,
        deck_len=1.40,
        pad_len=2.80,
      ),
      "ramp_up": StraightRampBermTerrainCfg(
        proportion=0.10,
        slope_deg_range=(16.0, 25.5),
        descending=False,
        pad_len=2.80,
        tail_margin=2.00,
        max_ramp_run=5.0,
      ),
      "ramp_down": StraightRampBermTerrainCfg(
        proportion=0.10,
        slope_deg_range=(16.0, 25.5),
        descending=True,
        pad_len=2.80,
        tail_margin=2.00,
        max_ramp_run=5.0,
      ),
    },
    add_lights=True,
  )


def climb_v2_corridor_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Promote bidirectional climb envs on clean traversal/survival; demote only on early fall."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  dx = asset.data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
  survived = env.episode_length_buf[env_ids] >= int(0.88 * env.max_episode_length)
  move_up = (dx > 1.2) | (survived & (dx > 0.5))
  early_term = env.episode_length_buf[env_ids] < int(0.85 * env.max_episode_length)
  move_down = early_term & (dx < 0.4) & (~move_up)
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)
  terrain.update_env_origins(env_ids, move_up, move_down)
  return torch.mean(terrain.terrain_levels.float())


def track_linear_velocity_climb_v2(
  env: ManagerBasedRlEnv,
  std_tight: float = 0.28,
  std_wide: float = 0.42,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Clean bidirectional terrain-slope horizontal velocity tracking (no upward-only +Z bribe).

  Tracks forward, reverse, lateral, and standstill commands smoothly across ascending/descending
  stairs and 14-25 deg ramps without penalizing natural vertical velocity v_z. Strong
  bidirectional anti-stall prevents freezing at stair edges.
  """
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
  xy_err_sq = torch.square(command[:, 0] - v_fwd) + torch.square(command[:, 1] - v_left)

  # Yaw-rate fidelity gate prevents yaw-dodging stairs while keeping turning crisp.
  wz_err_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2] - command[:, 2])
  yaw_ok = torch.exp(-wz_err_sq / (0.34**2))

  # Strong bidirectional directional progress (works symmetrically for +vx, -vx, and lateral).
  cmd_xy = command[:, :2]
  cmd_speed = torch.norm(cmd_xy, dim=-1)
  cmd_dir = cmd_xy / torch.clamp(cmd_speed.unsqueeze(-1), min=1e-6)
  v_along = v_fwd * cmd_dir[:, 0] + v_left * cmd_dir[:, 1]
  moving = (cmd_speed > 0.12).float()
  standing = ((cmd_speed + torch.abs(command[:, 2])) <= 0.10).float()
  progress_ratio = torch.clamp(v_along / torch.clamp(cmd_speed, min=0.20), -0.5, 1.15)
  stall_pen = moving * torch.clamp(0.70 - progress_ratio, min=0.0)
  stand_drift_pen = standing * (torch.square(v_fwd) + torch.square(v_left))

  z_gain = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] - 0.32
  env.extras["log"]["Metrics/climb_v2_vx_mean"] = torch.mean(v_fwd)
  env.extras["log"]["Metrics/climb_v2_vel_err_mean"] = torch.mean(
    torch.sqrt(xy_err_sq + 1e-8)
  )
  env.extras["log"]["Metrics/climb_v2_z_gain_m"] = torch.mean(z_gain)

  kernel = 0.75 * torch.exp(-xy_err_sq / (std_tight**2)) + 0.25 * torch.exp(
    -xy_err_sq / (std_wide**2)
  )
  return yaw_ok * (kernel + 0.75 * moving * progress_ratio) - 1.80 * stall_pen - 4.0 * stand_drift_pen


def climb_v2_feet_stumble(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  ratio: float = 2.0,
  min_xy_force_n: float = 8.0,
) -> torch.Tensor:
  """Penalize horizontal foot riser kicks where ||F_xy|| > ratio * |F_z| (world frame)."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  force = sensor.data.force  # [B, 4, 3] in global frame (reduce="netforce")
  f_xy = torch.norm(force[..., :2], dim=-1)
  f_z = torch.abs(force[..., 2])
  active = (f_xy > min_xy_force_n).float()
  stumble_hit = ((f_xy > ratio * f_z) & (f_xy > min_xy_force_n)).float()
  excess = torch.clamp((f_xy - ratio * f_z) / 30.0, 0.0, 2.0) * active
  env.extras["log"]["Metrics/climb_v2_stumble_rate"] = stumble_hit.any(dim=-1).float().mean()
  return torch.sum(0.5 * stumble_hit + 0.5 * excess, dim=-1)


def climb_v2_standstill_calm(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  command_threshold: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward rock-steady mid-staircase stop-hold and penalize drift when commanded velocity is zero."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  total_cmd = torch.norm(command[:, :2], dim=-1) + torch.abs(command[:, 2])
  standing = (total_cmd <= command_threshold).float()
  v_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_w), dim=-1)
  w_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b), dim=-1)
  dq_sq = torch.mean(torch.square(asset.data.joint_vel), dim=-1)
  return standing * (
    torch.exp(-v_sq / 0.03 - w_sq / 0.15 - dq_sq / 0.8) - 1.5 * v_sq - 0.3 * w_sq
  )


def climb_v2_torque_headroom(
  env: ManagerBasedRlEnv,
  margin: float = 0.60,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Strong soft-hinge penalty on actuator torques exceeding ``margin`` fraction of [60, 60, 90] N·m."""
  asset: Entity = env.scene[asset_cfg.name]
  if not hasattr(env, "_climb_v2_effort_limits"):
    limits = [
      90.0 if "calf" in name else 60.0 for name in asset.actuator_names
    ]
    env._climb_v2_effort_limits = torch.tensor(
      limits, device=env.device, dtype=torch.float32
    ).unsqueeze(0)
  frac = torch.abs(asset.data.actuator_force) / env._climb_v2_effort_limits
  peak_frac = torch.max(frac, dim=-1).values
  env.extras["log"]["Metrics/climb_v2_peak_torque_frac"] = torch.mean(peak_frac)
  excess = torch.clamp(frac - margin, min=0.0)
  peak_excess = torch.clamp(peak_frac - (margin + 0.08), min=0.0)
  return torch.sum(torch.square(excess), dim=-1) + 4.0 * torch.square(peak_excess)


def climb_v2_action_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize extreme raw policy action spikes (|a| > 3.6 -> joint-stop torque slams)."""
  act = env.action_manager.action
  excess = torch.clamp(torch.abs(act) - 3.6, min=0.0)
  return 0.05 * torch.sum(torch.square(act), dim=-1) + 2.0 * torch.sum(
    torch.square(excess), dim=-1
  )
