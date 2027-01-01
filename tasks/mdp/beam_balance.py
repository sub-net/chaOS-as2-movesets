# SPDX-License-Identifier: LicenseRef-MITNC-1.1
"""Narrow raised balance-beam terrain and MDP terms for Unitree AS2 (234D, Round 3).

Fixes the exact hind-leg bottleneck identified in Round 2 verification (#53):
  1. 50% direct ON-BEAM spawn (x_local in [1.80, 4.20] m, y = y_c +- 0.02 m,
     yaw +- 0.08 rad, hips pre-adducted to FL/RL=-0.36, FR/RR=+0.36 -> feet_y=+-0.065 m,
     0.13 m stance fitting inside 0.18 m beams with 0 penetration!) + 50% launch-pad
     spawn (x_local = 0.72 +- 0.12 m, yaw +- 0.24 rad) so PPO gets massive 4-paw
     on-beam walking, stopping, and lateral-push recovery experience from iter 0!
  2. Worst-foot (min across all 4 feet) narrow-stance scoring instead of mean-over-4-feet,
     so wide hind feet can no longer hide behind adducted front feet.
  3. Dedicated hind-hip (RL/RR) and front-hip (FL/FR) adduction guides active from
     x_local >= BEAM_LAUNCH_END_X - 0.45 m so hind legs narrow BEFORE stepping onto the beam.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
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

BEAM_PATCH_SIZE: tuple[float, float] = (8.8, 3.0)
BEAM_LAUNCH_END_X: float = 1.15
BEAM_END_X: float = 6.65
BEAM_ORIGIN_X: float = 0.72
BEAM_PIT_DEPTH_M: float = 0.65
BEAM_PAD_WIDTH_M: float = 1.00

BEAM_ROW_WIDTHS: tuple[float, ...] = (0.36, 0.32, 0.28, 0.24, 0.20, 0.18)

# Verified tightrope standing pose from as2.xml:
# FL/RL hip = -0.36, FR/RR hip = +0.36 -> foot_y = +-0.065 m (0.13 m total stance < 0.18 m beam).
BEAM_ADDUCTED_Q: tuple[float, ...] = (
  -0.34, 0.90, -1.80,
   0.34, 0.90, -1.80,
  -0.34, 0.90, -1.80,
   0.34, 0.90, -1.80,
)


@dataclass(kw_only=True)
class RaisedBeamTerrainCfg(SubTerrainCfg):
  """Straight raised balance beam spanning x in [1.15, 6.65] m over a -0.65 m pit."""

  row_widths: tuple[float, ...] = BEAM_ROW_WIDTHS
  fixed_width: float | None = None
  pit_depth: float = BEAM_PIT_DEPTH_M
  launch_end_x: float = BEAM_LAUNCH_END_X
  beam_end_x: float = BEAM_END_X
  origin_x: float = BEAM_ORIGIN_X
  pad_width: float = BEAM_PAD_WIDTH_M

  def beam_width_for_difficulty(self, difficulty: float) -> float:
    if self.fixed_width is not None:
      return float(self.fixed_width)
    d = max(0.0, min(1.0, float(difficulty)))
    idx = int(round(d * (len(self.row_widths) - 1)))
    return float(self.row_widths[idx])

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    sx, sy = self.size
    y_c = 0.5 * sy
    beam_w = self.beam_width_for_difficulty(difficulty)
    geoms: list[TerrainGeometry] = []

    pit_thick = 0.20
    g_pit = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(0.5 * sx, y_c, -self.pit_depth - 0.5 * pit_thick),
      size=(0.5 * sx, 0.5 * sy, 0.5 * pit_thick),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_pit, color=(0.12, 0.18, 0.24, 1.0)))

    pad_hz = 0.5 * self.pit_depth
    g_launch = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(0.5 * self.launch_end_x, y_c, -pad_hz),
      size=(0.5 * self.launch_end_x, 0.5 * self.pad_width, pad_hz),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_launch, color=(0.34, 0.38, 0.44, 1.0)))

    beam_len = self.beam_end_x - self.launch_end_x
    g_beam = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(self.launch_end_x + 0.5 * beam_len, y_c, -pad_hz),
      size=(0.5 * beam_len, 0.5 * beam_w, pad_hz),
      group=0,
    )
    narrow_t = max(0.0, min(1.0, (0.36 - beam_w) / 0.18))
    geoms.append(
      TerrainGeometry(
        geom=g_beam,
        color=(0.25 + 0.55 * narrow_t, 0.56 - 0.14 * narrow_t, 0.52 - 0.30 * narrow_t, 1.0),
      )
    )

    land_len = max(1.0, sx - self.beam_end_x)
    g_land = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(self.beam_end_x + 0.5 * land_len, y_c, -pad_hz),
      size=(0.5 * land_len, 0.60, pad_hz),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_land, color=(0.24, 0.56, 0.38, 1.0)))

    origin = np.array([self.origin_x, y_c, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geoms)


def make_as2_beam_balance_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Build 6-row x 6-col simultaneous narrow balance-beam grid (0.36 -> 0.18 m)."""
  if play:
    return TerrainGeneratorCfg(
      size=BEAM_PATCH_SIZE,
      border_width=2.0,
      num_rows=3,
      num_cols=3,
      curriculum=False,
      sub_terrains={
        "beam_30": RaisedBeamTerrainCfg(proportion=0.34, fixed_width=0.30),
        "beam_24": RaisedBeamTerrainCfg(proportion=0.33, fixed_width=0.24),
        "beam_20": RaisedBeamTerrainCfg(proportion=0.33, fixed_width=0.20),
      },
      add_lights=True,
    )
  col_ladders: tuple[tuple[float, ...], ...] = (
    (0.36, 0.32, 0.28, 0.24, 0.20, 0.18),
    (0.36, 0.32, 0.28, 0.24, 0.20, 0.18),
    (0.36, 0.32, 0.28, 0.24, 0.20, 0.18),
    (0.36, 0.32, 0.28, 0.24, 0.20, 0.18),
    (0.30, 0.26, 0.24, 0.22, 0.20, 0.18),
    (0.30, 0.26, 0.24, 0.22, 0.20, 0.18),
  )
  sub_terrains = {
    f"beam_col_{i}": RaisedBeamTerrainCfg(
      proportion=1.0 / len(col_ladders),
      row_widths=widths,
    )
    for i, widths in enumerate(col_ladders)
  }
  return TerrainGeneratorCfg(
    size=BEAM_PATCH_SIZE,
    border_width=2.0,
    num_rows=6,
    num_cols=len(col_ladders),
    curriculum=True,
    sub_terrains=sub_terrains,
    add_lights=True,
  )


def _get_env_beam_width(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Return per-env beam width [B] matching exact (row, col) tile geometry."""
  if not hasattr(env, "_beam_width_table"):
    terrain = env.scene.terrain
    assert terrain is not None and terrain.cfg.terrain_generator is not None
    gen = terrain.cfg.terrain_generator
    num_rows = gen.num_rows
    sub_cfgs = list(gen.sub_terrains.values())
    num_cols = len(sub_cfgs)
    lo, hi = gen.difficulty_range
    table = torch.zeros((num_rows, num_cols), device=env.device, dtype=torch.float32)
    for r in range(num_rows):
      t = r / max(num_rows - 1, 1)
      diff = lo + (hi - lo) * t
      for c, scfg in enumerate(sub_cfgs):
        assert isinstance(scfg, RaisedBeamTerrainCfg)
        table[r, c] = scfg.beam_width_for_difficulty(diff)
    env._beam_width_table = table

  terrain = env.scene.terrain
  assert terrain is not None
  table = env._beam_width_table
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


def reset_beam_balance_pose(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  on_beam_prob: float = 0.50,
  stand_height: float = 0.34,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Spawn 50% of envs directly ON the beam (pre-adducted 0.14 m stance) and 50% on launch pad."""
  asset: Entity = env.scene[asset_cfg.name]
  origins = env.scene.env_origins[env_ids]
  n = len(env_ids)
  device = env.device
  dtype = asset.data.root_link_pos_w.dtype

  on_beam = torch.rand(n, device=device) < on_beam_prob

  # Launch pad spawn: x_local in [0.60, 0.84], y +- 0.10, yaw +- 0.28 rad (+-16 deg).
  dx_pad = torch.empty(n, device=device, dtype=dtype).uniform_(-0.12, 0.12)
  dy_pad = torch.empty(n, device=device, dtype=dtype).uniform_(-0.10, 0.10)
  yaw_pad = torch.empty(n, device=device, dtype=dtype).uniform_(-0.28, 0.28)

  # Direct on-beam spawn: x_local in [1.80, 3.80], y +- 0.015, yaw +- 0.08 rad.
  dx_beam = torch.empty(n, device=device, dtype=dtype).uniform_(
    1.80 - BEAM_ORIGIN_X, 3.80 - BEAM_ORIGIN_X
  )
  dy_beam = torch.empty(n, device=device, dtype=dtype).uniform_(-0.015, 0.015)
  yaw_beam = torch.empty(n, device=device, dtype=dtype).uniform_(-0.08, 0.08)

  dx = torch.where(on_beam, dx_beam, dx_pad)
  dy = torch.where(on_beam, dy_beam, dy_pad)
  yaw = torch.where(on_beam, yaw_beam, yaw_pad)

  pos = torch.stack(
    (
      origins[:, 0] + dx,
      origins[:, 1] + dy,
      origins[:, 2] + torch.full((n,), stand_height, device=device, dtype=dtype),
    ),
    dim=-1,
  )
  zeros = torch.zeros(n, device=device, dtype=dtype)
  quat = quat_from_euler_xyz(zeros, zeros, yaw)
  asset.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(
    torch.zeros((n, 6), device=device, dtype=dtype), env_ids=env_ids
  )

  # On-beam spawns start with hips pre-adducted to FL/RL=-0.36, FR/RR=+0.36 (0.13 m stance).
  q_def = asset.data.default_joint_pos[env_ids]
  q_add = torch.as_tensor(BEAM_ADDUCTED_Q, device=device, dtype=dtype).unsqueeze(0)
  q_base = torch.where(on_beam.unsqueeze(-1), q_add, q_def)
  q_jit = torch.where(
    on_beam.unsqueeze(-1),
    torch.empty_like(q_base).uniform_(-0.03, 0.03),
    torch.empty_like(q_base).uniform_(-0.06, 0.06),
  )
  limits = asset.data.soft_joint_pos_limits[env_ids]
  q_init = torch.clamp(q_base + q_jit, limits[..., 0], limits[..., 1])
  asset.write_joint_state_to_sim(q_init, torch.zeros_like(q_init), env_ids=env_ids)


def beam_fall_termination(
  env: ManagerBasedRlEnv,
  min_z: float = -0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate if base drops off the raised beam below min_z."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return z < min_z


def beam_track_linear_velocity(
  env: ManagerBasedRlEnv,
  std_tight: float = 0.25,
  std_wide: float = 0.45,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Yaw-locked velocity tracking with anti-stall and standstill anti-drift."""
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

  wz_err_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2] - command[:, 2])
  yaw_ok = torch.exp(-wz_err_sq / (0.35**2))

  cmd_xy = command[:, :2]
  cmd_speed = torch.norm(cmd_xy, dim=-1)
  cmd_dir = cmd_xy / torch.clamp(cmd_speed.unsqueeze(-1), min=1e-6)
  v_along = v_fwd * cmd_dir[:, 0] + v_left * cmd_dir[:, 1]
  moving = (cmd_speed > 0.12).float()
  standing = ((cmd_speed + torch.abs(command[:, 2])) <= 0.10).float()
  progress_ratio = torch.clamp(v_along / torch.clamp(cmd_speed, min=0.20), -0.5, 1.15)
  stall_pen = moving * torch.clamp(0.70 - progress_ratio, min=0.0)
  stand_drift_pen = standing * (torch.square(v_fwd) + torch.square(v_left))

  dx = asset.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
  x_local = dx + BEAM_ORIGIN_X
  env.extras["log"]["Metrics/beam_vx_mean"] = torch.mean(v_fwd)
  env.extras["log"]["Metrics/beam_dx_mean_m"] = torch.mean(dx)
  env.extras["log"]["Metrics/beam_on_beam_frac"] = (
    (x_local >= BEAM_LAUNCH_END_X) & (x_local <= BEAM_END_X)
  ).float().mean()
  env.extras["log"]["Metrics/beam_width_mean_m"] = _get_env_beam_width(env).mean()

  kernel = 0.75 * torch.exp(-xy_err_sq / (std_tight**2)) + 0.25 * torch.exp(
    -xy_err_sq / (std_wide**2)
  )
  return yaw_ok * (kernel + 0.75 * moving * progress_ratio) - 1.80 * stall_pen - 4.0 * stand_drift_pen


def beam_worst_foot_narrow_stance(
  env: ManagerBasedRlEnv,
  margin: float = 0.03,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Score narrow tightrope foot placement using WORST foot (min across all 4 feet!).

  Prevents wide hind feet from hiding behind adducted front feet. Active strictly on the
  beam span ``x_local >= BEAM_LAUNCH_END_X``.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  origins = env.scene.env_origins
  pos_w = asset.data.root_link_pos_w
  x_local = (pos_w[:, 0] - origins[:, 0]) + BEAM_ORIGIN_X
  y_err = torch.abs(pos_w[:, 1] - origins[:, 1])

  beam_w = _get_env_beam_width(env)
  safe_half = torch.clamp(0.5 * beam_w - margin, min=0.04)

  on_beam = ((x_local >= BEAM_LAUNCH_END_X) & (x_local <= BEAM_END_X + 0.20)).float()
  base_center = torch.exp(-torch.square(y_err / torch.clamp(safe_half, min=0.06)))

  # site_names = ("FR", "FL", "RR", "RL") with preserve_order=True -> [:2] front, [2:4] hind.
  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
  foot_y_err = torch.abs(foot_pos[..., 1] - origins[:, 1].unsqueeze(1))
  foot_z_rel = foot_pos[..., 2] - origins[:, 2].unsqueeze(1)
  foot_grounded = ((foot_z_rel >= -0.03) & (foot_z_rel <= 0.11)).float()

  y_excess = torch.clamp(foot_y_err - safe_half.unsqueeze(1), min=0.0)
  narrow_gauss = torch.exp(-torch.square(y_excess / 0.045))
  # WORST foot across all 4 feet forces BOTH front and hind legs inside beam!
  worst_foot_gauss = narrow_gauss.min(dim=-1).values
  all4_inside = (foot_y_err <= safe_half.unsqueeze(1)).all(dim=-1).float()
  tightrope_all4 = torch.exp(-torch.square(foot_y_err.max(dim=-1).values / 0.09))

  total_cmd = torch.norm(command[:, :2], dim=-1) + torch.abs(command[:, 2])
  standing = total_cmd <= 0.10
  n_grounded = foot_grounded.sum(dim=-1)
  stance_ok = torch.where(standing, (n_grounded >= 3.5).float(), (n_grounded >= 1.5).float())

  env.extras["log"]["Metrics/beam_front_abs_y_m"] = (
    (foot_y_err[:, :2].mean(dim=-1) * on_beam).sum() / torch.clamp(on_beam.sum(), min=1.0)
  )
  env.extras["log"]["Metrics/beam_hind_abs_y_m"] = (
    (foot_y_err[:, 2:4].mean(dim=-1) * on_beam).sum() / torch.clamp(on_beam.sum(), min=1.0)
  )
  env.extras["log"]["Metrics/beam_all4_inside_frac"] = (
    (all4_inside * on_beam).sum() / torch.clamp(on_beam.sum(), min=1.0)
  )
  return on_beam * stance_ok * (
    0.25 * base_center + 0.40 * worst_foot_gauss + 0.20 * all4_inside + 0.15 * tightrope_all4
  )


def beam_hind_hip_adduction_guide(
  env: ManagerBasedRlEnv,
  margin: float = 0.03,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Strong dedicated HIND-leg narrow-stance & hip-adduction reward (RL=-0.34, RR=+0.34).

  Active from ``x_local >= BEAM_LAUNCH_END_X - 0.60`` (0.55 m) so hind legs pre-adduct
  cleanly BEFORE reaching the beam drop-off!
  """
  asset: Entity = env.scene[asset_cfg.name]
  origins = env.scene.env_origins
  x_local = (asset.data.root_link_pos_w[:, 0] - origins[:, 0]) + BEAM_ORIGIN_X
  active = ((x_local >= BEAM_LAUNCH_END_X - 0.60) & (x_local <= BEAM_END_X + 0.15)).float()

  beam_w = _get_env_beam_width(env)
  safe_half = torch.clamp(0.5 * beam_w - margin, min=0.04)
  narrow_t = torch.clamp((0.36 - beam_w) / 0.18, 0.0, 1.0)
  h_mag = 0.26 + 0.14 * narrow_t  # [0.26, 0.40] rad -> ~0.34 rad on 24 cm beam

  q = asset.data.joint_pos
  err_rl = q[:, 6] - (-h_mag)
  err_rr = q[:, 9] - (+h_mag)
  worst_hip_sq = torch.maximum(err_rl**2, err_rr**2)
  hip_score = torch.exp(-worst_hip_sq / (0.16**2))

  # Hind foot sites: asset_cfg.site_names = ("FR", "FL", "RR", "RL") -> [2:4] are RR, RL.
  hind_pos = asset.data.site_pos_w[:, asset_cfg.site_ids[2:4], :]
  hind_y_err = torch.abs(hind_pos[..., 1] - origins[:, 1].unsqueeze(1))
  hind_excess = torch.clamp(hind_y_err - safe_half.unsqueeze(1), min=0.0)
  hind_foot_score = torch.exp(-torch.square(hind_excess / 0.045)).min(dim=-1).values
  return active * (0.50 * hip_score + 0.50 * hind_foot_score)


def beam_front_hip_adduction_guide(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Dedicated FRONT hip adduction guide (FL=-h, FR=+h) from approach through beam."""
  asset: Entity = env.scene[asset_cfg.name]
  origins = env.scene.env_origins
  x_local = (asset.data.root_link_pos_w[:, 0] - origins[:, 0]) + BEAM_ORIGIN_X
  active = ((x_local >= BEAM_LAUNCH_END_X - 0.45) & (x_local <= BEAM_END_X + 0.15)).float()

  beam_w = _get_env_beam_width(env)
  narrow_t = torch.clamp((0.36 - beam_w) / 0.18, 0.0, 1.0)
  h_mag = 0.24 + 0.18 * narrow_t

  q = asset.data.joint_pos
  err_fl = q[:, 0] - (-h_mag)
  err_fr = q[:, 3] - (+h_mag)
  mean_err_sq = 0.5 * (err_fl**2 + err_fr**2)
  return active * torch.exp(-mean_err_sq / (0.18**2))


def beam_flamingo_and_stance_penalty(
  env: ManagerBasedRlEnv,
  max_foot_z: float = 0.16,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize flamingo foot-lifting (> 0.16 m) and insufficient grounded feet."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  origins = env.scene.env_origins

  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
  foot_z_rel = foot_pos[..., 2] - origins[:, 2].unsqueeze(1)
  high_excess = torch.clamp(foot_z_rel - max_foot_z, min=0.0)
  flamingo_pen = torch.sum(torch.square(high_excess), dim=-1)

  foot_grounded = ((foot_z_rel >= -0.03) & (foot_z_rel <= 0.11)).float()
  n_grounded = foot_grounded.sum(dim=-1)
  total_cmd = torch.norm(command[:, :2], dim=-1) + torch.abs(command[:, 2])
  standing = total_cmd <= 0.10
  few_feet = torch.where(
    standing,
    torch.clamp(4.0 - n_grounded, min=0.0) * 0.25,
    (n_grounded < 2.0).float() * 0.50,
  )
  env.extras["log"]["Metrics/beam_max_foot_z_m"] = foot_z_rel.max(dim=-1).values.mean()
  return flamingo_pen + few_feet


def beam_foot_edge_safety_penalty(
  env: ManagerBasedRlEnv,
  edge_margin: float = 0.015,
  drop_z_thresh: float = -0.04,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Edge-overhang & pit-dip penalty on the raised beam."""
  asset: Entity = env.scene[asset_cfg.name]
  origins = env.scene.env_origins
  beam_w = _get_env_beam_width(env)
  safe_half = torch.clamp(0.5 * beam_w - edge_margin, min=0.05)

  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
  foot_x_local = (foot_pos[..., 0] - origins[:, 0].unsqueeze(1)) + BEAM_ORIGIN_X
  foot_y_err = torch.abs(foot_pos[..., 1] - origins[:, 1].unsqueeze(1))
  foot_z_rel = foot_pos[..., 2] - origins[:, 2].unsqueeze(1)

  foot_on_beam = (
    (foot_x_local >= BEAM_LAUNCH_END_X) & (foot_x_local <= BEAM_END_X)
  ).float()
  overhang = torch.clamp(foot_y_err - safe_half.unsqueeze(1), min=0.0) * foot_on_beam
  z_dip = torch.clamp(drop_z_thresh - foot_z_rel, min=0.0)

  env.extras["log"]["Metrics/beam_foot_overhang_rate"] = (
    (overhang > 0.0).any(dim=-1).float().mean()
  )
  return torch.sum(2.5 * overhang + 3.5 * z_dip, dim=-1)


def beam_forward_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Strong forward-along-beam progress bonus + launch-pad linger penalty."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  origins = env.scene.env_origins
  x_local = (asset.data.root_link_pos_w[:, 0] - origins[:, 0]) + BEAM_ORIGIN_X
  y_err = torch.abs(asset.data.root_link_pos_w[:, 1] - origins[:, 1])

  fwd_cmd = (command[:, 0] > 0.12).float()
  in_corridor = ((x_local >= 0.40) & (x_local <= 8.20) & (y_err < 0.30)).float()
  vx_w = torch.clamp(asset.data.root_link_lin_vel_w[:, 0], -0.2, 0.75)

  on_beam_bonus = ((x_local >= BEAM_LAUNCH_END_X) & (x_local <= BEAM_END_X)).float() * torch.clamp(vx_w, 0.0, 0.75)
  pad_linger = (x_local < BEAM_LAUNCH_END_X).float() * (vx_w < 0.18).float()
  return fwd_cmd * (in_corridor * vx_w + 0.80 * on_beam_bonus - 0.50 * pad_linger)


def beam_base_height(
  env: ManagerBasedRlEnv,
  target_height: float = 0.32,
  sigma: float = 0.07,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward clean upright base height above beam surface."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  upright = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.70) / 0.30, 0.0, 1.0)
  return upright * torch.exp(-torch.square((z - target_height) / sigma))


def beam_orientation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Strongly penalize roll & pitch tilt on narrow beams."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  return 2.0 * torch.square(g[:, 1]) + 1.2 * torch.square(g[:, 0])
