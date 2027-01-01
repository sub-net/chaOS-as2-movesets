# SPDX-License-Identifier: LicenseRef-MITNC-1.1
"""Kia e-Niro tail-first reverse trunk-exit & backup-to-sill MDP terms (234D, Round 2).

Fixes both Round 1 failures identified by verification (#45):
  1. Velocity-consistent courtyard tracking (zero observability collision!):
     Never pays ``v -> 0`` calm reward while ``|cmd_vx| > 0.10``. Once landed outside
     the bumper, AS2 tracks ``cmd_vx`` smoothly along the courtyard (so Mode 2
     ``reverse_backup_to_sill`` at ``x = -1.70 m, cmd_vx = -0.40`` moves crisply
     backward toward the bumper instead of freezing!), and brakes cleanly ONLY via
     ``standstill_calm`` when ``cmd == 0``.
  2. High-sill balanced exposure (64..78 cm, ``max_init_terrain_level=None``,
     ``curriculum={}``) across 35% Mode 0 (tail-first reverse exit), 35% Mode 1
     (head-first forward exit), and 30% Mode 2 (courtyard reverse backup-to-sill),
     plus 15% standstill calm hold with mid-episode stop-hold resampling on Mode 2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz

from src.tasks.velocity.mdp.trunk_jump import (
  LIE_DOWN_TARGET_Q,
  TRUNK_EXIT_SLOPES,
  TRUNK_PATCH_SIZE,
  TRUNK_ROOF_CLEARANCE_M,
  TRUNK_SPAWN_BEHIND_BUMPER_M,
  KiaEniroTrunkTerrainCfg,
)
from src.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

MODE_REVERSE_EXIT = 0
MODE_FORWARD_EXIT = 1
MODE_BACKUP_TO_SILL = 2

# High-sill focus covering full 74 cm Kia e-Niro sill + margins simultaneously (no curriculum bottleneck).
TRUNK_REVERSE_R2_SILLS: tuple[float, ...] = (0.66, 0.70, 0.74, 0.78)


def make_kia_eniro_trunk_reverse_r2_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Build 4-row (62..78 cm) x 5-slope Kia e-Niro terrain grid for Round 2 polish."""
  if play:
    return TerrainGeneratorCfg(
      size=TRUNK_PATCH_SIZE,
      border_width=4.0,
      num_rows=1,
      num_cols=1,
      curriculum=False,
      sub_terrains={
        "trunk_rev_nominal": KiaEniroTrunkTerrainCfg(
          proportion=1.0,
          slope_deg=0.0,
          roll_deg=0.0,
          fixed_sill_height=0.74,
        ),
      },
      add_lights=True,
    )
  sub_terrains = {
    f"trunk_rev_slope_{i}": KiaEniroTrunkTerrainCfg(
      proportion=1.0 / len(TRUNK_EXIT_SLOPES),
      slope_deg=pitch_deg,
      roll_deg=roll_deg,
      sill_heights=TRUNK_REVERSE_R2_SILLS,
    )
    for i, (pitch_deg, roll_deg) in enumerate(TRUNK_EXIT_SLOPES)
  }
  return TerrainGeneratorCfg(
    size=TRUNK_PATCH_SIZE,
    border_width=6.0,
    num_rows=len(TRUNK_REVERSE_R2_SILLS),
    num_cols=len(TRUNK_EXIT_SLOPES),
    curriculum=True,
    sub_terrains=sub_terrains,
    add_lights=True,
  )


def _get_trunk_rev_state(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, ...]:
  """Return (d_in, lat_err, root_z, sill_h, z_ground_here, tan_slope, tan_roll, x_bumper_w, y_c_w, z_b)."""
  asset: Entity = env.scene["robot"]
  terrain = env.scene.terrain
  assert terrain is not None and env.scene.env_origins is not None

  origins = env.scene.env_origins
  x_bumper_w = origins[:, 0] + TRUNK_SPAWN_BEHIND_BUMPER_M
  y_c_w = origins[:, 1]
  z_b = origins[:, 2]

  root_pos = asset.data.root_link_pos_w
  d_in = root_pos[:, 0] - x_bumper_w
  dy = root_pos[:, 1] - y_c_w
  lat_err = torch.abs(dy)
  root_z = root_pos[:, 2] - z_b

  if terrain.terrain_levels is not None and terrain.max_terrain_level == len(
    TRUNK_REVERSE_R2_SILLS
  ):
    sill_table = torch.tensor(
      TRUNK_REVERSE_R2_SILLS, device=env.device, dtype=root_pos.dtype
    )
    sill_h = sill_table[
      terrain.terrain_levels.clamp(0, len(TRUNK_REVERSE_R2_SILLS) - 1)
    ]
  else:
    sill_h = torch.full_like(root_z, 0.74)

  if terrain.terrain_types is not None and len(TRUNK_EXIT_SLOPES) == int(
    terrain.terrain_origins.shape[1]
  ):
    pitch_table = torch.tensor(
      [
        math.tan(math.radians(p)) / math.cos(math.radians(r))
        for p, r in TRUNK_EXIT_SLOPES
      ],
      device=env.device,
      dtype=root_pos.dtype,
    )
    roll_table = torch.tensor(
      [math.tan(math.radians(r)) for _, r in TRUNK_EXIT_SLOPES],
      device=env.device,
      dtype=root_pos.dtype,
    )
    t_idx = terrain.terrain_types.clamp(0, len(TRUNK_EXIT_SLOPES) - 1)
    tan_slope = pitch_table[t_idx]
    tan_roll = roll_table[t_idx]
  else:
    tan_slope = torch.zeros_like(root_z)
    tan_roll = torch.zeros_like(root_z)

  z_ground_here = torch.where(d_in < 0.0, d_in * tan_slope + dy * tan_roll, sill_h)
  return (
    d_in,
    lat_err,
    root_z,
    sill_h,
    z_ground_here,
    tan_slope,
    tan_roll,
    x_bumper_w,
    y_c_w,
    z_b,
  )


def _ensure_mode_buf(env: ManagerBasedRlEnv) -> torch.Tensor:
  if not hasattr(env, "_trunk_rev_mode"):
    env._trunk_rev_mode = torch.zeros(
      env.num_envs, device=env.device, dtype=torch.long
    )
  return env._trunk_rev_mode


class TrunkReverseCommand(UniformVelocityCommand):
  """Mode-aligned command sampler for reverse-exit, forward-exit, and backup-to-sill."""

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    mode = _ensure_mode_buf(self._env)[env_ids]
    n = len(env_ids)
    r = torch.empty(n, device=self.device)

    vx = torch.zeros(n, device=self.device)
    is_rev = mode == MODE_REVERSE_EXIT
    is_fwd = mode == MODE_FORWARD_EXIT
    is_bak = mode == MODE_BACKUP_TO_SILL

    vx = torch.where(is_rev, r.uniform_(-0.75, -0.45), vx)
    vx = torch.where(is_fwd, r.uniform_(0.45, 0.75), vx)
    vx = torch.where(is_bak, r.uniform_(-0.55, -0.30), vx)

    vy = torch.zeros(n, device=self.device)
    wz = r.uniform_(-0.30, 0.30)
    zero_yaw = torch.rand(n, device=self.device) < 0.65
    wz = torch.where(zero_yaw, torch.zeros_like(wz), wz)

    self.vel_command_b[env_ids, 0] = vx
    self.vel_command_b[env_ids, 1] = vy
    self.vel_command_b[env_ids, 2] = wz

    standing = self.is_standing_env[env_ids]
    self.vel_command_b[env_ids] = torch.where(
      standing.unsqueeze(1),
      torch.zeros_like(self.vel_command_b[env_ids]),
      self.vel_command_b[env_ids],
    )
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]


@dataclass(kw_only=True)
class TrunkReverseCommandCfg(UniformVelocityCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> TrunkReverseCommand:
    return TrunkReverseCommand(self, env)


def _exit_active_gate(
  env: ManagerBasedRlEnv, command_name: str = "twist"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Return (rev_exit_gate, fwd_exit_gate, backup_gate) floats in {0, 1}."""
  mode = _ensure_mode_buf(env)
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  rev_gate = ((mode == MODE_REVERSE_EXIT) & (cmd[:, 0] < -0.15)).float()
  fwd_gate = ((mode == MODE_FORWARD_EXIT) & (cmd[:, 0] > 0.15)).float()
  bak_gate = ((mode == MODE_BACKUP_TO_SILL) & (cmd[:, 0] < -0.15)).float()
  return rev_gate, fwd_gate, bak_gate


def reset_trunk_reverse(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  din_range: tuple[float, float] = (0.36, 0.92),
  y_range: tuple[float, float] = (-0.16, 0.16),
  yaw_jitter_rad: float = 0.24,
  stand_height: float = 0.34,
  crouch_prob: float = 0.10,
  p_forward_exit: float = 0.35,
  p_backup_to_sill: float = 0.30,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Spawn AS2 across reverse-exit (35%), forward-exit (35%), and backup-to-sill (30%)."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None and env.scene.env_origins is not None

  mode_buf = _ensure_mode_buf(env)
  n = len(env_ids)
  device = env.device
  dtype = asset.data.root_link_pos_w.dtype

  u = torch.rand(n, device=device)
  mode = torch.full((n,), MODE_REVERSE_EXIT, device=device, dtype=torch.long)
  mode = torch.where(u < p_backup_to_sill, MODE_BACKUP_TO_SILL, mode)
  mode = torch.where(
    (u >= p_backup_to_sill) & (u < p_backup_to_sill + p_forward_exit),
    MODE_FORWARD_EXIT,
    mode,
  )
  mode_buf[env_ids] = mode

  origins = env.scene.env_origins[env_ids]
  x_bumper = origins[:, 0] + TRUNK_SPAWN_BEHIND_BUMPER_M
  y_c = origins[:, 1]
  z_b = origins[:, 2]

  if terrain.terrain_levels is not None and terrain.max_terrain_level == len(
    TRUNK_REVERSE_R2_SILLS
  ):
    sill_table = torch.tensor(TRUNK_REVERSE_R2_SILLS, device=device, dtype=dtype)
    sill_h = sill_table[
      terrain.terrain_levels[env_ids].clamp(0, len(TRUNK_REVERSE_R2_SILLS) - 1)
    ]
  else:
    sill_h = torch.full((n,), 0.74, device=device, dtype=dtype)

  _, _, _, _, _, tan_slope, tan_roll, _, _, _ = _get_trunk_rev_state(env)
  ts_e = tan_slope[env_ids]
  tr_e = tan_roll[env_ids]

  is_bak = mode == MODE_BACKUP_TO_SILL
  is_fwd = mode == MODE_FORWARD_EXIT

  d_in_inside = torch.empty(n, device=device, dtype=dtype).uniform_(*din_range)
  d_in_outside = torch.empty(n, device=device, dtype=dtype).uniform_(-2.30, -1.20)
  d_in = torch.where(is_bak, d_in_outside, d_in_inside)

  y_off = torch.empty(n, device=device, dtype=dtype).uniform_(*y_range)
  yaw_jit = torch.empty(n, device=device, dtype=dtype).uniform_(
    -yaw_jitter_rad, yaw_jitter_rad
  )
  yaw_base = torch.where(
    is_fwd | is_bak,
    torch.full((n,), math.pi, device=device, dtype=dtype),
    torch.zeros(n, device=device, dtype=dtype),
  )
  yaw = yaw_base + yaw_jit

  is_crouch = (torch.rand(n, device=device) < crouch_prob) & (~is_bak)
  init_h = torch.where(
    is_crouch,
    torch.full((n,), 0.195, device=device, dtype=dtype),
    torch.full((n,), stand_height, device=device, dtype=dtype),
  )

  z_ground_out = d_in * ts_e + y_off * tr_e + 0.02
  surf_z = torch.where(is_bak, z_ground_out, sill_h)

  pos = torch.stack((x_bumper + d_in, y_c + y_off, z_b + surf_z + init_h), dim=-1)
  zeros = torch.zeros(n, device=device, dtype=dtype)
  quat = quat_from_euler_xyz(zeros, zeros, yaw)
  root_pose = torch.cat((pos, quat), dim=-1)
  root_vel = torch.zeros((n, 6), device=device, dtype=dtype)

  asset.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

  q_def = asset.data.default_joint_pos[env_ids]
  q_crouch = torch.as_tensor(LIE_DOWN_TARGET_Q, device=device, dtype=dtype).unsqueeze(0)
  q_base = torch.where(is_crouch.unsqueeze(-1), q_crouch, q_def)
  q_jitter = torch.empty_like(q_base).uniform_(-0.06, 0.06)
  q_init = q_base + q_jitter
  limits = asset.data.soft_joint_pos_limits[env_ids]
  q_init = torch.clamp(q_init, limits[..., 0], limits[..., 1])
  dq_init = torch.zeros_like(q_init)
  asset.write_joint_state_to_sim(q_init, dq_init, env_ids=env_ids)


def trunk_reverse_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
) -> torch.Tensor:
  """Dense exit progress off sill (modes 0 & 1) without fighting continuous courtyard velocity."""
  d_in, lat_err, root_z, _, z_ground, _, _, _, _, _ = _get_trunk_rev_state(env)
  rev_g, fwd_g, bak_g = _exit_active_gate(env, command_name)
  exit_g = torch.clamp(rev_g + fwd_g, 0.0, 1.0)

  inside_prog = torch.clamp((1.0 - torch.clamp(d_in, min=0.20)) / 0.80, 0.0, 1.0) * 0.15
  outside_prog = torch.clamp((0.10 - d_in) / 1.25, 0.0, 1.0) * 0.85 * (
    (root_z - z_ground) > 0.14
  ).float()
  y_term = torch.exp(-torch.square(lat_err / 0.55))
  exit_rew = exit_g * (inside_prog + outside_prog) * y_term

  # Mode 2: smooth progress backing up toward bumper (-2.3 -> -0.50 m).
  bak_prog = torch.clamp((d_in + 2.30) / 1.80, 0.0, 1.0) * (
    (d_in < -0.25) & ((root_z - z_ground) > 0.18)
  ).float()
  bak_rew = bak_g * bak_prog * y_term
  return exit_rew + bak_rew


def trunk_reverse_stay_inside_penalty(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
) -> torch.Tensor:
  """Penalize lingering inside trunk when commanded to exit (modes 0 & 1)."""
  d_in, _, _, _, _, _, _, _, _, _ = _get_trunk_rev_state(env)
  rev_g, fwd_g, _ = _exit_active_gate(env, command_name)
  exit_g = torch.clamp(rev_g + fwd_g, 0.0, 1.0)
  return exit_g * (d_in > -0.05).float()


def trunk_reverse_velocity_track(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Velocity-consistent tracking everywhere when |cmd_vx| > 0.15 (NO courtyard freeze!).

  Tracks body-frame ``v_fwd`` against ``cmd_vx`` continuously both inside the trunk AND
  after landing on the courtyard, eliminating the Mode 0 vs Mode 2 observability conflict.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  d_in, lat_err, _, _, _, _, _, _, _, _ = _get_trunk_rev_state(env)
  rev_g, fwd_g, bak_g = _exit_active_gate(env, command_name)
  active_g = torch.clamp(rev_g + fwd_g + bak_g, 0.0, 1.0)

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

  # On Mode 2, stop rewarding forward-into-bumper push if already touching bumper (d_in > -0.35).
  bak_not_bumper = (d_in < -0.35).float()
  track_mask = torch.where(bak_g > 0.5, bak_not_bumper, torch.ones_like(bak_not_bumper))

  xy_err_sq = torch.square(cmd[:, 0] - v_fwd) + torch.square(cmd[:, 1] - v_left)
  kernel = 0.70 * torch.exp(-xy_err_sq / (0.25**2)) + 0.30 * torch.exp(-xy_err_sq / (0.45**2))

  # Anti-stall directional progress in body X so neither exit nor backup freezes!
  cmd_sign = torch.sign(cmd[:, 0])
  cmd_mag = torch.clamp(torch.abs(cmd[:, 0]), min=0.25)
  prog_ratio = torch.clamp((v_fwd * cmd_sign) / cmd_mag, -0.5, 1.15)
  stall_pen = torch.clamp(0.55 - prog_ratio, min=0.0)

  aligned = torch.exp(-torch.square(lat_err / 0.55))
  env.extras["log"]["Metrics/trunk_rev_bak_vfwd"] = (
    (v_fwd * bak_g).sum() / torch.clamp(bak_g.sum(), min=1.0)
  )
  return active_g * track_mask * (aligned * (kernel + 0.55 * prog_ratio) - 1.20 * stall_pen)


def trunk_reverse_drop_control(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str = "twist",
) -> torch.Tensor:
  """Keep pitch & roll controlled as legs step off the 74 cm sill (modes 0 & 1)."""
  asset: Entity = env.scene[asset_cfg.name]
  d_in, _, _, _, _, _, _, _, _, _ = _get_trunk_rev_state(env)
  rev_g, fwd_g, _ = _exit_active_gate(env, command_name)
  exit_g = torch.clamp(rev_g + fwd_g, 0.0, 1.0)
  past_sill = ((d_in > -1.60) & (d_in < -0.05)).float()
  g = asset.data.projected_gravity_b
  pitch_score = torch.exp(-torch.square(g[:, 0] / 0.35))
  roll_score = torch.exp(-torch.square(g[:, 1] / 0.22))
  upright = (-g[:, 2] > 0.72).float()
  return exit_g * past_sill * upright * pitch_score * roll_score


def trunk_reverse_feet_on_courtyard(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str = "twist",
) -> torch.Tensor:
  """Fraction of 4 feet cleanly on courtyard outside bumper + upright posture bonus (NO v->0 calm!)."""
  asset: Entity = env.scene[asset_cfg.name]
  d_in, lat_err, root_z, _, z_ground, tan_slope, tan_roll, x_bumper_w, y_c_w, z_b = (
    _get_trunk_rev_state(env)
  )
  rev_g, fwd_g, _ = _exit_active_gate(env, command_name)
  exit_g = torch.clamp(rev_g + fwd_g, 0.0, 1.0)

  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
  foot_d_in = foot_pos[..., 0] - x_bumper_w.unsqueeze(1)
  foot_dy = foot_pos[..., 1] - y_c_w.unsqueeze(1)
  foot_zg = (
    z_b.unsqueeze(1) + foot_d_in * tan_slope.unsqueeze(1) + foot_dy * tan_roll.unsqueeze(1)
  )
  on_mask = (
    (foot_d_in < -0.05)
    & (foot_d_in > -4.00)
    & (torch.abs(foot_pos[..., 2] - foot_zg) < 0.14)
  )
  frac = on_mask.float().mean(dim=-1)
  all4 = on_mask.all(dim=-1).float()

  h_agl = root_z - z_ground
  upright = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.80) / 0.20, 0.0, 1.0)
  stand_h = torch.exp(-torch.square((h_agl - 0.32) / 0.10))
  out_clean = (
    (d_in < -0.45) & (d_in > -3.90) & (lat_err < 0.85) & (h_agl > 0.19) & (all4 > 0.5)
  ).float()

  env.extras["log"]["Metrics/trunk_rev_mode0_landed"] = (
    (out_clean * rev_g).sum() / torch.clamp(rev_g.sum(), min=1.0)
  )
  env.extras["log"]["Metrics/trunk_rev_mode1_landed"] = (
    (out_clean * fwd_g).sum() / torch.clamp(fwd_g.sum(), min=1.0)
  )
  return exit_g * (0.45 * frac + 0.25 * all4 + 0.30 * out_clean * upright * stand_h)


def trunk_reverse_heading_align_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep Mode 0 facing +X (tail-first), and Modes 1 & 2 facing -X (outward)."""
  asset: Entity = env.scene[asset_cfg.name]
  mode = _ensure_mode_buf(env)
  q = asset.data.root_link_quat_w
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  ly_x = 2.0 * (x * y - z * w)
  ly_y = 1.0 - 2.0 * (x * x + z * z)
  cos_inward = ly_y / torch.clamp(torch.hypot(ly_x, ly_y), min=1e-6)
  cos_target = torch.where(mode == MODE_REVERSE_EXIT, cos_inward, -cos_inward)
  return 1.0 - cos_target


def trunk_reverse_overhead_clearance_penalty(
  env: ManagerBasedRlEnv,
  head_offset_m: float = 0.18,
  safe_margin_below_roof_m: float = 0.16,
) -> torch.Tensor:
  """Smooth quadratic penalty if head/LiDAR approaches 1.42 m roof header while inside trunk."""
  d_in, _, root_z, sill_h, _, _, _, _, _, _ = _get_trunk_rev_state(env)
  z_top = root_z + head_offset_m
  z_ceiling_soft = sill_h + TRUNK_ROOF_CLEARANCE_M - safe_margin_below_roof_m
  in_cavity_zone = (d_in > -0.15).float()
  excess = torch.clamp(z_top - z_ceiling_soft, min=0.0)
  return in_cavity_zone * torch.square(excess)
