"""Apache-2.0 posture & locomotion MDP terms for Unitree AS2 Lab policies.

Tasks:
  1. ``Unitree-AS2-Base-Height`` (48D = 47D proprioception + target_base_height_m):
     Continuous commanded base height (0.18 .. 0.38 m) while standing or walking
     (vx in [-0.8, 1.2], vy in [-0.4, 0.4], vyaw in [-1.5, 1.5]).
  2. ``Unitree-AS2-Euler-Pose`` (50D = 47D proprioception + [roll, pitch, yaw] rad):
     Standing stabilized 3-axis body gimbal (roll in [-0.30, 0.30], pitch in
     [-0.50, 0.50], yaw in [-0.30, 0.30] rad) with zero velocity drift and
     all four feet planted. Relative yaw is measured against the planted foot
     support polygon so yaw tracking is 100% proprioceptively observable at any
     world heading.
  3. ``Unitree-AS2-Side-Gait`` (48D = 47D proprioception + target_roll_rad):
     Sided roll-tilt locomotion (roll in [-0.40, 0.40] rad while walking
     vx in [-0.6, 0.8], vy in [-0.4, 0.4], vyaw in [-1.0, 1.0]).

Body frame convention (verified against ``as2.xml``):
  +X forward (nose/LiDAR), +Y left (FL/RL), +Z up.
  Right-hand Euler XYZ:
    +roll  tilts right side (-Y) down, left side (+Y) up -> g_b = [0, -sin(r), -cos(r)]
    +pitch tilts nose (+X) down, tail (-X) up            -> g_b = [+sin(p), 0, -cos(p)]
    +yaw   rotates nose (+X) left (+Y) CCW from above.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import euler_xyz_from_quat, wrap_to_pi

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_DEFAULT_FEET_SITE_CFG = SceneEntityCfg(
  "robot",
  site_names=("FR", "FL", "RR", "RL"),
  preserve_order=True,
)
_DEFAULT_HIP_JOINT_CFG = SceneEntityCfg(
  "robot",
  joint_names=("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"),
  preserve_order=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _foot_polygon_yaw(asset: Entity, site_ids: slice | list[int] | torch.Tensor) -> torch.Tensor:
  """Heading (rad) of the planted 4-foot support polygon (FR, FL, RR, RL)."""
  foot_xy = asset.data.site_pos_w[:, site_ids, :2]  # [B, 4, 2]
  front_mid = 0.5 * (foot_xy[:, 0, :] + foot_xy[:, 1, :])
  rear_mid = 0.5 * (foot_xy[:, 2, :] + foot_xy[:, 3, :])
  delta = front_mid - rear_mid
  return torch.atan2(delta[:, 1], delta[:, 0])


# ---------------------------------------------------------------------------
# Command terms
# ---------------------------------------------------------------------------


class TargetBaseHeightCommand(CommandTerm):
  """Scalar commanded base height in meters (index 47 of 48D actor obs)."""

  cfg: TargetBaseHeightCommandCfg

  def __init__(self, cfg: TargetBaseHeightCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._cmd = torch.full((self.num_envs, 1), cfg.default_height, device=self.device)
    self.metrics["height_err_abs"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._cmd

  def _update_metrics(self) -> None:
    asset: Entity = self._env.scene[self.cfg.entity_name]
    z = asset.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
    self.metrics["height_err_abs"] = torch.abs(z - self._cmd[:, 0])

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = int(env_ids.shape[0])
    if n == 0:
      return
    lo, hi = self.cfg.height_range
    h = torch.empty(n, device=self.device).uniform_(lo, hi)

    # Extra coverage near low-clearance crouch and tall-step boundaries.
    u = torch.rand(n, device=self.device)
    low_mask = u < self.cfg.low_band_prob
    high_mask = (u >= self.cfg.low_band_prob) & (
      u < self.cfg.low_band_prob + self.cfg.high_band_prob
    )
    if torch.any(low_mask):
      n_low = int(low_mask.sum().item())
      h[low_mask] = torch.empty(n_low, device=self.device).uniform_(
        lo, min(hi, lo + 0.05)
      )
    if torch.any(high_mask):
      n_high = int(high_mask.sum().item())
      h[high_mask] = torch.empty(n_high, device=self.device).uniform_(
        max(lo, hi - 0.04), hi
      )
    self._cmd[env_ids, 0] = h

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids


@dataclass(kw_only=True)
class TargetBaseHeightCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  height_range: tuple[float, float] = (0.17, 0.39)
  default_height: float = 0.33
  low_band_prob: float = 0.22
  high_band_prob: float = 0.20

  def build(self, env: ManagerBasedRlEnv) -> TargetBaseHeightCommand:
    return TargetBaseHeightCommand(self, env)


class TargetEulerPoseCommand(CommandTerm):
  """3D commanded [roll, pitch, yaw] in radians (indices 47..50 of 50D actor obs)."""

  cfg: TargetEulerPoseCommandCfg

  def __init__(self, cfg: TargetEulerPoseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._cmd = torch.zeros(self.num_envs, 3, device=self.device)
    self._site_cfg = SceneEntityCfg(
      cfg.entity_name,
      site_names=("FR", "FL", "RR", "RL"),
      preserve_order=True,
    )
    self._site_cfg.resolve(env.scene)
    self.metrics["roll_err_abs"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["pitch_err_abs"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["yaw_err_abs"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._cmd

  def _update_metrics(self) -> None:
    asset: Entity = self._env.scene[self.cfg.entity_name]
    roll, pitch, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
    foot_yaw = _foot_polygon_yaw(asset, self._site_cfg.site_ids)
    rel_yaw = wrap_to_pi(yaw - foot_yaw)
    self.metrics["roll_err_abs"] = torch.abs(wrap_to_pi(roll - self._cmd[:, 0]))
    self.metrics["pitch_err_abs"] = torch.abs(wrap_to_pi(pitch - self._cmd[:, 1]))
    self.metrics["yaw_err_abs"] = torch.abs(wrap_to_pi(rel_yaw - self._cmd[:, 2]))

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = int(env_ids.shape[0])
    if n == 0:
      return
    r = torch.empty(n, device=self.device).uniform_(*self.cfg.roll_range)
    p = torch.empty(n, device=self.device).uniform_(*self.cfg.pitch_range)
    y = torch.empty(n, device=self.device).uniform_(*self.cfg.yaw_range)

    u = torch.rand(n, device=self.device)
    # 10% neutral (0, 0, 0)
    m_zero = u < 0.10
    r[m_zero] = 0.0
    p[m_zero] = 0.0
    y[m_zero] = 0.0

    # 30% single-axis pure poses (10% roll, 10% pitch, 10% yaw) for clean decoupling
    m_roll_only = (u >= 0.10) & (u < 0.20)
    p[m_roll_only] = 0.0
    y[m_roll_only] = 0.0

    m_pitch_only = (u >= 0.20) & (u < 0.30)
    r[m_pitch_only] = 0.0
    y[m_pitch_only] = 0.0

    m_yaw_only = (u >= 0.30) & (u < 0.40)
    r[m_yaw_only] = 0.0
    p[m_yaw_only] = 0.0

    # Remaining 60%: full multi-axis (roll, pitch, yaw) combinations.
    self._cmd[env_ids, 0] = r
    self._cmd[env_ids, 1] = p
    self._cmd[env_ids, 2] = y

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids


@dataclass(kw_only=True)
class TargetEulerPoseCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  roll_range: tuple[float, float] = (-0.32, 0.32)
  pitch_range: tuple[float, float] = (-0.52, 0.52)
  yaw_range: tuple[float, float] = (-0.32, 0.32)

  def build(self, env: ManagerBasedRlEnv) -> TargetEulerPoseCommand:
    return TargetEulerPoseCommand(self, env)


class TargetRollTiltCommand(CommandTerm):
  """Scalar commanded lateral roll tilt in radians (index 47 of 48D actor obs)."""

  cfg: TargetRollTiltCommandCfg

  def __init__(self, cfg: TargetRollTiltCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._cmd = torch.zeros(self.num_envs, 1, device=self.device)
    self.metrics["roll_err_abs"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._cmd

  def _update_metrics(self) -> None:
    asset: Entity = self._env.scene[self.cfg.entity_name]
    roll, _, _ = euler_xyz_from_quat(asset.data.root_link_quat_w)
    self.metrics["roll_err_abs"] = torch.abs(wrap_to_pi(roll - self._cmd[:, 0]))

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = int(env_ids.shape[0])
    if n == 0:
      return
    lo, hi = self.cfg.roll_range
    r = torch.empty(n, device=self.device).uniform_(lo, hi)

    u = torch.rand(n, device=self.device)
    # 15% near-level so zero-roll transition is crisp.
    m_flat = u < 0.15
    if torch.any(m_flat):
      r[m_flat] = torch.empty(int(m_flat.sum().item()), device=self.device).uniform_(
        -0.05, 0.05
      )
    # 35% steep tilt (|roll| in [0.28, hi]) so +-0.35..0.40 rad walking is rock-solid.
    m_steep = (u >= 0.15) & (u < 0.50)
    if torch.any(m_steep):
      ns = int(m_steep.sum().item())
      sign = torch.where(
        torch.rand(ns, device=self.device) < 0.5,
        torch.ones(ns, device=self.device),
        -torch.ones(ns, device=self.device),
      )
      r[m_steep] = sign * torch.empty(ns, device=self.device).uniform_(
        0.28, max(0.30, hi)
      )
    self._cmd[env_ids, 0] = r

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids


@dataclass(kw_only=True)
class TargetRollTiltCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  roll_range: tuple[float, float] = (-0.42, 0.42)

  def build(self, env: ManagerBasedRlEnv) -> TargetRollTiltCommand:
    return TargetRollTiltCommand(self, env)


# ---------------------------------------------------------------------------
# Observation terms
# ---------------------------------------------------------------------------


def target_base_height_obs(
  env: ManagerBasedRlEnv, command_name: str = "base_height"
) -> torch.Tensor:
  """Return [B, 1] commanded base height in meters (index 47 of 48D obs)."""
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  return cmd


def target_euler_pose_obs(
  env: ManagerBasedRlEnv, command_name: str = "euler_pose"
) -> torch.Tensor:
  """Return [B, 3] commanded [roll, pitch, yaw] in radians (indices 47..50)."""
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  return cmd


def target_roll_tilt_obs(
  env: ManagerBasedRlEnv, command_name: str = "roll_tilt"
) -> torch.Tensor:
  """Return [B, 1] commanded roll angle in radians (index 47 of 48D obs)."""
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  return cmd


# ---------------------------------------------------------------------------
# Reset event for Euler Pose foot/base anchoring
# ---------------------------------------------------------------------------


def record_euler_anchor(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg = _DEFAULT_FEET_SITE_CFG,
) -> None:
  """Record initial base XY and 4-foot XY positions on reset for zero-drift gimbal."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(device=env.device, dtype=torch.long)
  if env_ids.numel() == 0:
    return

  asset: Entity = env.scene[asset_cfg.name]
  if not hasattr(env, "_euler_init_foot_xy"):
    env._euler_init_foot_xy = torch.zeros(
      env.num_envs, 4, 2, device=env.device, dtype=torch.float32
    )
    env._euler_init_base_xy = torch.zeros(
      env.num_envs, 2, device=env.device, dtype=torch.float32
    )

  # Capture analytical nominal foot XY in world frame given the freshly reset root pose.
  root_pos = asset.data.root_link_pos_w[env_ids]  # [N, 3]
  root_quat = asset.data.root_link_quat_w[env_ids]  # [N, 4]
  _, _, yaw = euler_xyz_from_quat(root_quat)
  c = torch.cos(yaw)
  s = torch.sin(yaw)

  # Nominal standing foot offsets in body frame (FR, FL, RR, RL) from as2.xml:
  # hip_x = +-0.2119, hip_y + thigh_y = +-0.1654 (+-0.02 hip offset)
  local_xy = torch.tensor(
    [
      [0.212, -0.175],  # FR
      [0.212, 0.175],   # FL
      [-0.212, -0.175], # RR
      [-0.212, 0.175],  # RL
    ],
    device=env.device,
    dtype=torch.float32,
  )  # [4, 2]
  rx = c[:, None] * local_xy[None, :, 0] - s[:, None] * local_xy[None, :, 1]
  ry = s[:, None] * local_xy[None, :, 0] + c[:, None] * local_xy[None, :, 1]
  env._euler_init_foot_xy[env_ids, :, 0] = root_pos[:, 0:1] + rx
  env._euler_init_foot_xy[env_ids, :, 1] = root_pos[:, 1:2] + ry
  env._euler_init_base_xy[env_ids] = root_pos[:, :2]


# ---------------------------------------------------------------------------
# Shared rewards
# ---------------------------------------------------------------------------


def track_linear_velocity_xy(
  env: ManagerBasedRlEnv,
  std: float = 0.35,
  command_name: str = "twist",
  z_vel_weight: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """XY velocity tracking with gentle Z damping (allows height transitions)."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  actual = asset.data.root_link_lin_vel_b
  xy_err = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  z_err = torch.square(actual[:, 2])
  return torch.exp(-(xy_err + z_vel_weight * z_err) / (std**2))


def hip_centering_l2(
  env: ManagerBasedRlEnv,
  target_pos: tuple[float, float, float, float] = (-0.1, 0.1, -0.1, 0.1),
  asset_cfg: SceneEntityCfg = _DEFAULT_HIP_JOINT_CFG,
) -> torch.Tensor:
  """Penalize hip abduction deviation without constraining thigh/calf posture."""
  asset: Entity = env.scene[asset_cfg.name]
  q_hip = asset.data.joint_pos[:, asset_cfg.joint_ids]
  target = torch.as_tensor(target_pos, device=env.device, dtype=q_hip.dtype).view(1, -1)
  return torch.sum(torch.square(q_hip - target), dim=1)


def nonfoot_contact_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "nonfoot_ground_touch",
  force_threshold: float = 15.0,
) -> torch.Tensor:
  """Penalize torso/limb ground contact above force_threshold."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    fmag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (fmag > force_threshold).any(dim=-1).float()  # [B, N]
    return hit.sum(dim=-1)
  assert data.found is not None
  return (data.found > 0).float().sum(dim=-1)


# ---------------------------------------------------------------------------
# Task 1: Base Height rewards
# ---------------------------------------------------------------------------


def track_base_height(
  env: ManagerBasedRlEnv,
  command_name: str = "base_height",
  sigma_tight: float = 0.025,
  sigma_wide: float = 0.085,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Dual-kernel Gaussian base height tracking reward."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  err = z - cmd[:, 0]
  err_sq = torch.square(err)
  env.extras["log"]["Metrics/base_height_err_abs"] = torch.mean(torch.abs(err))
  env.extras["log"]["Metrics/base_height_z_mean"] = torch.mean(z)
  return 0.60 * torch.exp(-err_sq / (sigma_tight**2)) + 0.40 * torch.exp(
    -err_sq / (sigma_wide**2)
  )


def base_height_err_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "base_height",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Quadratic base height error to remove steady-state sag under load."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return torch.square(z - cmd[:, 0])


def adaptive_feet_clearance(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  height_command_name: str = "base_height",
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_FEET_SITE_CFG,
) -> torch.Tensor:
  """Foot swing clearance cost whose target height scales with commanded base height."""
  asset: Entity = env.scene[asset_cfg.name]
  h_cmd = env.command_manager.get_command(height_command_name)
  assert h_cmd is not None
  # 0.035 m swing clearance when crouched at 0.18 m, up to 0.090 m at 0.38 m.
  target_h = torch.clamp(0.28 * (h_cmd[:, 0] - 0.06), min=0.035, max=0.090).unsqueeze(1)
  foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)
  cost = torch.sum(torch.abs(foot_z - target_h) * vel_norm, dim=1)

  vel_cmd = env.command_manager.get_command(command_name)
  if vel_cmd is not None:
    total = torch.norm(vel_cmd[:, :2], dim=1) + torch.abs(vel_cmd[:, 2])
    cost = cost * (total > command_threshold).float()
  return cost


# ---------------------------------------------------------------------------
# Task 2: Euler Pose Gimbal rewards
# ---------------------------------------------------------------------------


def euler_track_orientation(
  env: ManagerBasedRlEnv,
  command_name: str = "euler_pose",
  asset_cfg: SceneEntityCfg = _DEFAULT_FEET_SITE_CFG,
) -> torch.Tensor:
  """Dual-kernel 3-axis roll/pitch/yaw tracking (yaw relative to planted feet)."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None

  roll, pitch, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
  foot_yaw = _foot_polygon_yaw(asset, asset_cfg.site_ids)
  rel_yaw = wrap_to_pi(yaw - foot_yaw)

  e_r = wrap_to_pi(roll - cmd[:, 0])
  e_p = wrap_to_pi(pitch - cmd[:, 1])
  e_y = wrap_to_pi(rel_yaw - cmd[:, 2])

  rp_sq = torch.square(e_r) + torch.square(e_p)
  y_sq = torch.square(e_y)

  r_rp = 0.60 * torch.exp(-rp_sq / (0.06**2)) + 0.40 * torch.exp(-rp_sq / (0.25**2))
  r_y = 0.60 * torch.exp(-y_sq / (0.05**2)) + 0.40 * torch.exp(-y_sq / (0.22**2))

  env.extras["log"]["Metrics/euler_roll_err"] = torch.mean(torch.abs(e_r))
  env.extras["log"]["Metrics/euler_pitch_err"] = torch.mean(torch.abs(e_p))
  env.extras["log"]["Metrics/euler_yaw_err"] = torch.mean(torch.abs(e_y))
  env.extras["log"]["Metrics/euler_mean_err"] = torch.mean(
    (torch.abs(e_r) + torch.abs(e_p) + torch.abs(e_y)) / 3.0
  )
  return 0.62 * r_rp + 0.38 * r_y


def euler_angle_err_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "euler_pose",
  asset_cfg: SceneEntityCfg = _DEFAULT_FEET_SITE_CFG,
) -> torch.Tensor:
  """Quadratic 3-axis Euler tracking error to eliminate steady-state bias."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None

  roll, pitch, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
  foot_yaw = _foot_polygon_yaw(asset, asset_cfg.site_ids)
  rel_yaw = wrap_to_pi(yaw - foot_yaw)

  e_r = wrap_to_pi(roll - cmd[:, 0])
  e_p = wrap_to_pi(pitch - cmd[:, 1])
  e_y = wrap_to_pi(rel_yaw - cmd[:, 2])
  return torch.square(e_r) + torch.square(e_p) + 1.2 * torch.square(e_y)


def euler_adaptive_height(
  env: ManagerBasedRlEnv,
  command_name: str = "euler_pose",
  nominal_height: float = 0.31,
  sigma: float = 0.045,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Adaptive comfortable gimbal base height that stays inside leg reach at extremes."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  z_target = nominal_height - 0.055 * torch.abs(cmd[:, 1]) - 0.045 * torch.abs(cmd[:, 0])
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return torch.exp(-torch.square((z - z_target) / sigma))


def euler_feet_planted(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_FEET_SITE_CFG,
) -> torch.Tensor:
  """Reward keeping all 4 feet solidly planted on the ground."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_contact = (sensor.data.found > 0).float()  # [B, 4]
  asset: Entity = env.scene[asset_cfg.name]
  foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
  low_foot = (foot_z < 0.045).float()
  planted = in_contact * low_foot
  env.extras["log"]["Metrics/euler_feet_planted"] = torch.mean(planted.sum(dim=-1))
  return planted.mean(dim=-1)


def euler_alive(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Constant survival bonus so standing gimbal always prefers staying upright."""
  return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)


def euler_foot_anchor_exp(
  env: ManagerBasedRlEnv,
  drift_sigma: float = 0.055,
  vel_sigma: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_FEET_SITE_CFG,
) -> torch.Tensor:
  """Bounded positive reward for keeping all 4 feet anchored with zero slip."""
  asset: Entity = env.scene[asset_cfg.name]
  foot_xy = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # [B, 4, 2]
  if not hasattr(env, "_euler_init_foot_xy"):
    env._euler_init_foot_xy = foot_xy.clone()
  # Refresh exact post-forward foot positions on step 0/1 of any freshly reset env.
  fresh = env.episode_length_buf <= 1
  if torch.any(fresh):
    env._euler_init_foot_xy[fresh] = foot_xy[fresh]

  drift_sq = torch.sum(torch.square(foot_xy - env._euler_init_foot_xy), dim=(1, 2))
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  vel_sq = torch.sum(torch.square(foot_vel_xy), dim=(1, 2))
  r_drift = torch.exp(-drift_sq / (drift_sigma**2))
  r_vel = torch.exp(-vel_sq / (vel_sigma**2))
  return 0.65 * r_drift + 0.35 * r_vel


def euler_base_still_exp(
  env: ManagerBasedRlEnv,
  vel_sigma: float = 0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bounded positive reward for zero horizontal base velocity drift."""
  asset: Entity = env.scene[asset_cfg.name]
  v_xy_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_w[:, :2]), dim=1)
  return torch.exp(-v_xy_sq / (vel_sigma**2))


def euler_calm_exp(
  env: ManagerBasedRlEnv,
  ang_sigma: float = 0.85,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bounded positive reward for calm angular rates once target pose is held."""
  asset: Entity = env.scene[asset_cfg.name]
  w_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b), dim=1)
  return torch.exp(-w_sq / (ang_sigma**2))


# ---------------------------------------------------------------------------
# Task 3: Side-Gait Roll-Tilt Locomotion rewards
# ---------------------------------------------------------------------------


def track_side_gait_roll(
  env: ManagerBasedRlEnv,
  command_name: str = "roll_tilt",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Dual-kernel lateral roll tracking while keeping pitch level during locomotion."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None

  roll, pitch, _ = euler_xyz_from_quat(asset.data.root_link_quat_w)
  e_r = wrap_to_pi(roll - cmd[:, 0])
  e_p = pitch

  r_roll = 0.60 * torch.exp(-torch.square(e_r / 0.055)) + 0.40 * torch.exp(
    -torch.square(e_r / 0.22)
  )
  r_pitch = torch.exp(-torch.square(e_p / 0.12))

  env.extras["log"]["Metrics/side_roll_err"] = torch.mean(torch.abs(e_r))
  env.extras["log"]["Metrics/side_pitch_abs"] = torch.mean(torch.abs(e_p))
  return 0.78 * r_roll + 0.22 * r_pitch


def side_gait_orientation_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "roll_tilt",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Quadratic roll error + pitch penalty for side-gait stability."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  roll, pitch, _ = euler_xyz_from_quat(asset.data.root_link_quat_w)
  e_r = wrap_to_pi(roll - cmd[:, 0])
  return torch.square(e_r) + 1.5 * torch.square(pitch)


def side_gait_base_height(
  env: ManagerBasedRlEnv,
  target_height: float = 0.30,
  sigma: float = 0.055,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep torso centered at 0.30 m so both low- and high-side hips stay in range."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return torch.exp(-torch.square((z - target_height) / sigma))
