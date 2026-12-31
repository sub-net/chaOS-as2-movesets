"""Bipedal rear-up & hind-leg locomotion MDP terms for quadrupeds (Unitree AS2)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _horizontal_frame(root_quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Compute singularity-free horizontal (fwd_xy, left_xy) unit vectors from body +Y.

  Using body +Y (left) avoids gimbal lock when body +X (nose) points near world +Z
  (pitch ~ -75 to -90 deg during hind-leg bipedal stance).
  """
  left_b = torch.zeros(root_quat_w.shape[0], 3, device=root_quat_w.device, dtype=root_quat_w.dtype)
  left_b[:, 1] = 1.0
  left_w = quat_apply(root_quat_w, left_b)
  left_xy = left_w[:, :2]
  norm = torch.clamp(torch.norm(left_xy, dim=-1, keepdim=True), min=1e-6)
  left_xy = left_xy / norm
  # fwd_xy = left_xy x z_hat = (ly_y, -ly_x)
  fwd_xy = torch.stack((left_xy[:, 1], -left_xy[:, 0]), dim=-1)
  return fwd_xy, left_xy


def _upright_gate(
  proj_grav_b: torch.Tensor,
  low_sin: float = 0.50,
  high_sin: float = 0.85,
) -> torch.Tensor:
  """Smooth gate in [0, 1]: 0 below ~30 deg nose-up, 1 above ~58 deg nose-up."""
  sin_nose_up = -proj_grav_b[:, 0]
  return torch.clamp((sin_nose_up - low_sin) / (high_sin - low_sin), 0.0, 1.0)


def biped_upright_orientation(
  env: ManagerBasedRlEnv,
  target_pitch_deg: float = 75.0,
  sigma: float = 0.22,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward rearing nose (+X) up toward target_pitch_deg with zero roll."""
  asset: Entity = env.scene[asset_cfg.name]
  proj_grav = asset.data.projected_gravity_b  # [B, 3]
  rad = math.radians(target_pitch_deg)
  # Nose up by +rad around -Y gives projected gravity = (-sin(rad), 0, -cos(rad)).
  target_g = torch.tensor(
    [-math.sin(rad), 0.0, -math.cos(rad)],
    device=env.device,
    dtype=proj_grav.dtype,
  ).unsqueeze(0)
  dot = torch.sum(proj_grav * target_g, dim=-1)
  err_sq = torch.sum(torch.square(proj_grav - target_g), dim=-1)

  # Track nose-up pitch angle for monitoring.
  pitch_deg = torch.rad2deg(torch.asin(torch.clamp(-proj_grav[:, 0], -1.0, 1.0)))
  env.extras["log"]["Metrics/biped_pitch_deg"] = torch.mean(pitch_deg)

  return 0.45 * torch.clamp(dot, 0.0, 1.0) + 0.55 * torch.exp(-err_sq / (sigma**2))


def biped_roll_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize lateral roll (projected gravity along body Y)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.projected_gravity_b[:, 1])


def biped_base_height(
  env: ManagerBasedRlEnv,
  target_height: float = 0.58,
  min_height: float = 0.30,
  sigma: float = 0.10,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward elevating base_link to bipedal height without jumping."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  env.extras["log"]["Metrics/biped_base_height_m"] = torch.mean(z)
  linear = torch.clamp((z - min_height) / (target_height - min_height), 0.0, 1.0)
  peak = torch.exp(-torch.square((z - target_height) / sigma))
  return 0.45 * linear + 0.55 * peak


def biped_front_feet_height(
  env: ManagerBasedRlEnv,
  target_height: float = 0.45,
  min_height: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward lifting front feet (FL, FR) cleanly off the ground."""
  asset: Entity = env.scene[asset_cfg.name]
  front_z = (
    asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
  )
  env.extras["log"]["Metrics/biped_front_foot_z_m"] = torch.mean(front_z)
  return torch.clamp(
    (front_z - min_height) / (target_height - min_height), 0.0, 1.0
  ).mean(dim=-1)


def biped_front_feet_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  grace_s: float = 0.6,
) -> torch.Tensor:
  """Penalize front-foot ground contact after the initial rear-up grace window."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_contact = (sensor.data.found > 0).float().mean(dim=-1)
  ep_time = env.episode_length_buf.float() * env.step_dt
  active = (ep_time > grace_s).float()
  return in_contact * active


def biped_rear_feet_stance(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.1,
  grace_s: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward grounded hind-leg support while upright (both feet when still, >=1 moving)."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  n_contact = (sensor.data.found > 0).float().sum(dim=-1)

  command = env.command_manager.get_command(command_name)
  assert command is not None
  total_cmd = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  is_moving = (total_cmd > command_threshold).float()

  stand_reward = n_contact * 0.5
  walk_reward = (n_contact >= 0.5).float()
  reward = is_moving * walk_reward + (1.0 - is_moving) * stand_reward

  ep_time = env.episode_length_buf.float() * env.step_dt
  gate = _upright_gate(asset.data.projected_gravity_b) * (ep_time > grace_s).float()
  return reward * gate


def biped_both_rear_airborne(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  grace_s: float = 0.4,
) -> torch.Tensor:
  """Penalize having both hind feet off the ground simultaneously (prevents hopping)."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  n_contact = (sensor.data.found > 0).float().sum(dim=-1)
  airborne = (n_contact < 0.5).float()
  ep_time = env.episode_length_buf.float() * env.step_dt
  return airborne * (ep_time > grace_s).float()


def biped_track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Upright-gated horizontal velocity tracking in singularity-free yaw frame."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  fwd_xy, left_xy = _horizontal_frame(asset.data.root_link_quat_w)
  lin_vel_w = asset.data.root_link_lin_vel_w
  v_fwd = torch.sum(lin_vel_w[:, :2] * fwd_xy, dim=-1)
  v_left = torch.sum(lin_vel_w[:, :2] * left_xy, dim=-1)
  v_z = lin_vel_w[:, 2]
  err_sq = (
    torch.square(command[:, 0] - v_fwd)
    + torch.square(command[:, 1] - v_left)
    + 1.5 * torch.square(v_z)
  )
  gate = _upright_gate(asset.data.projected_gravity_b)
  return gate * torch.exp(-err_sq / (std**2))


def biped_track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Upright-gated world yaw-rate tracking."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  w_yaw = asset.data.root_link_ang_vel_w[:, 2]
  err_sq = torch.square(command[:, 2] - w_yaw)
  gate = _upright_gate(asset.data.projected_gravity_b)
  return gate * torch.exp(-err_sq / (std**2))


def biped_rear_feet_gait(
  env: ManagerBasedRlEnv,
  period: float,
  offset: list[float],
  threshold: float,
  command_threshold: float,
  command_name: str,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Upright-gated alternating bipedal gait on hind legs when commanded to move."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  is_contact = sensor.data.current_contact_time > 0
  global_phase = ((env.episode_length_buf * env.step_dt) / period).unsqueeze(1)
  offsets = torch.as_tensor(offset, device=env.device, dtype=global_phase.dtype).view(
    1, -1
  )
  leg_phase = (global_phase + offsets) % 1.0
  is_stance = leg_phase < threshold
  reward = (is_stance == is_contact).float().mean(dim=1)

  command = env.command_manager.get_command(command_name)
  assert command is not None
  total_cmd = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  moving = (total_cmd > command_threshold).float()
  gate = _upright_gate(asset.data.projected_gravity_b)
  return reward * moving * gate


def biped_front_leg_pose(
  env: ManagerBasedRlEnv,
  target_pos: tuple[float, ...],
  std: float = 0.40,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Upright-gated reward for keeping lifted front legs neatly tucked."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q_tgt = torch.as_tensor(target_pos, device=env.device, dtype=q.dtype).unsqueeze(0)
  err_sq = torch.mean(torch.square((q - q_tgt) / std), dim=-1)
  gate = _upright_gate(asset.data.projected_gravity_b)
  return gate * torch.exp(-err_sq)


def biped_rear_hip_reg(
  env: ManagerBasedRlEnv,
  target_pos: tuple[float, ...],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Light L2 penalty on hind-hip abduction away from symmetric stance."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q_tgt = torch.as_tensor(target_pos, device=env.device, dtype=q.dtype).unsqueeze(0)
  return torch.sum(torch.square(q - q_tgt), dim=-1)


def biped_body_ang_vel_penalty(
  env: ManagerBasedRlEnv,
  grace_s: float = 0.8,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize roll/pitch angular velocity after the initial rear-up window."""
  asset: Entity = env.scene[asset_cfg.name]
  ep_time = env.episode_length_buf.float() * env.step_dt
  active = (ep_time > grace_s).float()
  return asset.data.root_link_ang_vel_w[:, :2].square().sum(dim=-1) * active


def biped_bad_orientation(
  env: ManagerBasedRlEnv,
  max_roll_deg: float = 45.0,
  max_backward_past_vertical_deg: float = 15.0,
  max_nose_down_deg: float = 45.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate on sideways roll, backward flip past vertical, or nose-down tip.

  Permits normal 4-leg stance (pitch 0 deg) through upright bipedal stance
  (pitch -65..-90 deg) up to -105 deg before terminating.
  """
  asset: Entity = env.scene[asset_cfg.name]
  proj_grav = asset.data.projected_gravity_b  # [B, 3]
  rolled_over = torch.abs(proj_grav[:, 1]) > math.sin(math.radians(max_roll_deg))
  flipped_back = proj_grav[:, 2] > math.sin(math.radians(max_backward_past_vertical_deg))
  nose_down = proj_grav[:, 0] > math.sin(math.radians(max_nose_down_deg))
  return rolled_over | flipped_back | nose_down
