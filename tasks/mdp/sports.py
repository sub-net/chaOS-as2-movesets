"""Apache-2.0 sport skill MDP terms for Unitree AS2 (handstand, sit-wave, backflip).

All three tasks preserve the exact 47D Flat actor observation contract
(base_ang_vel[3], projected_gravity[3], command[3], phase[2], joint_pos_rel[12],
joint_vel_rel[12], last_action[12]) and 12D FL/FR/RL/RR action contract so
exported ONNX policies hot-swap cleanly in ``live_mujoco_server.py``.

Body frame convention (verified against ``as2.xml``):
  +X forward (nose/LiDAR), +Y left (FL/RL), +Z up.
  - Nose-UP pitch by +theta (rotation by -theta about +Y):
      projected_gravity_b = [-sin(theta), 0, -cos(theta)].
  - Nose-DOWN pitch by +theta (rotation by +theta about +Y, handstand):
      projected_gravity_b = [+sin(theta), 0, -cos(theta)].
  - Backward somersault (backflip): negative body pitch rate (ang_vel_b[:, 1] < 0).
"""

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


# ---------------------------------------------------------------------------
# Shared phase observations & orientation helpers
# ---------------------------------------------------------------------------


def continuous_phase(
  env: ManagerBasedRlEnv,
  period: float = 0.6,
) -> torch.Tensor:
  """Always-ticking 2D sinusoidal phase [sin(2*pi*t/T), cos(2*pi*t/T)]."""
  global_phase = ((env.episode_length_buf.float() * env.step_dt) % period) / period
  angle = global_phase * (2.0 * math.pi)
  return torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)


def oneshot_semicircle_phase(
  env: ManagerBasedRlEnv,
  period: float = 2.4,
) -> torch.Tensor:
  """Clamped 2D semicircle phase [sin(pi*u), cos(pi*u)], u = clamp(t / T, 0, 1).

  Unambiguously separates launch start u=0 -> (0, +1) from post-landing settle
  u=1 -> (0, -1) for a memoryless 47D MLP executing a one-shot backflip.
  """
  t = env.episode_length_buf.float() * env.step_dt
  u = torch.clamp(t / period, 0.0, 1.0)
  angle = u * math.pi
  return torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)


def _horizontal_frame(root_quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Singularity-free horizontal (fwd_xy, left_xy) from body +Y (valid at +-90 deg pitch)."""
  left_b = torch.zeros(
    root_quat_w.shape[0], 3, device=root_quat_w.device, dtype=root_quat_w.dtype
  )
  left_b[:, 1] = 1.0
  left_w = quat_apply(root_quat_w, left_b)
  left_xy = left_w[:, :2]
  norm = torch.clamp(torch.norm(left_xy, dim=-1, keepdim=True), min=1e-6)
  left_xy = left_xy / norm
  fwd_xy = torch.stack((left_xy[:, 1], -left_xy[:, 0]), dim=-1)
  return fwd_xy, left_xy


# ---------------------------------------------------------------------------
# 1. Handstand (front-leg mirror of Unitree-AS2-Biped)
# ---------------------------------------------------------------------------


def _handstand_gate(
  proj_grav_b: torch.Tensor,
  low_sin: float = 0.50,
  high_sin: float = 0.85,
) -> torch.Tensor:
  """Smooth gate in [0, 1]: 0 below ~30 deg nose-down, 1 above ~58 deg nose-down."""
  sin_nose_down = proj_grav_b[:, 0]
  return torch.clamp((sin_nose_down - low_sin) / (high_sin - low_sin), 0.0, 1.0)


def handstand_upright_orientation(
  env: ManagerBasedRlEnv,
  target_pitch_deg: float = 72.0,
  sigma: float = 0.22,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward pitching nose (+X) DOWN toward target_pitch_deg with zero roll."""
  asset: Entity = env.scene[asset_cfg.name]
  proj_grav = asset.data.projected_gravity_b
  rad = math.radians(target_pitch_deg)
  # Nose down by +rad about +Y gives projected gravity = (+sin(rad), 0, -cos(rad)).
  target_g = torch.tensor(
    [math.sin(rad), 0.0, -math.cos(rad)],
    device=env.device,
    dtype=proj_grav.dtype,
  ).unsqueeze(0)
  dot = torch.sum(proj_grav * target_g, dim=-1)
  err_sq = torch.sum(torch.square(proj_grav - target_g), dim=-1)

  pitch_down_deg = torch.rad2deg(torch.asin(torch.clamp(proj_grav[:, 0], -1.0, 1.0)))
  env.extras["log"]["Metrics/handstand_pitch_down_deg"] = torch.mean(pitch_down_deg)
  return 0.45 * torch.clamp(dot, 0.0, 1.0) + 0.55 * torch.exp(-err_sq / (sigma**2))


def handstand_base_height(
  env: ManagerBasedRlEnv,
  target_height: float = 0.56,
  min_height: float = 0.30,
  sigma: float = 0.10,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward elevating base_link to inverted handstand height."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  env.extras["log"]["Metrics/handstand_base_height_m"] = torch.mean(z)
  linear = torch.clamp((z - min_height) / (target_height - min_height), 0.0, 1.0)
  peak = torch.exp(-torch.square((z - target_height) / sigma))
  return 0.45 * linear + 0.55 * peak


def handstand_rear_feet_height(
  env: ManagerBasedRlEnv,
  target_height: float = 0.55,
  min_height: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward lifting hind feet (RL, RR) cleanly into the air."""
  asset: Entity = env.scene[asset_cfg.name]
  rear_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
  env.extras["log"]["Metrics/handstand_rear_foot_z_m"] = torch.mean(rear_z)
  return torch.clamp(
    (rear_z - min_height) / (target_height - min_height), 0.0, 1.0
  ).mean(dim=-1)


def handstand_rear_feet_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  grace_s: float = 0.65,
) -> torch.Tensor:
  """Penalize hind-foot ground contact after initial kick-up grace window."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_contact = (sensor.data.found > 0).float().mean(dim=-1)
  ep_time = env.episode_length_buf.float() * env.step_dt
  return in_contact * (ep_time > grace_s).float()


def handstand_front_feet_stance(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.1,
  grace_s: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward grounded front-leg support while inverted (both when still, >=1 moving)."""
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
  gate = _handstand_gate(asset.data.projected_gravity_b) * (ep_time > grace_s).float()
  return reward * gate


def handstand_both_front_airborne(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  grace_s: float = 0.45,
) -> torch.Tensor:
  """Penalize having both front feet off the ground simultaneously."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  n_contact = (sensor.data.found > 0).float().sum(dim=-1)
  ep_time = env.episode_length_buf.float() * env.step_dt
  return (n_contact < 0.5).float() * (ep_time > grace_s).float()


def handstand_track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Handstand-gated horizontal velocity tracking in singularity-free yaw frame."""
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
  gate = _handstand_gate(asset.data.projected_gravity_b)
  return gate * torch.exp(-err_sq / (std**2))


def handstand_track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Handstand-gated world yaw-rate tracking."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  w_yaw = asset.data.root_link_ang_vel_w[:, 2]
  err_sq = torch.square(command[:, 2] - w_yaw)
  gate = _handstand_gate(asset.data.projected_gravity_b)
  return gate * torch.exp(-err_sq / (std**2))


def handstand_front_feet_gait(
  env: ManagerBasedRlEnv,
  period: float,
  offset: list[float],
  threshold: float,
  command_threshold: float,
  command_name: str,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Handstand-gated alternating front-leg gait when commanded to move."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  is_contact = sensor.data.current_contact_time > 0
  global_phase = ((env.episode_length_buf.float() * env.step_dt) / period).unsqueeze(1)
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
  gate = _handstand_gate(asset.data.projected_gravity_b)
  return reward * moving * gate


def handstand_rear_leg_pose(
  env: ManagerBasedRlEnv,
  target_pos: tuple[float, ...],
  std: float = 0.50,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Handstand-gated reward for keeping lifted hind legs neatly poised."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q_tgt = torch.as_tensor(target_pos, device=env.device, dtype=q.dtype).unsqueeze(0)
  err_sq = torch.mean(torch.square((q - q_tgt) / std), dim=-1)
  gate = _handstand_gate(asset.data.projected_gravity_b)
  return gate * torch.exp(-err_sq)


def handstand_bad_orientation(
  env: ManagerBasedRlEnv,
  max_roll_deg: float = 45.0,
  max_forward_past_vertical_deg: float = 18.0,
  max_nose_up_deg: float = 45.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate on sideways roll, forward somersault past vertical, or nose-up flip."""
  asset: Entity = env.scene[asset_cfg.name]
  proj_grav = asset.data.projected_gravity_b
  rolled_over = torch.abs(proj_grav[:, 1]) > math.sin(math.radians(max_roll_deg))
  flipped_fwd = proj_grav[:, 2] > math.sin(math.radians(max_forward_past_vertical_deg))
  nose_up = -proj_grav[:, 0] > math.sin(math.radians(max_nose_up_deg))
  return rolled_over | flipped_fwd | nose_up


# ---------------------------------------------------------------------------
# 2. Sit & Wave (RL/RR + FL tripod sit-back, FR paw lifted & waving > 0.45 m)
# ---------------------------------------------------------------------------


def _sit_gate(
  proj_grav_b: torch.Tensor,
  low_sin: float = 0.34,  # ~20 deg nose-up
  high_sin: float = 0.57,  # ~35 deg nose-up
) -> torch.Tensor:
  """Smooth gate in [0, 1] active once AS2 sits back nose-up."""
  sin_nose_up = -proj_grav_b[:, 0]
  return torch.clamp((sin_nose_up - low_sin) / (high_sin - low_sin), 0.0, 1.0)


def sit_wave_orientation(
  env: ManagerBasedRlEnv,
  target_pitch_deg: float = 42.0,
  sigma: float = 0.22,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward sitting back cleanly with nose pitched up ~35..50 deg and zero roll."""
  asset: Entity = env.scene[asset_cfg.name]
  proj_grav = asset.data.projected_gravity_b
  rad = math.radians(target_pitch_deg)
  target_g = torch.tensor(
    [-math.sin(rad), 0.0, -math.cos(rad)],
    device=env.device,
    dtype=proj_grav.dtype,
  ).unsqueeze(0)
  dot = torch.sum(proj_grav * target_g, dim=-1)
  err_sq = torch.sum(torch.square(proj_grav - target_g), dim=-1)

  pitch_up_deg = torch.rad2deg(torch.asin(torch.clamp(-proj_grav[:, 0], -1.0, 1.0)))
  env.extras["log"]["Metrics/sit_wave_pitch_up_deg"] = torch.mean(pitch_up_deg)
  return 0.40 * torch.clamp(dot, 0.0, 1.0) + 0.60 * torch.exp(-err_sq / (sigma**2))


def sit_wave_support_stance(
  env: ManagerBasedRlEnv,
  rear_sensor_name: str,
  fl_sensor_name: str,
  grace_s: float = 0.3,
) -> torch.Tensor:
  """Reward rock-solid tripod support: RL + RR + FL planted on the ground."""
  rear_sensor: ContactSensor = env.scene[rear_sensor_name]
  fl_sensor: ContactSensor = env.scene[fl_sensor_name]
  assert rear_sensor.data.found is not None and fl_sensor.data.found is not None
  rear_frac = (rear_sensor.data.found > 0).float().mean(dim=-1)
  fl_on = (fl_sensor.data.found > 0).float().mean(dim=-1)
  ep_time = env.episode_length_buf.float() * env.step_dt
  active = (ep_time > grace_s).float()
  env.extras["log"]["Metrics/sit_wave_tripod_frac"] = torch.mean(
    (2.0 * rear_frac + fl_on) / 3.0
  )
  return active * (0.65 * rear_frac + 0.35 * fl_on)


def sit_wave_fr_contact_penalty(
  env: ManagerBasedRlEnv,
  fr_sensor_name: str,
  grace_s: float = 0.4,
) -> torch.Tensor:
  """Penalize FR paw touching the ground once sit-wave has started."""
  fr_sensor: ContactSensor = env.scene[fr_sensor_name]
  assert fr_sensor.data.found is not None
  in_contact = (fr_sensor.data.found > 0).float().mean(dim=-1)
  ep_time = env.episode_length_buf.float() * env.step_dt
  return in_contact * (ep_time > grace_s).float()


def sit_wave_paw_height(
  env: ManagerBasedRlEnv,
  target_height: float = 0.62,
  min_height: float = 0.15,
  sigma: float = 0.12,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward raising FR paw cleanly above 0.45 m AGL (target ~0.62 m)."""
  asset: Entity = env.scene[asset_cfg.name]
  fr_z = asset.data.site_pos_w[:, asset_cfg.site_ids[0], 2] - env.scene.env_origins[:, 2]
  env.extras["log"]["Metrics/sit_wave_fr_foot_z_m"] = torch.mean(fr_z)
  linear = torch.clamp((fr_z - min_height) / (target_height - min_height), 0.0, 1.0)
  peak = torch.exp(-torch.square((fr_z - target_height) / sigma))
  above_45 = (fr_z >= 0.45).float()
  return 0.40 * linear + 0.35 * peak + 0.25 * above_45


def sit_wave_paw_oscillation(
  env: ManagerBasedRlEnv,
  period: float = 0.6,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  fr_site_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward smooth side-to-side and up-down FR paw waving locked to 2D phase."""
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  angle = ((t % period) / period) * (2.0 * math.pi)
  s = torch.sin(angle)
  c = torch.cos(angle)

  # asset_cfg joint order: (FR_hip_joint, FR_thigh_joint, FR_calf_joint).
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q_hip_tgt = -0.10 + 0.50 * s
  q_thigh_tgt = -1.35 + 0.26 * c
  q_calf_tgt = -1.25 + 0.28 * s

  err_sq = (
    torch.square((q[:, 0] - q_hip_tgt) / 0.28)
    + torch.square((q[:, 1] - q_thigh_tgt) / 0.35)
    + torch.square((q[:, 2] - q_calf_tgt) / 0.35)
  ) / 3.0

  fr_z = (
    asset.data.site_pos_w[:, fr_site_cfg.site_ids[0], 2] - env.scene.env_origins[:, 2]
  )
  lifted_gate = torch.clamp((fr_z - 0.32) / 0.16, 0.0, 1.0)
  gate = _sit_gate(asset.data.projected_gravity_b) * lifted_gate
  wave_score = torch.exp(-err_sq)
  env.extras["log"]["Metrics/sit_wave_track_score"] = torch.mean(wave_score * gate)
  return gate * wave_score


def sit_wave_base_stability(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize base XY drift and yaw spin so AS2 stays firmly planted while waving."""
  asset: Entity = env.scene[asset_cfg.name]
  v_xy_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_w[:, :2]), dim=-1)
  wz_sq = torch.square(asset.data.root_link_ang_vel_w[:, 2])
  return v_xy_sq + 0.5 * wz_sq


def sit_wave_bad_orientation(
  env: ManagerBasedRlEnv,
  max_roll_deg: float = 40.0,
  max_nose_up_deg: float = 80.0,
  max_nose_down_deg: float = 30.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate if AS2 rolls sideways, flips backward past 80 deg, or pitches nose-down."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  rolled = torch.abs(g[:, 1]) > math.sin(math.radians(max_roll_deg))
  flipped_back = (g[:, 2] > 0.0) | (-g[:, 0] > math.sin(math.radians(max_nose_up_deg)))
  nose_down = g[:, 0] > math.sin(math.radians(max_nose_down_deg))
  return rolled | flipped_back | nose_down


# ---------------------------------------------------------------------------
# 3. Backflip (timed crouch -> explosive 360 deg backward flip -> 4-paw settle)
# ---------------------------------------------------------------------------

_BF_CROUCH_END_S: float = 0.30
_BF_ROT_START_S: float = 0.30
_BF_ROT_END_S: float = 0.98
_BF_LAND_START_S: float = 1.02


def _ensure_backflip_tracker(env: ManagerBasedRlEnv) -> None:
  """Allocate and update per-env cumulative backward-pitch tracker once per step."""
  if not hasattr(env, "_bf_cum_pitch"):
    env._bf_cum_pitch = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    env._bf_reached_inverted = torch.zeros(
      env.num_envs, device=env.device, dtype=torch.bool
    )
    env._bf_peak_height = torch.zeros(
      env.num_envs, device=env.device, dtype=torch.float32
    )
    env._bf_peak_omega = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    env._bf_last_step = -1

  if env._bf_last_step == env.common_step_counter:
    return
  env._bf_last_step = env.common_step_counter

  # Safety net for envs on first step (reset event also zeroes immediately on reset).
  fresh = env.episode_length_buf <= 1
  if torch.any(fresh):
    env._bf_cum_pitch[fresh] = 0.0
    env._bf_reached_inverted[fresh] = False
    env._bf_peak_height[fresh] = 0.0
    env._bf_peak_omega[fresh] = 0.0

  asset: Entity = env.scene["robot"]
  # Backward pitch has ang_vel_b[:, 1] < 0, so back_omega > 0 during backflip.
  back_omega = -asset.data.root_link_ang_vel_b[:, 1]
  env._bf_cum_pitch += back_omega * env.step_dt

  g_b = asset.data.projected_gravity_b
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  env._bf_reached_inverted |= (g_b[:, 2] > 0.60) & (env._bf_cum_pitch > 2.2)
  env._bf_peak_height = torch.maximum(env._bf_peak_height, z)
  env._bf_peak_omega = torch.maximum(env._bf_peak_omega, back_omega)

  env.extras["log"]["Metrics/backflip_cum_deg"] = torch.rad2deg(
    torch.mean(env._bf_cum_pitch)
  )
  env.extras["log"]["Metrics/backflip_inverted_rate"] = (
    env._bf_reached_inverted.float().mean()
  )
  env.extras["log"]["Metrics/backflip_peak_z_m"] = torch.mean(env._bf_peak_height)
  env.extras["log"]["Metrics/backflip_peak_omega"] = torch.mean(env._bf_peak_omega)


def reset_backflip_tracker(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
) -> None:
  """Event callback: reset cumulative backflip rotation metrics on episode reset."""
  if not hasattr(env, "_bf_cum_pitch"):
    return
  env._bf_cum_pitch[env_ids] = 0.0
  env._bf_reached_inverted[env_ids] = False
  env._bf_peak_height[env_ids] = 0.0
  env._bf_peak_omega[env_ids] = 0.0


def _backflip_ref_angle(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Smooth C1 reference backward rotation alpha_ref(t) in [0, 2*pi] and its rate."""
  dur = _BF_ROT_END_S - _BF_ROT_START_S
  s = torch.clamp((t - _BF_ROT_START_S) / dur, 0.0, 1.0)
  alpha = (2.0 * math.pi) * 0.5 * (1.0 - torch.cos(math.pi * s))
  d_alpha = (
    (math.pi * math.pi / dur)
    * torch.sin(math.pi * s)
    * ((t >= _BF_ROT_START_S) & (t <= _BF_ROT_END_S)).float()
  )
  return alpha, d_alpha


def backflip_crouch(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  target_z: float = 0.21,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 1 (0..0.30 s): crouch low with 4 feet grounded to load spring energy."""
  _ensure_backflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = (t < _BF_CROUCH_END_S).float()

  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  upright = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.75) / 0.25, 0.0, 1.0)
  feet_frac = (sensor.data.found > 0).float().mean(dim=-1)
  crouch_z = torch.exp(-torch.square((z - target_z) / 0.07))
  no_early_hop = torch.exp(-torch.square(torch.clamp(asset.data.root_link_lin_vel_w[:, 2] - 0.3, min=0.0) / 0.8))
  return in_stage * upright * no_early_hop * (0.45 * feet_frac + 0.55 * crouch_z)


def backflip_launch_impulse(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 2 (0.28..0.58 s): explosive upward launch + strong backward pitch angular impulse."""
  _ensure_backflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = ((t >= 0.28) & (t <= 0.58)).float()

  vz = torch.clamp(asset.data.root_link_lin_vel_w[:, 2], 0.0, 2.8) / 2.2
  back_omega = torch.clamp(-asset.data.root_link_ang_vel_b[:, 1], 0.0, 16.0) / 11.0
  # Strongly emphasize backward angular impulse alongside upward launch.
  return in_stage * (0.30 * vz + 0.55 * back_omega + 0.15 * torch.minimum(vz, back_omega))


def backflip_air_tuck(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  target_calf_rad: float = -2.45,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 3 (0.40..0.90 s): tuck all 4 calves tightly in midair to halve pitch inertia."""
  _ensure_backflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = ((t >= 0.40) & (t <= 0.90)).float()
  airborne = (sensor.data.found <= 0).float().mean(dim=-1)
  # Natural joint order: calf indices are 2, 5, 8, 11.
  q_calf = asset.data.joint_pos[:, (2, 5, 8, 11)]
  tuck = torch.exp(-torch.mean(torch.square((q_calf - target_calf_rad) / 0.55), dim=-1))
  return in_stage * airborne * tuck


def backflip_air_height(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  target_peak_z: float = 0.78,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 3 (0.38..0.98 s): clean airborne apex (~0.78 m) with all 4 feet tucked off ground."""
  _ensure_backflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = ((t >= 0.38) & (t <= 0.98)).float()

  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  h_ramp = torch.clamp((z - 0.35) / (target_peak_z - 0.35), 0.0, 1.0)
  h_peak = torch.exp(-torch.square((z - target_peak_z) / 0.28))
  airborne = (sensor.data.found <= 0).float().mean(dim=-1)
  in_peak = ((t >= 0.44) & (t <= 0.88)).float()
  return in_stage * (0.35 * h_ramp + 0.30 * h_peak + 0.35 * in_peak * airborne)


def backflip_rotation_track(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 3 (0.30..1.08 s): monotonic 360 deg backward spin + exact gravity trajectory."""
  _ensure_backflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = ((t >= _BF_ROT_START_S) & (t <= 1.08)).float()

  alpha_ref, d_alpha_ref = _backflip_ref_angle(t)
  g_ref = torch.stack(
    (-torch.sin(alpha_ref), torch.zeros_like(alpha_ref), -torch.cos(alpha_ref)),
    dim=-1,
  )
  g_b = asset.data.projected_gravity_b
  g_err_sq = torch.sum(torch.square(g_b - g_ref), dim=-1)
  g_track = torch.exp(-g_err_sq / (0.50**2))

  # Non-vanishing monotonic progress from 0 -> 2*pi (penalizes stopping at 180-240 deg).
  mono_prog = torch.clamp(env._bf_cum_pitch / (2.0 * math.pi), 0.0, 1.0)
  over_pen = torch.clamp((env._bf_cum_pitch - 6.65) / 1.5, 0.0, 1.0)
  mono_score = torch.clamp(mono_prog - over_pen, 0.0, 1.0)

  back_omega = -asset.data.root_link_ang_vel_b[:, 1]
  omega_track = torch.exp(-torch.square((back_omega - d_alpha_ref) / 6.0))

  return in_stage * (0.35 * g_track + 0.45 * mono_score + 0.20 * omega_track)


def backflip_landing_settle(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  target_z: float = 0.33,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Stage 4 (t >= 1.02 s): huge upright 4-paw settle reward strictly gated on completed flip."""
  _ensure_backflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = (t >= _BF_LAND_START_S).float()

  # Anti-cheat gate: only reward landing if AS2 truly inverted & rotated >= ~300 deg backward.
  did_flip = (
    env._bf_reached_inverted
    & (env._bf_cum_pitch >= 5.25)
    & (env._bf_cum_pitch <= 7.55)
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
    (did_flip > 0.5) & (upright_cos > 0.90) & (feet_frac >= 0.75) & (t >= 1.35)
  ).float()
  env.extras["log"]["Metrics/backflip_clean_land_rate"] = landed_clean.mean()

  return (
    in_stage
    * did_flip
    * upright
    * (0.25 + 0.25 * h_score + 0.20 * feet_frac + 0.15 * all4 + 0.15 * calm)
  )


def backflip_landing_pose(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Post-landing default standing joint pose reward (strictly gated on completed flip)."""
  _ensure_backflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = (t >= 1.06).float()
  did_flip = (env._bf_reached_inverted & (env._bf_cum_pitch >= 5.25)).float()
  q_err = asset.data.joint_pos - asset.data.default_joint_pos
  return in_stage * did_flip * torch.exp(-torch.mean(torch.square(q_err / 0.45), dim=-1))


def backflip_overrotation_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excess spin past 360 deg and residual angular velocity after landing."""
  _ensure_backflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  in_stage = (t >= 1.02).float()
  excess = torch.clamp(env._bf_cum_pitch - (2.0 * math.pi + 0.30), min=0.0)
  spin_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b), dim=-1)
  return in_stage * (2.5 * torch.square(excess) + 0.08 * spin_sq)


def backflip_planar_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep the backflip cleanly in the sagittal XZ plane (penalize roll, yaw, lateral drift)."""
  asset: Entity = env.scene[asset_cfg.name]
  roll_sq = torch.square(asset.data.projected_gravity_b[:, 1])
  wx_wz_sq = torch.square(asset.data.root_link_ang_vel_b[:, 0]) + torch.square(
    asset.data.root_link_ang_vel_b[:, 2]
  )
  vy_sq = torch.square(asset.data.root_link_lin_vel_w[:, 1])
  return 4.0 * roll_sq + 0.15 * wx_wz_sq + 0.5 * vy_sq


def backflip_lr_symmetry_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Encourage left-right symmetry (FL==FR, RL==RR) so takeoff has zero twist."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos
  # Natural joint order: FL(0,1,2), FR(3,4,5), RL(6,7,8), RR(9,10,11).
  # Hip signs are opposite (FL/RL negative vs FR/RR positive), thigh & calf match.
  err = (
    torch.square(q[:, 0] + q[:, 3])
    + torch.square(q[:, 1] - q[:, 4])
    + torch.square(q[:, 2] - q[:, 5])
    + torch.square(q[:, 6] + q[:, 9])
    + torch.square(q[:, 7] - q[:, 10])
    + torch.square(q[:, 8] - q[:, 11])
  )
  return err


def backflip_nonfoot_contact_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "nonfoot_ground_touch",
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Strong penalty for head/base/thigh/calf hitting the floor at any point."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    return (force_mag > force_threshold).any(dim=-1).float().sum(dim=-1)
  assert data.found is not None
  return (data.found > 0).float().sum(dim=-1)


def backflip_bad_roll_or_crash(
  env: ManagerBasedRlEnv,
  sensor_name: str = "nonfoot_ground_touch",
  max_roll_deg: float = 55.0,
  crash_force_threshold: float = 35.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate on severe sideways roll, hard body crash, or failed post-landing upright."""
  _ensure_backflip_tracker(env)
  asset: Entity = env.scene[asset_cfg.name]
  t = env.episode_length_buf.float() * env.step_dt
  g = asset.data.projected_gravity_b
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]

  bad_roll = torch.abs(g[:, 1]) > math.sin(math.radians(max_roll_deg))

  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    hard_hit = (torch.norm(data.force_history, dim=-1) > crash_force_threshold).any(
      dim=-1
    ).any(dim=-1)
  else:
    assert data.found is not None
    hard_hit = (data.found > 0).any(dim=-1)
  crashed = hard_hit & (t > 0.25)

  # Terminate if belly hits floor during flight/landing or fails to recover upright after 1.55 s.
  low_crash = (z < 0.14) & (t > 0.48)
  failed_land = (t > 1.55) & (-g[:, 2] < 0.65)
  return bad_roll | crashed | low_crash | failed_land
