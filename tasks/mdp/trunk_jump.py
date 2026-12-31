"""Kia e-Niro open-trunk perception-guided jump terrain and MDP terms for Unitree AS2.

Coordinate frame & verified 2018/2019 Kia e-Niro trunk geometry (metric/SI):
  - Robot approaches along +X toward the rear bumper plane at ``x = x_bumper``.
  - Approach ground: 0..3.5 m behind bumper, slope randomized across [-4.8, +4.8] deg.
  - Rear bumper face: vertical 0..H_sill (nominal H_sill = 0.74 m; curriculum ramps
    0.25 -> 0.78 m with dense coverage of 0.68..0.78 m for sim-to-real robustness).
  - Flush loading sill & flat trunk floor: depth = 1.38 m (0.82 m flat + 0.56 m folded
    seats), clear width = 1.05 m (y in [-0.525, +0.525] m), height = H_sill.
  - Overhead roof-header pinch ceiling (body ``trunk_overhead``, geom group 1):
    z_bottom = H_sill + 0.68 m (1.42 m above ground at H_sill = 0.74 m),
    starting at d_in = 0.44 m into trunk.
  - Overhead tailgate latch (body ``trunk_overhead``, geom group 1):
    z_bottom = H_sill + 0.84 m (1.58 m above ground at H_sill = 0.74 m),
    at d_in = 0.00..0.20 m.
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
from mjlab.sensor import ContactSensor, GridPatternCfg
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.utils.lab_api.math import quat_from_euler_xyz

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# 8-rung curriculum ladder: immediate hop-up (0.28 m) ramping smoothly to the full
# Kia e-Niro 74.0 cm flush loading sill + 78 cm over-spec margin (top 3 rungs: 0.70, 0.74, 0.78 m).
TRUNK_SILL_HEIGHTS: tuple[float, ...] = (
  0.28,
  0.36,
  0.45,
  0.54,
  0.62,
  0.70,
  0.74,
  0.78,
)

# 5 approach-slope columns spanning +-5.0 deg (positive = uphill toward bumper).
TRUNK_SLOPE_DEGS: tuple[float, ...] = (-5.0, -2.5, 0.0, 2.5, 5.0)

# Courtyard-focused (pitch_deg, roll_deg) columns for warm-start v3 fine-tune:
# covers level, downhill, and sloped courtyard approach (+3.90 deg uphill, +3.20 deg left-up roll)
# plus over-spec uphill/cross-slope margins (+5.0 deg, +-3.2 deg).
TRUNK_COURTYARD_SILL_HEIGHTS: tuple[float, ...] = (0.62, 0.70, 0.74, 0.78)
TRUNK_COURTYARD_SLOPES: tuple[tuple[float, float], ...] = (
  (-5.0, 0.0),
  (0.0, 0.0),
  (3.9, 0.0),
  (3.9, 3.2),
  (5.0, 3.2),
  (5.0, -3.2),
)

# Fixed patch geometry offsets (meters).
TRUNK_PATCH_SIZE: tuple[float, float] = (8.0, 4.0)
TRUNK_BUMPER_LOCAL_X: float = 4.2
TRUNK_SPAWN_BEHIND_BUMPER_M: float = 1.4
TRUNK_DEPTH_M: float = 1.38
TRUNK_CLEAR_HALF_WIDTH_M: float = 0.525
TRUNK_ROOF_CLEARANCE_M: float = 0.68  # 1.42 m at 0.74 m sill
TRUNK_ROOF_START_DIN_M: float = 0.44
TRUNK_LATCH_CLEARANCE_M: float = 0.84  # 1.58 m at 0.74 m sill
TRUNK_LATCH_END_DIN_M: float = 0.20

_OVERHEAD_GEOM_COUNTER = 0


@dataclass
class ElevatedGridPatternCfg(GridPatternCfg):
  """Downward grid ray pattern launched from ``z_offset`` above the sensor frame.

  Raising the ray launch height above the 78 cm trunk sill prevents ``mj_ray`` from
  spawning inside solid vertical obstacles (which would otherwise ignore the sill box
  and hit the ground plane below). Because ``height_scan`` computes ``frame_z - hit_z``,
  returned heights keep the exact same 187D semantic contract as standard ``GridPatternCfg``
  (positive below ``base_link``, negative for obstacles above ``base_link``).
  """

  z_offset: float = 1.25

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    local_offsets, local_directions = super().generate_rays(mj_model, device)
    local_offsets[:, 2] = self.z_offset
    return local_offsets, local_directions


@dataclass(kw_only=True)
class KiaEniroTrunkTerrainCfg(SubTerrainCfg):
  """Procedural Kia e-Niro open-trunk sub-terrain with curriculum sill height."""

  slope_deg: float = 0.0
  roll_deg: float = 0.0
  sill_heights: tuple[float, ...] = TRUNK_SILL_HEIGHTS
  fixed_sill_height: float | None = None

  def _sill_for_difficulty(self, difficulty: float) -> float:
    if self.fixed_sill_height is not None:
      return float(self.fixed_sill_height)
    n = len(self.sill_heights)
    idx = int(round(max(0.0, min(1.0, float(difficulty))) * (n - 1)))
    return float(self.sill_heights[idx])

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    global _OVERHEAD_GEOM_COUNTER
    body = spec.body("terrain")
    overhead = spec.body("trunk_overhead")
    if overhead is None:
      overhead = spec.worldbody.add_body(name="trunk_overhead")

    sx, sy = self.size
    y_c = sy * 0.5
    x_b = TRUNK_BUMPER_LOCAL_X
    h_sill = self._sill_for_difficulty(difficulty)
    theta = math.radians(self.slope_deg)
    phi = math.radians(self.roll_deg)

    geoms: list[TerrainGeometry] = []

    # 1. Sloped approach/landing ground: x in [0, x_b], meeting (x_b, y_c, 0.0) cleanly.
    # Rotation R = Rx(+phi) @ Ry(-theta):
    #   +slope_deg = uphill toward +X (bumper); +roll_deg = +Y left side higher.
    approach_len = x_b + 0.05
    approach_thick = 0.40
    cp, sp = math.cos(-0.5 * theta), math.sin(-0.5 * theta)
    cr, sr = math.cos(0.5 * phi), math.sin(0.5 * phi)
    # Quaternion product q_roll * q_pitch (w, x, y, z): i*j = +k.
    q_slope = (cr * cp, sr * cp, cr * sp, sr * sp)
    ct, st = math.cos(theta), math.sin(theta)
    cf, sf = math.cos(phi), math.sin(phi)
    # Local offset from top-front-center (+0.5*L, 0, +0.5*T) to box center (0, 0, 0) is (-0.5*L, 0, -0.5*T).
    lx, lz = -0.5 * approach_len, -0.5 * approach_thick
    # Apply Ry(-theta) then Rx(+phi):
    rx = ct * lx - st * lz
    rz_mid = st * lx + ct * lz
    pos_ax = x_b + rx
    pos_ay = y_c - sf * rz_mid
    pos_az = cf * rz_mid
    g_approach = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(pos_ax, pos_ay, pos_az),
      quat=q_slope,
      size=(0.5 * approach_len, 0.5 * sy, 0.5 * approach_thick),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_approach, color=(0.42, 0.44, 0.46, 1.0)))

    # 2. Flat ground apron under & beside the vehicle (x in [x_b, sx]).
    apron_len = sx - x_b
    g_apron = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(x_b + 0.5 * apron_len, y_c, -0.20),
      size=(0.5 * apron_len, 0.5 * sy, 0.20),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_apron, color=(0.35, 0.37, 0.40, 1.0)))

    # 3. Rear bumper + flush loading sill + flat trunk floor (depth 1.38 m, width 1.05 m).
    g_trunk_floor = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(x_b + 0.5 * TRUNK_DEPTH_M, y_c, 0.5 * h_sill),
      size=(0.5 * TRUNK_DEPTH_M, TRUNK_CLEAR_HALF_WIDTH_M, 0.5 * h_sill),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_trunk_floor, color=(0.24, 0.52, 0.36, 1.0)))

    # 4. Left & right trunk sidewalls (1.05 m clear opening between inner faces).
    wall_thick = 0.40
    wall_len = TRUNK_DEPTH_M + 0.22
    wall_top = h_sill + TRUNK_LATCH_CLEARANCE_M
    for sign in (-1.0, 1.0):
      g_wall = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(
          x_b + 0.5 * wall_len,
          y_c + sign * (TRUNK_CLEAR_HALF_WIDTH_M + 0.5 * wall_thick),
          0.5 * wall_top,
        ),
        size=(0.5 * wall_len, 0.5 * wall_thick, 0.5 * wall_top),
        group=0,
      )
      geoms.append(TerrainGeometry(geom=g_wall, color=(0.22, 0.28, 0.38, 1.0)))

    # 5. Front bulkhead / folded-seat stop wall at d_in = 1.38 m.
    bulk_thick = 0.22
    bulk_half_w = TRUNK_CLEAR_HALF_WIDTH_M + wall_thick
    g_bulk = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(x_b + TRUNK_DEPTH_M + 0.5 * bulk_thick, y_c, 0.5 * wall_top),
      size=(0.5 * bulk_thick, bulk_half_w, 0.5 * wall_top),
      group=0,
    )
    geoms.append(TerrainGeometry(geom=g_bulk, color=(0.22, 0.28, 0.38, 1.0)))

    # 6. CRITICAL overhead roof-header pinch ceiling (group=1, body="trunk_overhead").
    # Bottom face at z = h_sill + 0.68 m (1.42 m at 0.74 m sill), d_in >= 0.44 m.
    roof_len = wall_len - TRUNK_ROOF_START_DIN_M
    roof_thick = 0.16
    roof_z_bot = h_sill + TRUNK_ROOF_CLEARANCE_M
    _OVERHEAD_GEOM_COUNTER += 1
    g_roof = overhead.add_geom(
      name=f"trunk_overhead_roof_{_OVERHEAD_GEOM_COUNTER}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(
        x_b + TRUNK_ROOF_START_DIN_M + 0.5 * roof_len,
        y_c,
        roof_z_bot + 0.5 * roof_thick,
      ),
      size=(0.5 * roof_len, bulk_half_w, 0.5 * roof_thick),
      group=1,
      mass=0.0,
    )
    geoms.append(TerrainGeometry(geom=g_roof, color=(0.82, 0.22, 0.18, 0.90)))

    # 7. Overhead tailgate latch obstacle (group=1, body="trunk_overhead").
    # Bottom face at z = h_sill + 0.84 m (1.58 m at 0.74 m sill), d_in in [0.00, 0.20] m.
    latch_thick = 0.12
    latch_z_bot = h_sill + TRUNK_LATCH_CLEARANCE_M
    _OVERHEAD_GEOM_COUNTER += 1
    g_latch = overhead.add_geom(
      name=f"trunk_overhead_latch_{_OVERHEAD_GEOM_COUNTER}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(
        x_b + 0.5 * TRUNK_LATCH_END_DIN_M,
        y_c,
        latch_z_bot + 0.5 * latch_thick,
      ),
      size=(0.5 * TRUNK_LATCH_END_DIN_M, TRUNK_CLEAR_HALF_WIDTH_M, 0.5 * latch_thick),
      group=1,
      mass=0.0,
    )
    geoms.append(TerrainGeometry(geom=g_latch, color=(0.90, 0.45, 0.12, 0.90)))

    origin = np.array([x_b - TRUNK_SPAWN_BEHIND_BUMPER_M, y_c, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geoms)


def make_kia_eniro_trunk_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Build 12-row x 5-column curriculum grid of Kia e-Niro open trunks."""
  if play:
    return TerrainGeneratorCfg(
      size=TRUNK_PATCH_SIZE,
      border_width=4.0,
      num_rows=1,
      num_cols=1,
      curriculum=False,
      sub_terrains={
        "trunk_nominal": KiaEniroTrunkTerrainCfg(
          proportion=1.0,
          slope_deg=0.0,
          fixed_sill_height=0.74,
        ),
      },
      add_lights=True,
    )
  sub_terrains = {
    f"trunk_slope_{i}": KiaEniroTrunkTerrainCfg(
      proportion=0.2,
      slope_deg=slope_deg,
      sill_heights=TRUNK_SILL_HEIGHTS,
    )
    for i, slope_deg in enumerate(TRUNK_SLOPE_DEGS)
  }
  return TerrainGeneratorCfg(
    size=TRUNK_PATCH_SIZE,
    border_width=6.0,
    num_rows=len(TRUNK_SILL_HEIGHTS),
    num_cols=len(TRUNK_SLOPE_DEGS),
    curriculum=True,
    sub_terrains=sub_terrains,
    add_lights=True,
  )


def make_kia_eniro_trunk_courtyard_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Build 4-row x 6-column courtyard-biased Kia e-Niro trunk-jump terrain (0.62..0.78 m).

  Focuses warm-start fine-tuning on full 74 cm+ sill height and sloped
  courtyard approach (+3.90 deg uphill pitch, +3.20 deg left-up roll) while preserving
  flat, downhill (-5 deg), and over-spec uphill (+5 deg, +-3.2 deg roll) generalization.
  """
  if play:
    return TerrainGeneratorCfg(
      size=TRUNK_PATCH_SIZE,
      border_width=4.0,
      num_rows=1,
      num_cols=1,
      curriculum=False,
      sub_terrains={
        "trunk_courtyard": KiaEniroTrunkTerrainCfg(
          proportion=1.0,
          slope_deg=3.9,
          roll_deg=3.2,
          fixed_sill_height=0.74,
        ),
      },
      add_lights=True,
    )
  sub_terrains = {
    f"trunk_cy_{i}": KiaEniroTrunkTerrainCfg(
      proportion=1.0 / len(TRUNK_COURTYARD_SLOPES),
      slope_deg=pitch_deg,
      roll_deg=roll_deg,
      sill_heights=TRUNK_COURTYARD_SILL_HEIGHTS,
    )
    for i, (pitch_deg, roll_deg) in enumerate(TRUNK_COURTYARD_SLOPES)
  }
  return TerrainGeneratorCfg(
    size=TRUNK_PATCH_SIZE,
    border_width=6.0,
    num_rows=len(TRUNK_COURTYARD_SILL_HEIGHTS),
    num_cols=len(TRUNK_COURTYARD_SLOPES),
    curriculum=True,
    sub_terrains=sub_terrains,
    add_lights=True,
  )


def _get_trunk_state(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, ...]:
  """Return per-env (d_in, lat_err, root_z, sill_h, x_bumper_w, y_c_w)."""
  asset: Entity = env.scene["robot"]
  terrain = env.scene.terrain
  assert terrain is not None and env.scene.env_origins is not None

  origins = env.scene.env_origins  # (x_bumper - 1.4, y_c, 0.0)
  x_bumper_w = origins[:, 0] + TRUNK_SPAWN_BEHIND_BUMPER_M
  y_c_w = origins[:, 1]

  root_pos = asset.data.root_link_pos_w
  d_in = root_pos[:, 0] - x_bumper_w
  lat_err = torch.abs(root_pos[:, 1] - y_c_w)
  root_z = root_pos[:, 2] - origins[:, 2]

  if terrain.terrain_levels is not None and terrain.max_terrain_level == len(TRUNK_SILL_HEIGHTS):
    sill_table = torch.tensor(
      TRUNK_SILL_HEIGHTS, device=env.device, dtype=root_pos.dtype
    )
    sill_h = sill_table[terrain.terrain_levels.clamp(0, len(TRUNK_SILL_HEIGHTS) - 1)]
  elif terrain.terrain_levels is not None and terrain.max_terrain_level == len(
    TRUNK_COURTYARD_SILL_HEIGHTS
  ):
    sill_table = torch.tensor(
      TRUNK_COURTYARD_SILL_HEIGHTS, device=env.device, dtype=root_pos.dtype
    )
    sill_h = sill_table[
      terrain.terrain_levels.clamp(0, len(TRUNK_COURTYARD_SILL_HEIGHTS) - 1)
    ]
  else:
    sill_h = torch.full_like(root_z, 0.74)

  return d_in, lat_err, root_z, sill_h, x_bumper_w, y_c_w


def _active_jump_gate(env: ManagerBasedRlEnv, command_name: str = "twist") -> torch.Tensor:
  """1.0 when commanded forward into the trunk (vx > 0.2), else 0.0."""
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  return (cmd[:, 0] > 0.2).float()


def reset_trunk_approach(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  dist_behind_range: tuple[float, float] = (0.95, 2.05),
  y_range: tuple[float, float] = (-0.20, 0.20),
  yaw_range: tuple[float, float] = (-0.20, 0.20),
  stand_height: float = 0.34,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Spawn AS2 cleanly on the sloped approach ground behind the Kia e-Niro bumper."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None and env.scene.env_origins is not None

  n = len(env_ids)
  device = env.device
  dtype = asset.data.root_link_pos_w.dtype

  d_behind = torch.empty(n, device=device, dtype=dtype).uniform_(*dist_behind_range)
  y_off = torch.empty(n, device=device, dtype=dtype).uniform_(*y_range)
  yaw = torch.empty(n, device=device, dtype=dtype).uniform_(*yaw_range)

  origins = env.scene.env_origins[env_ids]
  x_bumper = origins[:, 0] + TRUNK_SPAWN_BEHIND_BUMPER_M
  y_c = origins[:, 1]
  z_b = origins[:, 2]

  if terrain.terrain_types is not None and len(TRUNK_SLOPE_DEGS) == int(
    terrain.terrain_origins.shape[1]
  ):
    slope_table = torch.tensor(
      [math.tan(math.radians(d)) for d in TRUNK_SLOPE_DEGS],
      device=device,
      dtype=dtype,
    )
    tan_slope = slope_table[terrain.terrain_types[env_ids].clamp(0, len(TRUNK_SLOPE_DEGS) - 1)]
    tan_roll = torch.zeros(n, device=device, dtype=dtype)
  elif terrain.terrain_types is not None and len(TRUNK_COURTYARD_SLOPES) == int(
    terrain.terrain_origins.shape[1]
  ):
    pitch_table = torch.tensor(
      [
        math.tan(math.radians(p)) / math.cos(math.radians(r))
        for p, r in TRUNK_COURTYARD_SLOPES
      ],
      device=device,
      dtype=dtype,
    )
    roll_table = torch.tensor(
      [math.tan(math.radians(r)) for _, r in TRUNK_COURTYARD_SLOPES],
      device=device,
      dtype=dtype,
    )
    t_idx = terrain.terrain_types[env_ids].clamp(0, len(TRUNK_COURTYARD_SLOPES) - 1)
    tan_slope = pitch_table[t_idx]
    tan_roll = roll_table[t_idx]
  else:
    tan_slope = torch.zeros(n, device=device, dtype=dtype)
    tan_roll = torch.zeros(n, device=device, dtype=dtype)

  # Positive slope_deg is uphill toward bumper; positive roll_deg raises +Y left side.
  z_ground = z_b - d_behind * tan_slope + y_off * tan_roll

  pos = torch.stack((x_bumper - d_behind, y_c + y_off, z_ground + stand_height), dim=-1)
  zeros = torch.zeros(n, device=device, dtype=dtype)
  quat = quat_from_euler_xyz(zeros, zeros, yaw)
  root_pose = torch.cat((pos, quat), dim=-1)
  root_vel = torch.zeros((n, 6), device=device, dtype=dtype)

  asset.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)


def trunk_jump_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  overhead_sensor_name: str = "overhead_contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Promote envs only on clean 4/4-foot trunk landing with 0 overhead collisions."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_levels is not None

  d_in, lat_err, root_z, sill_h, x_bumper_w, y_c_w = _get_trunk_state(env)
  d_in_e = d_in[env_ids]
  lat_e = lat_err[env_ids]
  rz_e = root_z[env_ids]
  sh_e = sill_h[env_ids]
  xb_e = x_bumper_w[env_ids]
  yc_e = y_c_w[env_ids]

  # Foot sites check (strict 4/4 feet cleanly on deck inside trunk width & depth).
  foot_pos = asset.data.site_pos_w[env_ids][:, asset_cfg.site_ids, :]  # [K, 4, 3]
  feet_on = (
    (foot_pos[..., 0] > xb_e.unsqueeze(1) + 0.03)
    & (foot_pos[..., 0] < xb_e.unsqueeze(1) + TRUNK_DEPTH_M)
    & (torch.abs(foot_pos[..., 1] - yc_e.unsqueeze(1)) < TRUNK_CLEAR_HALF_WIDTH_M)
    & (foot_pos[..., 2] > sh_e.unsqueeze(1) - 0.04)
  )
  num_feet_on = feet_on.sum(dim=-1)

  overhead_sensor: ContactSensor = env.scene[overhead_sensor_name]
  assert overhead_sensor.data.found is not None
  hit_overhead = (overhead_sensor.data.found[env_ids] > 0).any(dim=-1)

  upright = asset.data.projected_gravity_b[env_ids, 2] < -0.75
  cmd = env.command_manager.get_command("twist")
  assert cmd is not None
  cmd_active = cmd[env_ids, 0] > 0.2
  succeeded = (
    cmd_active
    & (d_in_e > 0.35)
    & (d_in_e < 1.32)
    & (lat_e < 0.42)
    & (rz_e > sh_e + 0.16)
    & (num_feet_on == 4)
    & upright
    & (~hit_overhead)
  )
  # Hysteresis: only demote on clear failure (<2 feet on deck, stuck behind sill, or roof hit)
  # so envs actively learning the hind-leg vault stay on the challenging rung.
  failed = cmd_active & (
    (d_in_e < 0.10) | (rz_e < sh_e + 0.08) | (num_feet_on < 2) | hit_overhead
  )

  if env.common_step_counter == 0:
    succeeded = torch.zeros_like(succeeded)
    failed = torch.zeros_like(failed)

  # Wrap mastered top-rung envs into the top 2 Kia e-Niro rows (0.74, 0.78 m) so
  # converged agents concentrate heavily on full 74 cm+ clearance across all slopes/distances.
  levels = terrain.terrain_levels[env_ids] + succeeded.long() - failed.long()
  top_start = max(0, terrain.max_terrain_level - 2)
  wrapped = torch.randint(
    top_start, terrain.max_terrain_level, levels.shape, device=env.device
  )
  levels = torch.where(levels >= terrain.max_terrain_level, wrapped, levels.clamp(min=0))
  terrain.terrain_levels[env_ids] = levels
  terrain.env_origins[env_ids] = terrain.terrain_origins[
    terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
  ]

  active_sills = (
    TRUNK_COURTYARD_SILL_HEIGHTS
    if terrain.max_terrain_level == len(TRUNK_COURTYARD_SILL_HEIGHTS)
    else TRUNK_SILL_HEIGHTS
  )
  sill_table = torch.tensor(
    active_sills, device=env.device, dtype=torch.float32
  )
  all_sills = sill_table[terrain.terrain_levels.clamp(0, len(active_sills) - 1)]
  mean_level = terrain.terrain_levels.float().mean()
  mean_sill = all_sills.mean()
  pct_ge_74cm = (all_sills >= 0.739).float().mean()
  env.extras["log"]["Metrics/trunk_sill_height_m"] = mean_sill
  env.extras["log"]["Metrics/trunk_pct_ge_74cm"] = pct_ge_74cm
  env.extras["log"]["Metrics/trunk_success_rate"] = succeeded.float().mean()
  return mean_level


def trunk_approach_progress(
  env: ManagerBasedRlEnv,
  target_din: float = 0.80,
  sigma: float = 0.55,
  command_name: str = "twist",
) -> torch.Tensor:
  """Tight progress reward peaking inside trunk (capped before bumper to kill parking optimum)."""
  d_in, lat_err, root_z, sill_h, _, _ = _get_trunk_state(env)
  gate = _active_jump_gate(env, command_name)
  # Cap approach credit at d_in = -0.35 m so parking against the bumper pays zero extra reward.
  approaching = torch.clamp((torch.clamp(d_in, max=-0.35) + 2.2) / 1.85, 0.0, 1.0) * 0.20
  inside_peak = torch.exp(-torch.square((d_in - target_din) / sigma)) * (
    (d_in > 0.0) & (root_z > sill_h + 0.10)
  ).float()
  y_term = torch.exp(-torch.square(lat_err / 0.40))
  return gate * (approaching + inside_peak) * y_term


def trunk_forward_vel(
  env: ManagerBasedRlEnv,
  target_din: float = 0.70,
  max_vel: float = 2.4,
  command_name: str = "twist",
) -> torch.Tensor:
  """Reward forward world-X velocity until AS2 clears the sill and enters the trunk."""
  asset: Entity = env.scene["robot"]
  d_in, lat_err, _, _, _, _ = _get_trunk_state(env)
  gate = _active_jump_gate(env, command_name)
  not_yet_in = (d_in < target_din).float()
  aligned = torch.exp(-torch.square(lat_err / 0.35))
  vx_w = torch.clamp(asset.data.root_link_lin_vel_w[:, 0], -0.4, max_vel)
  return gate * not_yet_in * aligned * vx_w


def trunk_centerline_align(
  env: ManagerBasedRlEnv,
  sigma: float = 0.25,
) -> torch.Tensor:
  """Penalize lateral offset from the 1.05 m Kia e-Niro trunk centerline (no free idle reward)."""
  del sigma
  _, lat_err, _, _, _, _ = _get_trunk_state(env)
  return torch.square(lat_err)


def trunk_front_paws_reach(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str = "twist",
) -> torch.Tensor:
  """Stage-2 dense shaping: lift & hook front paws (FR, FL) cleanly onto the trunk sill top."""
  asset: Entity = env.scene[asset_cfg.name]
  d_in, lat_err, root_z, sill_h, x_bumper_w, y_c_w = _get_trunk_state(env)
  gate = _active_jump_gate(env, command_name)

  in_zone = ((d_in > -0.95) & (d_in < 1.30) & (lat_err < 0.45)).float()
  under_roof = (root_z < sill_h + 0.48).float()

  # asset_cfg.site_names = ("FR", "FL", "RR", "RL") with preserve_order=True -> [:2] are front.
  front_pos = asset.data.site_pos_w[:, asset_cfg.site_ids[:2], :]  # [B, 2, 3]
  dx = torch.clamp((x_bumper_w.unsqueeze(1) + 0.18) - front_pos[..., 0], min=0.0)
  dz = torch.clamp((sill_h.unsqueeze(1) + 0.02) - front_pos[..., 2], min=0.0)
  reach_shape = torch.exp(-(dx + 2.0 * dz) / 0.45).mean(dim=-1)

  front_on = (
    (front_pos[..., 0] > x_bumper_w.unsqueeze(1) + 0.02)
    & (front_pos[..., 0] < x_bumper_w.unsqueeze(1) + TRUNK_DEPTH_M - 0.02)
    & (torch.abs(front_pos[..., 1] - y_c_w.unsqueeze(1)) < TRUNK_CLEAR_HALF_WIDTH_M)
    & (front_pos[..., 2] >= sill_h.unsqueeze(1) - 0.03)
  ).float().mean(dim=-1)

  env.extras["log"]["Metrics/trunk_front_feet_on"] = front_on.mean()
  return gate * in_zone * under_roof * (0.45 * reach_shape + 0.55 * front_on)


def trunk_hind_paws_clear(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str = "twist",
) -> torch.Tensor:
  """Stage-4 dense shaping: tuck & vault hind paws (RR, RL) over the vertical sill onto deck."""
  asset: Entity = env.scene[asset_cfg.name]
  d_in, lat_err, root_z, sill_h, x_bumper_w, y_c_w = _get_trunk_state(env)
  gate = _active_jump_gate(env, command_name)

  in_zone = ((d_in > -0.65) & (d_in < 1.32) & (lat_err < 0.45)).float()
  under_roof = (root_z < sill_h + 0.48).float()

  # asset_cfg.site_names = ("FR", "FL", "RR", "RL") with preserve_order=True -> [2:4] are hind.
  hind_pos = asset.data.site_pos_w[:, asset_cfg.site_ids[2:4], :]  # [B, 2, 3]
  dx = torch.clamp((x_bumper_w.unsqueeze(1) + 0.14) - hind_pos[..., 0], min=0.0)
  dz = torch.clamp((sill_h.unsqueeze(1) + 0.02) - hind_pos[..., 2], min=0.0)
  clear_shape = torch.exp(-(dx + 2.0 * dz) / 0.45).mean(dim=-1)

  hind_on = (
    (hind_pos[..., 0] > x_bumper_w.unsqueeze(1) + 0.02)
    & (hind_pos[..., 0] < x_bumper_w.unsqueeze(1) + TRUNK_DEPTH_M - 0.02)
    & (torch.abs(hind_pos[..., 1] - y_c_w.unsqueeze(1)) < TRUNK_CLEAR_HALF_WIDTH_M)
    & (hind_pos[..., 2] >= sill_h.unsqueeze(1) - 0.03)
  ).float().mean(dim=-1)

  env.extras["log"]["Metrics/trunk_hind_feet_on"] = hind_on.mean()
  return gate * in_zone * under_roof * (0.35 * clear_shape + 0.65 * hind_on)


def trunk_jump_lift(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str = "twist",
) -> torch.Tensor:
  """Stage-3 reward: explosive upward launch + lifting base over the sill under roof clearance."""
  asset: Entity = env.scene[asset_cfg.name]
  d_in, lat_err, root_z, sill_h, _, _ = _get_trunk_state(env)
  gate = _active_jump_gate(env, command_name)

  in_takeoff_zone = ((d_in > -0.75) & (d_in < 0.85) & (lat_err < 0.45)).float()

  # Base elevation toward sill_h + 0.26 m, weighted strongly as torso crosses bumper plane
  # (prevents farming base height by rearing in place behind the bumper).
  base_progress = torch.clamp((root_z - 0.34) / torch.clamp(sill_h, min=0.15), 0.0, 1.0)
  over_sill_weight = torch.clamp((d_in + 0.55) / 0.65, 0.20, 1.0)

  # Reward explosive upward launch velocity right in front of the bumper while below sill + 0.30 m.
  vz_w = torch.clamp(asset.data.root_link_lin_vel_w[:, 2], 0.0, 3.5)
  launch_zone = ((d_in > -0.70) & (d_in < 0.25) & (root_z < sill_h + 0.30)).float()
  launch_bonus = 0.65 * launch_zone * (vz_w / 2.5)

  under_roof = (root_z < sill_h + 0.46).float()
  return gate * in_takeoff_zone * under_roof * (base_progress * over_sill_weight + launch_bonus)


def trunk_feet_on_floor(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str = "twist",
) -> torch.Tensor:
  """Fraction of the 4 feet cleanly atop the trunk floor + step bonus for 4/4 on deck."""
  asset: Entity = env.scene[asset_cfg.name]
  _, _, _, sill_h, x_bumper_w, y_c_w = _get_trunk_state(env)
  gate = _active_jump_gate(env, command_name)

  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]  # [B, 4, 3]
  on_x = (foot_pos[..., 0] > x_bumper_w.unsqueeze(1) + 0.03) & (
    foot_pos[..., 0] < x_bumper_w.unsqueeze(1) + TRUNK_DEPTH_M - 0.02
  )
  on_y = torch.abs(foot_pos[..., 1] - y_c_w.unsqueeze(1)) < TRUNK_CLEAR_HALF_WIDTH_M
  on_z = foot_pos[..., 2] > sill_h.unsqueeze(1) - 0.04
  on_mask = on_x & on_y & on_z
  frac = on_mask.float().mean(dim=-1)
  all4 = on_mask.all(dim=-1).float()
  env.extras["log"]["Metrics/trunk_feet_on_floor"] = frac.mean()
  env.extras["log"]["Metrics/trunk_all4_feet_rate"] = all4.mean()
  return gate * (0.65 * frac + 0.35 * all4)


def trunk_settled_in_cavity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Large steady bonus when all 4 feet + upright body are settled inside the Kia e-Niro trunk."""
  asset: Entity = env.scene[asset_cfg.name]
  d_in, lat_err, root_z, sill_h, x_bumper_w, y_c_w = _get_trunk_state(env)

  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
  all_feet_on = (
    (foot_pos[..., 0] > x_bumper_w.unsqueeze(1) + 0.04)
    & (foot_pos[..., 0] < x_bumper_w.unsqueeze(1) + TRUNK_DEPTH_M - 0.02)
    & (torch.abs(foot_pos[..., 1] - y_c_w.unsqueeze(1)) < TRUNK_CLEAR_HALF_WIDTH_M)
    & (foot_pos[..., 2] > sill_h.unsqueeze(1) - 0.04)
  ).all(dim=-1)

  in_box = (
    (d_in > 0.35)
    & (d_in < 1.22)
    & (lat_err < 0.38)
    & (root_z > sill_h + 0.16)
    & (root_z < sill_h + 0.48)
    & all_feet_on
  )
  upright = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.72) / 0.28, 0.0, 1.0)
  stand_h = torch.exp(-torch.square((root_z - (sill_h + 0.28)) / 0.12))
  speed = torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=-1)
  calm = torch.exp(-torch.square(speed / 0.40))

  settled = in_box.float() * upright * (0.25 + 0.35 * stand_h + 0.40 * calm)
  env.extras["log"]["Metrics/trunk_settled_rate"] = in_box.float().mean()
  return settled


def trunk_overhead_clearance_penalty(
  env: ManagerBasedRlEnv,
  head_offset_m: float = 0.18,
  safe_margin_below_roof_m: float = 0.16,
) -> torch.Tensor:
  """Smooth quadratic penalty if head/LiDAR top approaches the 1.42 m roof-header ceiling."""
  d_in, _, root_z, sill_h, _, _ = _get_trunk_state(env)
  z_top = root_z + head_offset_m
  z_ceiling_soft = sill_h + TRUNK_ROOF_CLEARANCE_M - safe_margin_below_roof_m
  in_cavity_zone = (d_in > -0.10).float()
  excess = torch.clamp(z_top - z_ceiling_soft, min=0.0)
  return in_cavity_zone * torch.square(excess)


def trunk_overhead_contact_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "overhead_contact",
  force_threshold: float = 1.0,
) -> torch.Tensor:
  """Hard penalty for ANY contact with Kia e-Niro roof header (142 cm) or tailgate latch (158 cm)."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1).any(dim=-1).float()
  else:
    assert data.found is not None
    hit = (data.found > 0).any(dim=-1).float()
  env.extras["log"]["Metrics/trunk_overhead_hit_rate"] = hit.mean()
  return hit


def trunk_heading_align_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize yaw deviation from +X (trunk axis) without penalizing nose-up jump pitch."""
  asset: Entity = env.scene[asset_cfg.name]
  # Body +Y (left) should stay aligned with world +Y = (0, 1, 0).
  q = asset.data.root_link_quat_w
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  # Second column of rotation matrix (world direction of body +Y):
  ly_x = 2.0 * (x * y - z * w)
  ly_y = 1.0 - 2.0 * (x * x + z * z)
  norm = torch.clamp(torch.hypot(ly_x, ly_y), min=1e-6)
  cos_yaw = ly_y / norm
  return 1.0 - cos_yaw


def trunk_roll_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize lateral body roll while allowing nose-up pitch during jump takeoff."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.projected_gravity_b[:, 1])


def trunk_nonfoot_contact_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "nonfoot_ground_touch",
  force_threshold: float = 15.0,
) -> torch.Tensor:
  """Soft penalty for belly/thigh scraping bumper/ground (encourages clean jump without killing exploration)."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    return (force_mag > force_threshold).any(dim=-1).float().sum(dim=-1)
  assert data.found is not None
  return (data.found > 0).float().sum(dim=-1)


def trunk_bad_orientation(
  env: ManagerBasedRlEnv,
  max_roll_deg: float = 60.0,
  max_nose_up_deg: float = 85.0,
  max_nose_down_deg: float = 70.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate if AS2 rolls over or flips upside-down while allowing athletic nose-up takeoff."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  bad_roll = torch.abs(g[:, 1]) > math.sin(math.radians(max_roll_deg))
  upside_down = g[:, 2] > 0.05
  too_nose_down = g[:, 0] > math.sin(math.radians(max_nose_down_deg))
  too_nose_up = (-g[:, 0] > math.sin(math.radians(max_nose_up_deg))) & (g[:, 2] > -0.05)
  return bad_roll | upside_down | too_nose_down | too_nose_up


# ---------------------------------------------------------------------------
# In-Trunk Lie-Down / Crouch-Pack (47D Flat obs)
# ---------------------------------------------------------------------------

# Symmetrical transport crouch matching real AS2 STANDDOWN (~0.155 m base height,
# ~0.27 m total height including LiDAR dome, all 4 feet firmly planted).
# Natural joint order: FL(0,1,2), FR(3,4,5), RL(6,7,8), RR(9,10,11).
LIE_DOWN_TARGET_Q: tuple[float, ...] = (
  -0.06,
  1.32,
  -2.52,
  0.06,
  1.32,
  -2.52,
  -0.06,
  1.32,
  -2.52,
  0.06,
  1.32,
  -2.52,
)


def lie_down_height(
  env: ManagerBasedRlEnv,
  target_height: float = 0.155,
  sigma: float = 0.045,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward folding smoothly down to transport crouch base height (~0.155 m)."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  upright = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.80) / 0.20, 0.0, 1.0)
  env.extras["log"]["Metrics/lie_down_base_z_m"] = torch.mean(z)
  return upright * torch.exp(-torch.square((z - target_height) / sigma))


def lie_down_pose(
  env: ManagerBasedRlEnv,
  target_pos: tuple[float, ...] = LIE_DOWN_TARGET_Q,
  std: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward symmetrical 4-leg folded transport crouch joint angles."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos
  q_tgt = torch.as_tensor(target_pos, device=env.device, dtype=q.dtype).unsqueeze(0)
  err_sq = torch.mean(torch.square((q - q_tgt) / std), dim=-1)
  return torch.exp(-err_sq)


def lie_down_feet_stance(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
  """Reward keeping all 4 paws planted steadily on the trunk deck while crouched."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  frac = (sensor.data.found > 0).float().mean(dim=-1)
  all4 = (sensor.data.found > 0).all(dim=-1).float()
  return 0.60 * frac + 0.40 * all4


def lie_down_upright(
  env: ManagerBasedRlEnv,
  sigma: float = 0.16,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep body level (wide sigma tolerates +-6 deg parked courtyard car tilt)."""
  asset: Entity = env.scene[asset_cfg.name]
  g_xy_sq = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=-1)
  return torch.exp(-g_xy_sq / (sigma**2))


def lie_down_calm(
  env: ManagerBasedRlEnv,
  crouch_threshold_z: float = 0.21,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward rock-steady zero-drift hold once folded below crouch_threshold_z."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  crouched = (z < crouch_threshold_z).float()
  v_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_w), dim=-1)
  w_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b), dim=-1)
  dq_sq = torch.mean(torch.square(asset.data.joint_vel), dim=-1)
  calm = torch.exp(-v_sq / (0.15**2) - w_sq / (0.40**2) - dq_sq / (1.0**2))
  env.extras["log"]["Metrics/lie_down_packed_rate"] = (
    (z < 0.19) & (-asset.data.projected_gravity_b[:, 2] > 0.94)
  ).float().mean()
  return crouched * calm


def lie_down_soft_descent(
  env: ManagerBasedRlEnv,
  max_descent_speed: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize slamming downward too fast during crouch transition."""
  asset: Entity = env.scene[asset_cfg.name]
  down_speed = -asset.data.root_link_lin_vel_w[:, 2]
  excess = torch.clamp(down_speed - max_descent_speed, min=0.0)
  return torch.square(excess)


# ---------------------------------------------------------------------------
# Kia e-Niro Open-Trunk Jump-Out (234D elevated height_scan)
# ---------------------------------------------------------------------------

# 7-rung drop curriculum: 28 cm (instant step-off) -> 74 cm Kia e-Niro sill + 78 cm margin.
TRUNK_EXIT_SILL_HEIGHTS: tuple[float, ...] = (
  0.28,
  0.40,
  0.52,
  0.62,
  0.70,
  0.74,
  0.78,
)

# 5 landing-slope (pitch_deg, roll_deg) columns spanning +-6.0 deg pitch and +-3.2 deg roll
# (includes sloped courtyard +3.9 deg / +3.2 deg = downhill exit!).
TRUNK_EXIT_SLOPES: tuple[tuple[float, float], ...] = (
  (-6.0, 0.0),
  (-3.0, -3.2),
  (0.0, 0.0),
  (3.9, 3.2),
  (6.0, 3.2),
)


def make_kia_eniro_trunk_exit_terrain_cfg(play: bool = False) -> TerrainGeneratorCfg:
  """Build 6-row x 5-column Kia e-Niro trunk-exit curriculum terrain."""
  if play:
    return TerrainGeneratorCfg(
      size=TRUNK_PATCH_SIZE,
      border_width=4.0,
      num_rows=1,
      num_cols=1,
      curriculum=False,
      sub_terrains={
        "trunk_exit_nominal": KiaEniroTrunkTerrainCfg(
          proportion=1.0,
          slope_deg=3.9,
          roll_deg=3.2,
          fixed_sill_height=0.74,
        ),
      },
      add_lights=True,
    )
  sub_terrains = {
    f"trunk_exit_slope_{i}": KiaEniroTrunkTerrainCfg(
      proportion=1.0 / len(TRUNK_EXIT_SLOPES),
      slope_deg=pitch_deg,
      roll_deg=roll_deg,
      sill_heights=TRUNK_EXIT_SILL_HEIGHTS,
    )
    for i, (pitch_deg, roll_deg) in enumerate(TRUNK_EXIT_SLOPES)
  }
  return TerrainGeneratorCfg(
    size=TRUNK_PATCH_SIZE,
    border_width=6.0,
    num_rows=len(TRUNK_EXIT_SILL_HEIGHTS),
    num_cols=len(TRUNK_EXIT_SLOPES),
    curriculum=True,
    sub_terrains=sub_terrains,
    add_lights=True,
  )


def _get_trunk_exit_state(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, ...]:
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
    TRUNK_EXIT_SILL_HEIGHTS
  ):
    sill_table = torch.tensor(
      TRUNK_EXIT_SILL_HEIGHTS, device=env.device, dtype=root_pos.dtype
    )
    sill_h = sill_table[
      terrain.terrain_levels.clamp(0, len(TRUNK_EXIT_SILL_HEIGHTS) - 1)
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

  # Outside bumper (d_in < 0), sloped ground elevation relative to z_b is d_in * tan_slope + dy * tan_roll.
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


def reset_trunk_exit(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  din_range: tuple[float, float] = (0.28, 0.92),
  y_range: tuple[float, float] = (-0.16, 0.16),
  yaw_jitter_rad: float = 0.25,
  stand_height: float = 0.34,
  crouch_prob: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Spawn AS2 inside Kia e-Niro trunk facing outward (yaw ~ pi) under 142 cm roof header.

  With probability ``crouch_prob``, initializes in the folded transport crouch so
  ``as2-trunk-exit-v1`` can seamlessly stand up from ``as2-lie-down-v1`` and jump out.
  """
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None and env.scene.env_origins is not None

  n = len(env_ids)
  device = env.device
  dtype = asset.data.root_link_pos_w.dtype

  d_in = torch.empty(n, device=device, dtype=dtype).uniform_(*din_range)
  y_off = torch.empty(n, device=device, dtype=dtype).uniform_(*y_range)
  yaw = math.pi + torch.empty(n, device=device, dtype=dtype).uniform_(
    -yaw_jitter_rad, yaw_jitter_rad
  )

  origins = env.scene.env_origins[env_ids]
  x_bumper = origins[:, 0] + TRUNK_SPAWN_BEHIND_BUMPER_M
  y_c = origins[:, 1]
  z_b = origins[:, 2]

  if terrain.terrain_levels is not None and terrain.max_terrain_level == len(
    TRUNK_EXIT_SILL_HEIGHTS
  ):
    sill_table = torch.tensor(TRUNK_EXIT_SILL_HEIGHTS, device=device, dtype=dtype)
    sill_h = sill_table[
      terrain.terrain_levels[env_ids].clamp(0, len(TRUNK_EXIT_SILL_HEIGHTS) - 1)
    ]
  else:
    sill_h = torch.full((n,), 0.74, device=device, dtype=dtype)

  is_crouch = torch.rand(n, device=device) < crouch_prob
  init_h = torch.where(
    is_crouch,
    torch.full((n,), 0.175, device=device, dtype=dtype),
    torch.full((n,), stand_height, device=device, dtype=dtype),
  )

  pos = torch.stack((x_bumper + d_in, y_c + y_off, z_b + sill_h + init_h), dim=-1)
  zeros = torch.zeros(n, device=device, dtype=dtype)
  quat = quat_from_euler_xyz(zeros, zeros, yaw)
  root_pose = torch.cat((pos, quat), dim=-1)
  root_vel = torch.zeros((n, 6), device=device, dtype=dtype)

  asset.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

  # Set matching joint positions (standing + jitter, or folded crouch + small jitter).
  q_def = asset.data.default_joint_pos[env_ids]
  q_crouch = torch.as_tensor(LIE_DOWN_TARGET_Q, device=device, dtype=dtype).unsqueeze(0)
  q_base = torch.where(is_crouch.unsqueeze(-1), q_crouch, q_def)
  q_jitter = torch.empty_like(q_base).uniform_(-0.08, 0.08)
  q_init = q_base + q_jitter
  # Clamp inside soft limits.
  limits = asset.data.soft_joint_pos_limits[env_ids]
  q_init = torch.clamp(q_init, limits[..., 0], limits[..., 1])
  dq_init = torch.zeros_like(q_init)
  asset.write_joint_state_to_sim(q_init, dq_init, env_ids=env_ids)


def trunk_exit_levels(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  overhead_sensor_name: str = "overhead_contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Promote envs only on clean 4/4-foot upright landing outside bumper with 0 roof hits."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_levels is not None

  (
    d_in,
    lat_err,
    root_z,
    _,
    z_ground,
    tan_slope,
    tan_roll,
    x_bumper_w,
    y_c_w,
    z_b,
  ) = _get_trunk_exit_state(env)
  d_in_e = d_in[env_ids]
  lat_e = lat_err[env_ids]
  rz_e = root_z[env_ids]
  zg_e = z_ground[env_ids]
  ts_e = tan_slope[env_ids]
  tr_e = tan_roll[env_ids]
  xb_e = x_bumper_w[env_ids]
  yc_e = y_c_w[env_ids]
  zb_e = z_b[env_ids]

  foot_pos = asset.data.site_pos_w[env_ids][:, asset_cfg.site_ids, :]  # [K, 4, 3]
  foot_d_in = foot_pos[..., 0] - xb_e.unsqueeze(1)
  foot_dy = foot_pos[..., 1] - yc_e.unsqueeze(1)
  foot_zg = zb_e.unsqueeze(1) + foot_d_in * ts_e.unsqueeze(1) + foot_dy * tr_e.unsqueeze(1)
  feet_landed = (
    (foot_d_in < -0.06)
    & (foot_d_in > -3.40)
    & (torch.abs(foot_pos[..., 2] - foot_zg) < 0.12)
  )
  num_feet_landed = feet_landed.sum(dim=-1)

  overhead_sensor: ContactSensor = env.scene[overhead_sensor_name]
  assert overhead_sensor.data.found is not None
  hit_overhead = (overhead_sensor.data.found[env_ids] > 0).any(dim=-1)

  upright = asset.data.projected_gravity_b[env_ids, 2] < -0.85
  cmd = env.command_manager.get_command("twist")
  assert cmd is not None
  cmd_active = cmd[env_ids, 0] > 0.2

  succeeded = (
    cmd_active
    & (d_in_e < -0.45)
    & (d_in_e > -3.20)
    & (lat_e < 0.85)
    & ((rz_e - zg_e) > 0.19)
    & (num_feet_landed == 4)
    & upright
    & (~hit_overhead)
  )
  failed = cmd_active & (
    (d_in_e > 0.05) | (num_feet_landed < 2) | (~upright) | hit_overhead
  )

  if env.common_step_counter == 0:
    succeeded = torch.zeros_like(succeeded)
    failed = torch.zeros_like(failed)

  levels = terrain.terrain_levels[env_ids] + succeeded.long() - failed.long()
  top_start = max(0, terrain.max_terrain_level - 2)
  wrapped = torch.randint(
    top_start, terrain.max_terrain_level, levels.shape, device=env.device
  )
  levels = torch.where(levels >= terrain.max_terrain_level, wrapped, levels.clamp(min=0))
  terrain.terrain_levels[env_ids] = levels
  terrain.env_origins[env_ids] = terrain.terrain_origins[
    terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
  ]

  sill_table = torch.tensor(
    TRUNK_EXIT_SILL_HEIGHTS, device=env.device, dtype=torch.float32
  )
  all_sills = sill_table[
    terrain.terrain_levels.clamp(0, len(TRUNK_EXIT_SILL_HEIGHTS) - 1)
  ]
  env.extras["log"]["Metrics/trunk_exit_sill_height_m"] = all_sills.mean()
  env.extras["log"]["Metrics/trunk_exit_pct_ge_74cm"] = (all_sills >= 0.739).float().mean()
  env.extras["log"]["Metrics/trunk_exit_success_rate"] = succeeded.float().mean()
  return terrain.terrain_levels.float().mean()


def trunk_exit_progress(
  env: ManagerBasedRlEnv,
  target_din: float = -1.25,
  sigma: float = 0.70,
  command_name: str = "twist",
) -> torch.Tensor:
  """Dense progress reward from inside trunk out onto courtyard (anti-parking shaped)."""
  d_in, lat_err, root_z, _, z_ground, _, _, _, _, _ = _get_trunk_exit_state(env)
  gate = _active_jump_gate(env, command_name)
  # Cap inside-trunk progress tightly so parking at the sill edge pays almost zero.
  inside_prog = torch.clamp((1.0 - torch.clamp(d_in, min=0.20)) / 0.80, 0.0, 1.0) * 0.15
  # Strong continuous pull once crossing bumper plane (d_in < 0.10) out onto courtyard.
  outside_prog = torch.clamp((0.10 - d_in) / 1.25, 0.0, 1.0) * 0.85 * (
    (root_z - z_ground) > 0.14
  ).float()
  landed_peak = torch.exp(-torch.square((d_in - target_din) / sigma)) * (
    (d_in < -0.35) & ((root_z - z_ground) > 0.18)
  ).float()
  y_term = torch.exp(-torch.square(lat_err / 0.55))
  return gate * (inside_prog + outside_prog + landed_peak) * y_term


def trunk_exit_stay_inside_penalty(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
) -> torch.Tensor:
  """Penalize lingering inside the trunk when commanded to exit (kills edge-parking)."""
  d_in, _, _, _, _, _, _, _, _, _ = _get_trunk_exit_state(env)
  gate = _active_jump_gate(env, command_name)
  return gate * (d_in > -0.05).float()


def trunk_exit_outward_vel(
  env: ManagerBasedRlEnv,
  stop_din: float = -1.05,
  max_vel: float = 2.2,
  command_name: str = "twist",
) -> torch.Tensor:
  """Reward controlled outward (-X) velocity until AS2 clears the bumper and lands."""
  asset: Entity = env.scene["robot"]
  d_in, lat_err, _, _, _, _, _, _, _, _ = _get_trunk_exit_state(env)
  gate = _active_jump_gate(env, command_name)
  not_yet_out = (d_in > stop_din).float()
  aligned = torch.exp(-torch.square(lat_err / 0.45))
  v_out = torch.clamp(-asset.data.root_link_lin_vel_w[:, 0], -0.4, max_vel)
  return gate * not_yet_out * aligned * v_out


def trunk_exit_drop_control(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str = "twist",
) -> torch.Tensor:
  """Keep pitch & roll level ONLY after clearing the sill (d_in < -0.10) to prevent nose-diving."""
  asset: Entity = env.scene[asset_cfg.name]
  d_in, _, _, _, _, _, _, _, _, _ = _get_trunk_exit_state(env)
  gate = _active_jump_gate(env, command_name)
  past_sill = ((d_in > -1.40) & (d_in < -0.10)).float()
  g = asset.data.projected_gravity_b
  pitch_score = torch.exp(-torch.square(g[:, 0] / 0.35))
  roll_score = torch.exp(-torch.square(g[:, 1] / 0.22))
  upright = (-g[:, 2] > 0.72).float()
  return gate * past_sill * upright * pitch_score * roll_score


def trunk_exit_feet_on_courtyard(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  command_name: str = "twist",
) -> torch.Tensor:
  """Fraction of the 4 feet cleanly landed outside bumper + bonus for 4/4 on courtyard."""
  asset: Entity = env.scene[asset_cfg.name]
  _, _, _, _, _, tan_slope, tan_roll, x_bumper_w, y_c_w, z_b = _get_trunk_exit_state(env)
  gate = _active_jump_gate(env, command_name)
  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]  # [B, 4, 3]
  foot_d_in = foot_pos[..., 0] - x_bumper_w.unsqueeze(1)
  foot_dy = foot_pos[..., 1] - y_c_w.unsqueeze(1)
  foot_zg = (
    z_b.unsqueeze(1) + foot_d_in * tan_slope.unsqueeze(1) + foot_dy * tan_roll.unsqueeze(1)
  )
  on_mask = (
    (foot_d_in < -0.05)
    & (foot_d_in > -3.40)
    & (torch.abs(foot_pos[..., 2] - foot_zg) < 0.12)
  )
  frac = on_mask.float().mean(dim=-1)
  all4 = on_mask.all(dim=-1).float()
  env.extras["log"]["Metrics/trunk_exit_all4_landed"] = all4.mean()
  return gate * (0.65 * frac + 0.35 * all4)


def trunk_exit_landed_settled(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Large steady bonus when all 4 feet + upright body settle cleanly on the sloped courtyard."""
  asset: Entity = env.scene[asset_cfg.name]
  (
    d_in,
    lat_err,
    root_z,
    _,
    z_ground,
    tan_slope,
    tan_roll,
    x_bumper_w,
    y_c_w,
    z_b,
  ) = _get_trunk_exit_state(env)

  foot_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :]  # [B, 4, 3]
  foot_d_in = foot_pos[..., 0] - x_bumper_w.unsqueeze(1)
  foot_dy = foot_pos[..., 1] - y_c_w.unsqueeze(1)
  foot_zg = z_b.unsqueeze(1) + foot_d_in * tan_slope.unsqueeze(1) + foot_dy * tan_roll.unsqueeze(1)
  feet_on_ground = (
    (foot_d_in < -0.06)
    & (foot_d_in > -3.40)
    & (torch.abs(foot_pos[..., 2] - foot_zg) < 0.10)
  )
  all_feet_landed = feet_on_ground.all(dim=-1)
  feet_frac = feet_on_ground.float().mean(dim=-1)

  h_agl = root_z - z_ground
  in_landing_zone = (
    (d_in < -0.45)
    & (d_in > -2.80)
    & (lat_err < 0.75)
    & (h_agl > 0.19)
    & (h_agl < 0.48)
    & all_feet_landed
  )
  upright = torch.clamp((-asset.data.projected_gravity_b[:, 2] - 0.80) / 0.20, 0.0, 1.0)
  stand_h = torch.exp(-torch.square((h_agl - 0.31) / 0.09))
  speed = torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=-1)
  calm = torch.exp(-torch.square(speed / 0.45))

  env.extras["log"]["Metrics/trunk_exit_feet_landed"] = feet_frac.mean()
  env.extras["log"]["Metrics/trunk_exit_settled_rate"] = in_landing_zone.float().mean()
  return in_landing_zone.float() * upright * (0.25 + 0.35 * stand_h + 0.40 * calm)


def trunk_exit_overhead_clearance_penalty(
  env: ManagerBasedRlEnv,
  head_offset_m: float = 0.18,
  safe_margin_below_roof_m: float = 0.16,
) -> torch.Tensor:
  """Smooth quadratic penalty if head/LiDAR approaches the 1.42 m roof header while exiting."""
  d_in, _, root_z, sill_h, _, _, _, _, _, _ = _get_trunk_exit_state(env)
  z_top = root_z + head_offset_m
  z_ceiling_soft = sill_h + TRUNK_ROOF_CLEARANCE_M - safe_margin_below_roof_m
  in_cavity_zone = (d_in > -0.15).float()
  excess = torch.clamp(z_top - z_ceiling_soft, min=0.0)
  return in_cavity_zone * torch.square(excess)


def trunk_exit_heading_align_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize yaw deviation from -X (outward toward open tailgate)."""
  asset: Entity = env.scene[asset_cfg.name]
  # When facing -X (yaw = pi), body +Y (left) points along world -Y = (0, -1, 0).
  q = asset.data.root_link_quat_w
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  ly_x = 2.0 * (x * y - z * w)
  ly_y = 1.0 - 2.0 * (x * x + z * z)
  norm = torch.clamp(torch.hypot(ly_x, ly_y), min=1e-6)
  cos_out_yaw = -ly_y / norm
  return 1.0 - cos_out_yaw


def trunk_exit_bad_orientation(
  env: ManagerBasedRlEnv,
  max_roll_deg: float = 55.0,
  max_nose_up_deg: float = 65.0,
  max_nose_down_deg: float = 65.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate if AS2 tumbles, nose-dives, or rolls over during the 74 cm trunk exit."""
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  bad_roll = torch.abs(g[:, 1]) > math.sin(math.radians(max_roll_deg))
  upside_down = g[:, 2] > 0.0
  too_nose_down = g[:, 0] > math.sin(math.radians(max_nose_down_deg))
  too_nose_up = -g[:, 0] > math.sin(math.radians(max_nose_up_deg))
  return bad_roll | upside_down | too_nose_down | too_nose_up
