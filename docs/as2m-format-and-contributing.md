---
title: "AS2M Binary Format and Contributing"
summary: "AS2M FP16 .mlp.bin layout, observation and height-scan contracts, manifest schema, and standalone MuJoCo verification gates."
nav_group: "Movesets"
nav_order: 20
tags: ["robotics", "unitree-as2", "as2m", "onnx", "mujoco", "contributing"]
slug: "as2-format-and-contributing"
---

# AS2M Binary Format and Contributing

This guide documents the `AS2M` binary format, observation contracts, and submission gates in `chaOS-as2-movesets` (`v0.5.0`).

## `AS2M` `.mlp.bin` Layout

Browser WebAssembly playback uses compact `AS2M` files instead of full FP32 ONNX graphs:

1. **Magic (4 bytes):** ASCII `"AS2M"`.
2. **Header length (4 bytes):** Little-endian `uint32` byte count for the JSON metadata block.
3. **JSON metadata (UTF-8):** Layer dimensions, ELU activations, `obs_norm` offsets, `kp` / `kd`, `action_scale`, `effort_limit`, and `phase_mode`.
4. **Packed binary weights:** `f32` observation normalizer and biases, plus row-major `f16` layer weights.

Parity requirement: converted `.mlp.bin` weights must stay within `fp16_max_abs_err <= 0.01` against FP32 ONNX Runtime. The shipped `v0.5.0` bundle achieves `<= 0.0036` maximum absolute error. The promoted `rough` slot measured `0.000838` on the packer protocol.

## Joint Order and Control Contract

- **Control loop:** `50 Hz` (`sim_dt = 0.005 s`, `decimation = 4`).
- **Actuator target:** `q_target = default_joint_pos + action_scale * action`.
- **Policy joint order (`FL, FR, RL, RR`):** `[-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8] rad`.
- **Unitree SDK / `as2.xml` order:** `FR, FL, RR, RL`.
- **Index permutation (`policy_to_sdk_map` and `sdk_to_policy_map`):** `[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]`.

## Observation Vectors and Height Scan

- **47D base:** `base_ang_vel (3)`, `projected_gravity (3)`, `command [vx, vy, vyaw] (3)`, `phase [sin, cos] (2)`, `joint_pos_rel (12)`, `joint_vel_rel (12)`, `last_action (12)`.
- **48D / 50D posture policies:** Append explicit SI scalar inputs described in `extra_obs_contract` (for example `as2-base-height-v1` index `47`: `target_base_height_m`, range `[0.18, 0.38] m`, default `0.33 m`).
- **234D perception policies:** Append a `187D` yaw-aligned height scan (`size_m: [1.6, 1.0]`, `resolution_m: 0.1`, `17 x 11` grid, `max_distance_m: 5.0`, `scale: 0.2`, `z_offset_m: 1.25`, `include_geom_groups: [0]`, `indexing: "xy"`).

On `as2-gap-jump-v2`, the auto-swap router holds `gap_jump` until the rear wheelbase clears the trench. The forward height scan can clear before the rear legs exit the pit.

## `catalog.json` and Manifest Schema

`catalog.json` indexes all `18` policies with `schema_version`, `release_tag`, `robot_mass_kg` (`20.7`), `hardware_effort_limit_nm` (`[60, 60, 90]`), SHA-256 digests, and preview paths.

Each file under `manifests/<policy_id>.json` records:

- Identity and hashes (`policy_id`, `slot`, `task_id`, `onnx_sha256`, `mlp_bin_sha256`, `fp16_max_abs_err`).
- Gains and bounds (`kp_hip_thigh_calf`, `kd_hip_thigh_calf`, `effort_limit_hip_thigh_calf_nm`, `phase_mode`, `phase_period`).
- Verification evidence (`training_summary`, `rollout_verification`, and optional `trench` / `gauntlet_verification`).

## Community Submission Gates

1. Validate against the real `20.7 kg` Unitree AS2 model (`as2.xml`) with `0` `NaN` or `Inf` outputs.
2. Enforce `[60, 60, 90] N·m` (or stricter) actuator torque limits.
3. Record quantitative `rollout_verification` metrics (`success_rate`, `falls`, `trials`, and error bounds).
4. Add task configs under `tasks/config/as2/` and MDP functions under `tasks/mdp/`, verified with `python3 -m py_compile`.
5. Keep `.onnx`, `.mlp.bin`, `.pt`, and `.tar.zst` files out of Git history (release assets only).
6. Supply a scrubbed PNG contact sheet (`<= 1.5 MB`) at `previews/<policy_id>_contact.png`.

Use SI/metric units (`m`, `rad`, `s`, `kg`, `N·m`, `m/s`, `Hz`) and ISO 8601 UTC timestamps.

## Related Pages

- [Unitree AS2 Movesets (v0.5.0)](/robotics/as2-movesets)
- [Sector 06 Proving Ground & Racing](/robotics/sector06)
