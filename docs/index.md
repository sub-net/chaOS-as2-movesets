---
title: "Unitree AS2 Movesets (v0.5.0)"
summary: "Source-available MITNC-1.1 library of 18 verified Unitree AS2 RL movesets in FP32 ONNX and compact FP16 AS2M WASM formats."
nav_group: "Movesets"
nav_order: 10
tags: ["robotics", "unitree-as2", "movesets", "rl", "mujoco", "onnx", "wasm"]
slug: "as2-movesets"
---

# Unitree AS2 Movesets (`v0.5.0`)

**chaOS-as2-movesets** provides **18 clean-room MITNC-1.1** reinforcement-learning policies for the 12-DOF Unitree AS2 quadruped (`20.7 kg` real `as2.xml`, `[60, 60, 90] N·m` hip/thigh/calf effort limits, `50 Hz` control loop with `sim_dt = 0.005 s`, `decimation = 4`).

- Source repository: [git.exil.es/chaos/chaOS-as2-movesets](https://git.exil.es/chaos/chaOS-as2-movesets)
- Interactive playground: [https://chaos.sub-net.at/racing](https://chaos.sub-net.at/racing)
- Web catalog: [https://chaos.sub-net.at/robotics](https://chaos.sub-net.at/robotics)

## Catalog Overview (18 Verified Policies)

| Policy ID | Category | Obs -> Act | `kp` (H/T/C) | Scale | Highlights |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `as2-flat-v1` | locomotion | `47 -> 12` | `40/40/60` | `0.25` | `0` falls, `15.28 m` patrol, `5.78°` RMS tilt |
| `as2-rough-v4` | locomotion | `234 -> 12` | `40/40/60` | `0.35` | `12/12 PASS`, `0` falls, `3.38 m/s` sprint, `0.051 m` stop drift |
| `as2-climb-v2` | locomotion | `234 -> 12` | `40/40/60` | `0.35` | `8/8` arenas, `0.214 m` stair hold drift |
| `as2-beam-balance-v1` | locomotion | `234 -> 12` | `40/40/60` | `0.35` | `6/6 PASS`, `0` falls, `0.008 m` stop-hold drift |
| `as2-recovery-v1` | recovery | `47 -> 12` | `40/40/60` | `0.50` | `12/12` poses (`0.62 s` mean recovery) |
| `as2-base-height-v1` | posture | `48 -> 12` | `40/40/60` | `0.35` | `2.6 mm` mean error across `[0.18, 0.38] m` |
| `as2-euler-pose-v1` | posture | `50 -> 12` | `40/40/60` | `0.35` | `0.004 rad` mean 3-axis error |
| `as2-side-gait-v1` | posture | `48 -> 12` | `40/40/60` | `0.35` | `0.0047 rad` mean roll error across `±0.4 rad` |
| `as2-lie-down-v1` | posture | `47 -> 12` | `40/50/75` | `0.50` | `0.156 m` body height, `0` roof hits |
| `as2-biped-v1` | expressive | `47 -> 12` | `40/40/60` | `0.25` | `74.4°` pitch, `0.584 m` base height |
| `as2-handstand-v1` | expressive | `47 -> 12` | `40/50/75` | `0.50` | `72.7°` pitch down, `0.57 m` handstand walk |
| `as2-sit-wave-v1` | expressive | `47 -> 12` | `40/50/75` | `0.50` | `39.6°` pitch up, `0.152 m` wave p2p |
| `as2-backflip-v1` | acrobatics | `47 -> 12` | `40/50/75` | `0.50` | `5/5`, `376.0°` mean rotation, `0.773 m` peak Z |
| `as2-front-flip-v1` | acrobatics | `47 -> 12` | `40/40/60` | `0.50` | `5/5`, `363.9°` mean rotation, `1.018 m` peak Z |
| `as2-gap-jump-v2` | acrobatics | `234 -> 12` | `40/40/60` | `0.45` | `8/10 PASS`, `1` fall (`phase_0`), upright stop drift `2.593 m` |
| `as2-trunk-jump-v3` | utility | `234 -> 12` | `40/50/75` | `0.50` | `0.74 m` sill vault, `4/4` feet in `2.34 s` |
| `as2-trunk-exit-v1` | utility | `234 -> 12` | `40/50/75` | `0.50` | `0.74 m` trunk drop-out, `upright_cos = 0.999` |
| `as2-trunk-reverse-v1` | utility | `234 -> 12` | `40/40/60` | `0.35` | `4/4` tail-first `0.74 m` reverse exits, `0` falls |

`as2-rough-v4` recorded `12/12 PASS`, `0` falls, and `0` NaN/Inf. The 9-policy Auto Mode suite recorded `7/7 PASS`. Standalone stress recorded `161/208`. `--auto-swap` stress recorded `176/208`. The single-pose gauntlet hits the `as2-gap-jump-v2` trench launch phase at `x=14.50 m`. The `trench_70cm` case still passes with `0` falls in 9-policy Auto Mode.

`as2-gap-jump-v2` recorded `8/10 PASS`. The nine-swap gauntlet passed with `0` beam hits, `0` unplanned falls, and `peak_z = 0.483 m`. The router holds GapJump until the rear wheelbase clears the trench. `as2-beam-balance-v1` stays at `6/6 PASS`.

`as2-flat-v1` and `as2-biped-v1` use `[50, 50, 75] N·m` training limits and run safely inside the AS2 `[60, 60, 90] N·m` hardware caps.

## Observation and Control Contract

- **Actuator target:** `q_target = default_joint_pos + action_scale * action` at `50 Hz`.
- **Default pose (`FL, FR, RL, RR`):** `[-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8] rad`.
- **Joint permutation (`policy_to_sdk_map` / `sdk_to_policy_map`):** `[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]`.
- **Observation vectors:**
  - `47D`: `base_ang_vel (3)`, `projected_gravity (3)`, `command [vx, vy, vyaw] (3)`, `phase [sin, cos] (2)`, `joint_pos_rel (12)`, `joint_vel_rel (12)`, `last_action (12)`.
  - `48D` / `50D`: `47D` + posture targets (`target_base_height_m`, `target_roll_rad`, or `[roll, pitch, yaw]`).
  - `234D`: `47D` + `187D` yaw-aligned height scan (`1.6 m x 1.0 m`, `0.1 m` step, `17 x 11` grid).
- **`AS2M` `.mlp.bin` binary format:** 4-byte ASCII magic `AS2M` + LE `uint32` JSON metadata length + UTF-8 JSON header + packed `f32` obs normalizer/biases and `f16` row-major layer weights (`<= 0.0036` max absolute error vs FP32 ONNX).

## Download `v0.5.0` Weights

```bash
BASE="https://git.exil.es/chaos/chaOS-as2-movesets/releases/download/v0.5.0"
curl -fLO "$BASE/SHA256SUMS.txt"
curl -fLO "$BASE/chaOS-as2-movesets-v0.5.0-onnx.tar.zst"
curl -fLO "$BASE/chaOS-as2-movesets-v0.5.0-wasm-mlp.tar.zst"
sha256sum -c SHA256SUMS.txt
```

## Hardware Safety

The Unitree AS2 actuators deliver up to `90 N·m` peak torque on calf joints. Keep hands, clothing, and tools clear whenever power is connected, test in simulation first, and use a safety gantry plus hardware e-stop on physical hardware.

## Related Pages

- [AS2M Binary Format and Contributing](/robotics/as2-format-and-contributing)
- [Sector 06 Proving Ground & Racing](/robotics/sector06)
