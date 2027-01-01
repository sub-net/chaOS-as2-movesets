# chaOS-as2-movesets

Source-available **MITNC-1.1** Unitree AS2 reinforcement-learning moveset library for **chaOS**, MuJoCo, and WebAssembly simulation.

**Interactive MuJoCo WASM playground** [https://chaos.sub-net.at/racing](https://chaos.sub-net.at/racing)

**Catalog & community portal:** [https://chaos.sub-net.at/robotics](https://chaos.sub-net.at/robotics)

---

## Moveset Catalog (`v0.5.0` — 18 Verified Policies)

This release promotes the `rough` slot from [as2-rough-v3](manifests/as2-rough-v3.json) to [as2-rough-v4](manifests/as2-rough-v4.json) (`G9 iter799`). The other 17 ONNX and `.mlp.bin` files stay byte-identical to `v0.4.0`. The `climb` slot still uses [as2-climb-v2](manifests/as2-climb-v2.json).

[as2-rough-v4](manifests/as2-rough-v4.json) recorded `12/12 PASS`, `0` falls, and `0` NaN/Inf.

The `0.6_gait` case measured `0.537 m/s`, `5.9 mm` bounce, `0%` air, `1.69 deg` pitch, `1.07 deg` roll, `0.029 rad` hip, and `91.3%` trot.

The `1.05_gait` case measured `1.016 m/s`, `17.6 mm` bounce, `0%` air, `1.96 deg` pitch, `1.48 deg` roll, `0.037 rad` hip, `87.3%` trot, and `5 mm` hold.

Sprint reached `3.38 m/s` with `0.051 m` stop drift. Reverse reached `-0.64 m/s`.

The 9-policy Auto Mode suite recorded `7/7 PASS` and `0` falls. Flat, bumps, and shoves recorded `128/128` with `0` falls.

Standalone stress recorded `161/208`. `--auto-swap` stress recorded `176/208`.

The single-pose gauntlet hits the `as2-gap-jump-v2` trench launch phase at `x=14.50 m`. The `trench_70cm` case still passes with `0` falls in 9-policy Auto Mode.

[as2-gap-jump-v2](manifests/as2-gap-jump-v2.json) stays at honest `8/10 PASS`. One fall occurred on `trench_70cm_phase_0`. The upright stop-after-land case had `0` falls. That stop drifted `2.593 m`. The nine-swap auto-swap gauntlet passed with `0` beam hits, `0` unplanned falls, and peak Z `0.483 m`. This policy is not a `10/10` result.

[as2-beam-balance-v1](manifests/as2-beam-balance-v1.json) stays at `6/6 PASS` with `0` falls. The `24 cm` stop-hold drifted `0.008 m`. Mean peak torque fraction was `0.648`.

[as2-rough-v3](manifests/as2-rough-v3.json) and [as2-gap-jump-v1](manifests/as2-gap-jump-v1.json) stay in the tree as historical manifests.

All 18 policies are self-trained clean-room policies for the 12-DOF Unitree AS2 quadruped (`20.7 kg` real `as2.xml`, `[60, 60, 90] N·m` hip/thigh/calf hardware effort limits, `50 Hz` control loop at `sim_dt = 0.005 s`, `decimation = 4`). Machine-readable metadata lives in [catalog.json](catalog.json) and per-policy contracts in [manifests/](manifests/).

| Policy ID | Category | Obs → Act | `kp` (H/T/C) | `kd` (H/T/C) | Scale | Effort Limit (N·m) | Real MuJoCo Verification |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `as2-flat-v1` | locomotion | `47 → 12` | `40/40/60` | `2/2/3` | `0.25` | `50/50/75`* | `0` falls, `15.28 m` patrol (`5.78°` RMS tilt), `-172°` 180° turn (`0 N` wall force) |
| `as2-rough-v4` | locomotion | `234 → 12` | `40/40/60` | `2/2/3` | `0.35` | `60/60/90` | `12/12 PASS`, `0` falls, `3.38 m/s` sprint, `0.051 m` stop drift, `-0.64 m/s` reverse |
| `as2-climb-v2` | locomotion | `234 → 12` | `40/40/60` | `2/2/3` | `0.35` | `60/60/90` | `8/8` arenas, `0.214 m` hold drift, five-stage gauntlet passed |
| `as2-beam-balance-v1` | locomotion | `234 → 12` | `40/40/60` | `2/2/3` | `0.35` | `60/60/90` | `6/6 PASS`, `6/6` on-beam, `0` falls, `0.008 m` stop-hold drift, `mean_tau = 0.648` |
| `as2-recovery-v1` | recovery | `47 → 12` | `40/40/60` | `2/2/3` | `0.50` | `60/60/90` | `12/12` poses (`100%`) flat & `12°` slope, `0.62 s` mean recovery, `gz = -0.993` |
| `as2-base-height-v1` | posture | `48 → 12` | `40/40/60` | `2/2/3` | `0.35` | `60/60/90` | `0` falls, `2.6 mm` mean error across `[0.18, 0.38] m`, `0` overhead beam hits |
| `as2-euler-pose-v1` | posture | `50 → 12` | `40/40/60` | `2/2/3` | `0.35` | `60/60/90` | `0` falls, `0.004 rad` mean 3-axis error (`4.0/4` feet planted) |
| `as2-side-gait-v1` | posture | `48 → 12` | `40/40/60` | `2/2/3` | `0.35` | `60/60/90` | `0` falls, `0.0047 rad` mean roll error across `[-0.4, +0.4] rad` while walking |
| `as2-lie-down-v1` | posture | `47 → 12` | `40/50/75` | `2/2.5/3.5` | `0.50` | `60/60/90` | `0.156 m` body height (`0.284 m` total), `upright_cos = 1.0`, `0` roof hits |
| `as2-biped-v1` | expressive | `47 → 12` | `40/40/60` | `2/2/3` | `0.25` | `50/50/75`* | `74.4°` pitch, `0.584 m` base height, `0.741 m` front foot Z, `0%` front contact |
| `as2-handstand-v1` | expressive | `47 → 12` | `40/50/75` | `2/2.5/3.5` | `0.50` | `60/60/90` | `0` falls, `72.7°` pitch down, `0.681 m` hind foot Z, `100%` front support, `0.57 m` walk |
| `as2-sit-wave-v1` | expressive | `47 → 12` | `40/50/75` | `2/2.5/3.5` | `0.50` | `60/60/90` | `0` falls, `39.6°` pitch up, `0.638 m` FR paw Z, `0.152 m` wave p2p, `100%` rear planted |
| `as2-backflip-v1` | acrobatics | `47 → 12` | `40/50/75` | `2/2.5/3.5` | `0.50` | `60/60/90` | `5/5` (`100%`), `376.0°` mean rotation, `0.773 m` peak Z, `0` crashes |
| `as2-front-flip-v1` | acrobatics | `47 → 12` | `40/40/60` | `2/2/3` | `0.50` | `60/60/90` | `5/5` (`100%`), `363.9°` mean rotation, `1.018 m` peak Z, `gz = -1.00`, `0` crashes |
| `as2-gap-jump-v2` | acrobatics | `234 → 12` | `40/40/60` | `2/2/3` | `0.45` | `60/60/90` | `8/10 PASS`, `1` fall on `phase_0`, stop drift `2.593 m`, gauntlet pass |
| `as2-trunk-jump-v3` | utility | `234 → 12` | `40/50/75` | `2/2.5/3.5` | `0.50` | `60/60/90` | `0.74 m` sill vault on sloped approach, `4/4` feet landed in `2.34 s`, `0` roof hits |
| `as2-trunk-exit-v1` | utility | `234 → 12` | `40/50/75` | `2/2.5/3.5` | `0.50` | `60/60/90` | `0.74 m` trunk drop-out, `4/4` feet on sloped ground, `upright_cos = 0.999`, `0` hits |
| `as2-trunk-reverse-v1` | utility | `234 → 12` | `40/40/60` | `2/2/3` | `0.35` | `60/60/90` | `4/4` core tail-first `0.74 m` reverse exits, `0` falls, `0` roof hits |

*\*Early baseline policies (`as2-flat-v1`, `as2-biped-v1`) were trained under a conservative `[50, 50, 75] N·m` cap and execute safely within the AS2 `[60, 60, 90] N·m` hardware actuator limits (`as2.xml`).*

---

## MuJoCo Verification Previews

| Recovery (`12/12`, `0.62 s`) | Stairs & Ramps (`8/8`, `30 cm` / `22°`) |
| :---: | :---: |
| ![All-Pose Recovery](previews/as2_recovery_v1_contact.png) | ![Stair and ramp ascents, descents and mid-stair hold](previews/as2_climb_v2_contact.png) |

| Rough V4 (`12/12 PASS`, `0` falls) | Nine-policy Auto Mode (`7/7 PASS`) |
| :---: | :---: |
| ![Rough V4 stock-trot, sprint, and recovery](previews/as2_rough_v4_contact.png) | ![Nine-policy Auto Mode](previews/as2_rough_v4_auto9.png) |

| Beam Balance (`6/6 PASS`) | Trunk Reverse (`4/4` core exits) |
| :---: | :---: |
| ![Narrow raised beam balance](previews/as2_beam_balance_v1_contact.png) | ![Tail-first trunk reverse exit](previews/as2_trunk_reverse_v1_contact.png) |

| Front Flip (`5/5`, `364°`) | Gap / Trench Jump (`8/10`, `0.60–0.85 m`) |
| :---: | :---: |
| ![Front Flip](previews/as2_front_flip_v1_contact.png) | ![Gap Jump V2](previews/as2_gap_jump_v2_contact.png) |

| Base Height (`2.6 mm` err) | 3-Axis Euler Pose (`0.004 rad` err) |
| :---: | :---: |
| ![Base Height](previews/as2_base_height_v1_contact.png) | ![Euler Pose](previews/as2_euler_pose_v1_contact.png) |

| Side Gait (`±0.40 rad` roll) | Backflip (`5/5`, `376°`) |
| :---: | :---: |
| ![Side Gait](previews/as2_side_gait_v1_contact.png) | ![Backflip](previews/backflip_v1_contact.png) |

| Handstand Walk (`72.7°`) | Sit & Wave (`39.6°`) |
| :---: | :---: |
| ![Handstand](previews/handstand_v1_contact.png) | ![Sit and Wave](previews/sit_wave_v1_contact.png) |

![Full Trunk Lifecycle](previews/full_lifecycle_contact.png)

---

## Download `v0.5.0` Weights

Download the FP32 ONNX and FP16 WASM weights from the [Forgejo v0.5.0 release](https://git.exil.es/chaos/chaOS-as2-movesets/releases/tag/v0.5.0).

### Release Bundles

1. **`chaOS-as2-movesets-v0.5.0-onnx.tar.zst`** — All 18 full-precision FP32 `policy.onnx` networks, scrubbed `manifest.json` files, and `SHA256SUMS.txt`.
2. **`chaOS-as2-movesets-v0.5.0-wasm-mlp.tar.zst`** — All 18 compact `AS2M` FP16 `*.mlp.bin` networks for browser WASM inference. Max absolute error is `≤ 0.0036` vs FP32 ONNX. The archive also holds `catalog.json` and `SHA256SUMS.txt`.

```bash
# Download and verify both bundles
BASE="https://git.exil.es/chaos/chaOS-as2-movesets/releases/download/v0.5.0"
curl -fLO "$BASE/SHA256SUMS.txt"
curl -fLO "$BASE/chaOS-as2-movesets-v0.5.0-onnx.tar.zst"
curl -fLO "$BASE/chaOS-as2-movesets-v0.5.0-wasm-mlp.tar.zst"
sha256sum -c SHA256SUMS.txt

# Extract
tar --zstd -xf chaOS-as2-movesets-v0.5.0-onnx.tar.zst
tar --zstd -xf chaOS-as2-movesets-v0.5.0-wasm-mlp.tar.zst
(cd chaOS-as2-movesets-v0.5.0-onnx && sha256sum -c SHA256SUMS.txt)
(cd chaOS-as2-movesets-v0.5.0-wasm-mlp && sha256sum -c SHA256SUMS.txt)
```

---

## Observation & Control Contract

- **Control loop:** `50 Hz` (`sim_dt = 0.005 s`, `decimation = 4`).
- **Actuator target:** `q_target = default_joint_pos + action_scale * action`.
- **Default joint pose (policy order `FL, FR, RL, RR`):** `[-0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8] rad`.
- **Joint order mapping:**
  - Policy order: `FL_{hip,thigh,calf}, FR_{hip,thigh,calf}, RL_{hip,thigh,calf}, RR_{hip,thigh,calf}`
  - Unitree SDK / `as2.xml` order: `FR_{hip,thigh,calf}, FL_{hip,thigh,calf}, RR_{hip,thigh,calf}, RL_{hip,thigh,calf}`
  - Index permutation (`policy_to_sdk_map` & `sdk_to_policy_map`): `[3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]`
- **Observation vectors:**
  - **47D base:** `base_ang_vel (3)`, `projected_gravity (3)`, `command [vx, vy, vyaw] (3)`, `phase [sin, cos] (2)`, `joint_pos_rel (12)`, `joint_vel_rel (12)`, `last_action (12)`.
  - **48D / 50D posture-conditioned:** 47D base + explicit scalar targets (`target_base_height_m` for `as2-base-height-v1`, `target_roll_rad` for `as2-side-gait-v1`, or `[roll, pitch, yaw]` rad for `as2-euler-pose-v1`). See `extra_obs_contract` in each manifest.
  - **234D perception:** 47D base + `187D` yaw-aligned height scan (`1.6 m × 1.0 m` at `0.1 m` resolution, `17 × 11` grid, `scale = 0.2`, `max_distance = 5.0 m`, `z_offset_m` specified in each manifest).
- **`AS2M` `.mlp.bin` format:** 4-byte ASCII magic `AS2M` + little-endian `uint32` metadata byte length + UTF-8 JSON header (layer dimensions, ELU activations, `obs_norm` offsets, `kp/kd`, `action_scale`, `effort_limit`, `phase_mode`) + packed binary payload (`f32` obs normalizer & biases, `f16` row-major layer weights).

---

## Repository Layout

```text
chaOS-as2-movesets/
├── catalog.json          # Machine-readable index of all 18 policies + hashes + metrics
├── manifests/            # Per-policy JSON contracts (obs/act/gains/ONNX metadata/rollout metrics)
├── tasks/                # Scrubbed unitree_rl_mjlab AS2 task configs & MDP reward modules
│   ├── config/as2/       # env_cfgs.py, rl_cfg.py, beam_balance_cfgs.py, trunk_reverse_cfgs.py
│   └── mdp/              # rewards, biped, sports, recovery_climb, beam_balance, trunk_reverse
├── previews/             # Verified MuJoCo rollout contact sheets
├── CONTRIBUTING.md       # Community moveset submission & verification specification
├── LICENSE               # MIT + No Capture License (MITNC-1.1)
└── NOTICE                # Third-party attributions
```

---

## Hardware Safety Warning

The Unitree AS2 actuators deliver up to **`90 N·m`** peak torque on calf joints (`[60, 60, 90] N·m` hip/thigh/calf). Keep hands, clothing, and tools clear of all 12 joints whenever the battery is installed. Always validate new or modified policies in simulation first and use a safety gantry and hardware e-stop for real-robot bring-up.

---

## Contributing & License

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for the community moveset submission specification, manifest schema, and MuJoCo verification gates. Development happens on [git.exil.es/chaos/chaOS-as2-movesets](https://git.exil.es/chaos/chaOS-as2-movesets) (GitHub is a mirror).
- **License:** Licensed under the **MIT + No Capture License (MITNC-1.1)** (`LicenseRef-MITNC-1.1`, [LICENSE](LICENSE)). See [NOTICE](NOTICE) for attributions to `unitree_rl_mjlab` (Apache-2.0), `unitree_mujoco` `as2.xml` (BSD-3-Clause), and MuJoCo (Apache-2.0).
