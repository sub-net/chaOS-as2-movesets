# Contributing Movesets to `chaOS-as2-movesets`

Community contributions of new Unitree AS2 RL movesets, task definitions, and verification improvements are welcome. Development takes place on [https://git.exil.es/chaos/chaOS-as2-movesets](https://git.exil.es/chaos/chaOS-as2-movesets) (GitHub is an automated push mirror).

---

## 1. Licensing & Provenance Rules

1. **MITNC-1.1:** All submitted task code, manifests, previews, and policy weights must be clean-room self-trained and contributed under the **MIT + No Capture License (MITNC-1.1)** (`LicenseRef-MITNC-1.1`, see [LICENSE](LICENSE)).
2. **No proprietary or incompatible assets:** Do not submit vendor-proprietary binaries, closed firmware extracts, closed checkpoints, or incompatible datasets/weights (e.g., CC BY-SA or upstream NC-restricted models).
3. **Attribution:** If your task derives from an open upstream work, document its license and copyright in `NOTICE`.

---

## 2. Policy Contract & Manifest Requirements

Every moveset submission must include a scrubbed manifest at `manifests/<policy_id>.json` (`schema_version: 1`) matching the repository schema:

- **Naming:** `as2-<skill>-v<N>` (lowercase kebab-case, e.g., `as2-crawl-v1`).
- **Exact ONNX derivation:** `obs_dim`, `act_dim`, `onnx_sha256`, `onnx_bytes`, and `onnx_metadata` must be extracted directly from the exported `policy.onnx` — never hand-edited or estimated.
- **Control parameters:**
  - `control_hz`: `50` (`sim_dt_s: 0.005`, `decimation: 4`)
  - `joint_order_policy`: `FL, FR, RL, RR` (`hip, thigh, calf`)
  - `joint_order_sdk`: `FR, FL, RR, RL` (`hip, thigh, calf`)
  - Explicit `action_scale`, `kp_policy`, `kd_policy`, `effort_limit_nm_policy` (must not exceed AS2 hardware limits `[60, 60, 90] N·m`).
  - Explicit `phase_mode` (`command_gated`, `continuous`, or `oneshot_semicircle`) and `phase_period`.
- **Extended observations:**
  - For `obs_dim > 47` scalar-conditioned policies (e.g., `48D`, `50D`), provide `extra_obs_contract` with exact index, name, SI unit, scale, `[min, max]`, and default value.
  - For `234D` perception policies, provide `height_scan` (`dim`, `size_m`, `resolution_m`, `ray_alignment`, `max_distance_m`, `scale`, `z_offset_m`, `include_geom_groups`, `indexing`).
- **Catalog update:** Add the corresponding summary entry to `catalog.json`.

---

## 3. Standalone MuJoCo Verification Gates

Before submitting a policy, verify it in standalone MuJoCo against the real `20.7 kg` Unitree AS2 model (`as2.xml` from `unitree_mujoco`):

1. **Zero numerical faults:** `0` `NaN` / `Inf` outputs across all evaluation trials.
2. **Real actuator limits:** Enforce `[60, 60, 90] N·m` (or stricter) torque limits during verification.
3. **Zero illegal contacts / falls:** Record quantitative metrics (`success_rate`, `falls`, `mean_*_err`, `trials` / `cases`) inside `rollout_verification` in `manifests/<policy_id>.json`.
4. **FP16 parity (if supplying `.mlp.bin`):** Confirm `fp16_max_abs_err <= 0.01` against FP32 ONNX Runtime.
5. **Contact sheet preview:** Include a verified MuJoCo contact sheet PNG (`<= 1.5 MB`, stripped of private metadata) at `previews/<policy_id>_contact.png`.

---

## 4. Training Code & Binary Hygiene

- **Reproducible task code:** Add your task configuration under `tasks/config/as2/` and MDP reward/observation functions under `tasks/mdp/`. Verify all `.py` files compile cleanly with `python3 -m py_compile`.
- **No weights in git history:** Do **not** commit `.onnx`, `.mlp.bin`, `.pt`, or `.tar.zst` files to git. Verified weights are packaged into release bundles (`-onnx.tar.zst` and `-wasm-mlp.tar.zst`) with `SHA256SUMS.txt` on tagged releases.
- **Privacy scrub:** Ensure zero local filesystem paths (`/home/...`, `/srv/...`, `/tmp/...`), zero private hostnames or IP addresses, zero personal emails/tokens, and zero PNG text chunks appear in any committed file.

---

## 5. Units & Style

- Use **SI / metric units only** (`m`, `rad`, `s`, `kg`, `N·m`, `m/s`, `Hz`).
- Use **ISO 8601 UTC** timestamps (`YYYY-MM-DDTHH:MM:SSZ`).
