<div align="center">

# V2D-Ego

**One egocentric manipulation video → a whole-robot motion + a trainable policy**

Monocular video · 4D reconstruction · Whole-robot retargeting · Physics-based RL · Auditable at every step

[🌐 Live demo](https://shangyulei-hit.github.io/v2d-ego/) · [中文](README.md) · [Verified results](#how-far-does-it-actually-get) · [Relation to upstream](#relation-to-nvidia-video-to-data) · ![CI](https://github.com/ShangyuLei-HIT/v2d-ego/actions/workflows/ci.yml/badge.svg)

[![V2D-Ego: iPhone egocentric footage on the left, retargeted Vega + Sharpa whole-robot replay on the right](docs/media/hero.gif)](https://shangyulei-hit.github.io/v2d-ego/)

<sub>Left: iPhone egocentric footage (26 s / 780 frames). Right: whole-robot replay driven by the reconstructed trajectory.</sub>

</div>

---

## In 30 seconds

| Input | Pipeline | Output |
|---|---|---|
| A phone video of a manipulation demo<br>(1280×800, 26 s, no depth, no calibration, no mocap) | Video understanding → 4D reconstruction → robot retargeting → physics-based RL<br>every stage gated by an independent audit | Per-frame trajectory data (npz/csv)<br>Whole-robot motion<br>Deployable policies |

**Why it matters**: the bottleneck in embodied AI is not models — it is **data**. V2D-Ego turns "a human demos once" into "a robot trains thousands of times". Video is the cheapest supervision signal available; we turn it into assets a robot can train on directly.

---

## The problem

- **Teleoperation data is expensive.** A single high-quality manipulation trajectory needs specialised hardware, a skilled operator, and real robot time. It does not scale by copy-paste.
- **Video is free and abundant.** Humans record manipulation constantly, but pixels are useless to a robot without a mapping from image to joint space.
- **A simulator can act as a gatekeeper.** Push a retargeted motion into a physics simulator and train on it; whatever fails there is bad data. That makes data quality measurable for the first time.

We are not shipping another VLA foundation model. We ship a **data production pipeline with quality gates**: irregular human video compressed into instrumentation-ready, rejectable, auditable robot training data.

---

## Demos

> All clips are real runs, no speed-up or splicing. Failed runs are kept as-is. Click any thumbnail for the [live demo](https://shangyulei-hit.github.io/v2d-ego/) with synchronised playback and first/third-person switching.

### 1. Footage → whole robot

[![Original footage and whole-robot retargeting side by side](docs/media/poster_compare_whole_robot_26s.jpg)](https://shangyulei-hit.github.io/v2d-ego/#pipeline)

A 26-second clip is retargeted onto a Vega + Dexmate mobile manipulator: 95 visual parts, 61 actuated joints (14 torso/arm + 44 finger + 3 waist), solved for all 780 frames. Mean wrist tracking error **5.55 mm**, P95 **22.8 mm**.

### 2. 4D reconstruction: camera / object / both hands

[![Four-view reconstruction comparison](docs/media/recon.gif)](https://shangyulei-hit.github.io/v2d-ego/#recon)

From a single monocular stream: camera intrinsics and converging trajectory, object 6-DoF pose with a textured mesh, MANO hand parameters (15 joints, axis-angle), dense depth and masks. The viewer shows reconstructed hands and object aligned in the real camera frame. Object reprojection mask IoU: **0.703 mean** (0.433 minimum).

### 3. Dual dexterous-hand retargeting

[![Original footage and Sharpa dual hands](docs/media/poster_compare_hands_26s.jpg)](https://shangyulei-hit.github.io/v2d-ego/#recon)

Both human hands are retargeted onto Sharpa Wave floating hands: 22 joints per hand, all 780 frames valid, joint-limit numerical error **5.5e-08 rad**, finger angular velocity capped at **6 rad/s**.

### 4. Policies trained with RL

[![Tissue-box task: unassisted physics evaluation](docs/media/rl_win.gif)](https://shangyulei-hit.github.io/v2d-ego/#rl)

Retargeted motion drives an Isaac Lab environment trained with RSL-RL PPO for **20,000 updates**.
**Tissue box**: the first unassisted episode passes for the full **13/13 s** (mean object position error 3.95 cm).
**Airplane**: terminates at **24.4 of 26 s** on an object position error. We keep the failure on the record — no padding, no splicing into a fake success.

---

## How far does it actually get?

Every number below comes from an independent audit artifact (JSON/CSV), not from eyeballing a video — see the [evidence index](docs/evidence.md). We deliberately separate "passed" from "not passed":

| Stage | Verified result | Status |
|---|---|---|
| Input | 1280×800 egocentric, 26.000 s / 780 frames / 30 fps, full decode | ✅ |
| 4D reconstruction | Camera, object and both wrists valid in all 780 frames; hand-depth alignment 780/780; object mask IoU 0.703 mean | ✅ |
| Dual-hand retargeting | Sharpa, 22 joints/hand × 780 frames; limit error 5.5e-08 rad; finger speed ≤ 6 rad/s | ✅ |
| Whole-robot retargeting | Vega+Dexmate, 61 actuated joints × 780 frames; wrist error 5.55 mm / P95 22.8 mm | ✅ |
| RL · tissue box | 20,000 PPO updates; first unassisted episode passes 13/13 s | ✅ |
| RL · airplane | 20,000 PPO updates; fails at 24.4/26 s, kept as-is | ❌ reported honestly |
| Generalisation | A second 13-second video, unseen during tuning, runs through the same default profile | ✅ |
| Three public ego tasks | 696 frames / 9 trajectories at 58 DOF; wrist error 29.4/51.7/26.3 mm (official IK) → 15.9/4.3/2.5 mm (optimised); precision gates not fully passed | ⚠️ not passed |
| CaP / RL budget study | 6 runs × 3-hour fixed budget; 0/6 pass the full unassisted physics replay | ⚠️ in progress |

**What we do not claim**: monocular depth has no independent measurement check, so absolute scale remains an estimate; all millimetre numbers above are *tracking errors against the reconstructed target*, not accuracy against ground truth. The robot runs in kinematic replay and physics simulation — not yet on a physical robot.

---

## The three-stage pipeline

```
  An egocentric video
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ① Understanding & reconstruction                             │
│ AnyCalib / GeoCalib intrinsics · DROID-SLAM camera path      │
│ MoGe depth · GroundingDINO + SAM2 masks                      │
│ FoundationPose 6-DoF · WiLoR / HaMeR hands                   │
│ Object mesh registration and scale calibration               │
└──────────────────────────────────────────────────────────────┘
        │  result.npz: camera / object / both wrists in world, 780 frames
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ② Robot retargeting                                          │
│ MANO forward kinematics · constrained dual-hand IK           │
│ Whole-sequence sparse IK + joint position/velocity limits    │
│ Forearm-direction-conditioned tracking                       │
└──────────────────────────────────────────────────────────────┘
        │  robot_trajectory.npz: wrist SE(3) + 22 joints/hand or 61 joints
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ③ Physics simulation & policy                                │
│ Isaac Lab 2.3 + RSL-RL PPO · 1024 parallel envs              │
│ Unassisted evaluation: object assist force/torque disabled   │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
   Deployable policy + trainable data assets
```

**Quality gates are the design principle**: each stage writes an independent acceptance artifact (`retarget_validation.json`, `acceptance.json`, `physical_replay_acceptance.json`). If a gate fails, the result is **rejected**, never silently accepted by loosening a threshold. That is why the three public ego tasks are reported as diagnostics rather than wins.

---

## Trajectory format and validator

Every transform in `result.npz` is a 4x4 homogeneous matrix: per-frame world poses for the camera, the object and both wrists, plus MANO parameters and a gravity-alignment transform. `v2d_ego` in this repository is a NumPy-only reader and validator, so anyone who receives a bundle can check it independently:

```bash
python -m v2d_ego validate result.npz        # frame consistency + rigid motion + validity masks
python -m v2d_ego export result.npz out.csv  # long-format CSV, 4 entities x N frames
```

```python
from v2d_ego import ResultBundle, validate

bundle = ResultBundle.load("result.npz")
report = validate(bundle)      # {"frames": 780, "rigid": {...}, "passed": True}
```

This is the first gate of our quality pipeline: rotation block orthonormal, determinant 1, homogeneous bottom row `[0,0,0,1]`, consistent frame counts, and validity masks that are not empty. CI runs 18 tests on Python 3.10 / 3.12 / 3.13 (`python -m pytest`).

---

## Relation to NVIDIA Video-to-Data

This project is built on NVIDIA's open-source [Video-to-Data / V2D](https://github.com/nvidia-isaac/video_to_data) (Apache-2.0). It is **not an official NVIDIA project** and does not represent NVIDIA. Upstream provides the containerised reconstruction modules, retargeting utilities and Isaac Lab environments; we added the egocentric end-to-end path plus the following increments:

1. **Egocentric end-to-end default profile with quality gates** — reconstruction → retargeting → audit frozen into one reproducible, rejectable path.
2. **Forearm-direction-conditioned IK** — observed forearm orientation becomes an explicit tracking target, bringing whole-robot wrist/fingertip tracking to millimetre scale.
3. **Whole-robot retargeting** — from floating hands to a 61-joint whole body including waist, both arms and the mobile base, preserving the original torso pose and collision constraints.
4. **RL training and unassisted acceptance** — 20,000 PPO updates per task on two tasks: one passes, one fails, both reported as measured.
5. **Cross-video generalisation** — the same default profile re-run on a video that never took part in tuning.
6. **Training-budget study** — under a fixed 3-hour budget, pure RL vs pure CaP (code-as-policy) vs alternating scheduling, compared on native reward at a comparable endpoint.

**Upstream dependencies** (each under its own licence): AnyCalib, GeoCalib, DROID-SLAM, MoGe, GroundingDINO, SAM2, FoundationPose, HaMeR, WiLoR, MANO, Isaac Sim / Isaac Lab, RSL-RL, Sharpa Wave, Vega / Dexmate.

---

## Quickstart

The full workspace (upstream snapshot, Docker runtimes, model weights, all run data, ~50 GiB) is maintained in a **private repository**. It is large and several experiments have not yet cleared acceptance. For review or reproduction, open an [issue](https://github.com/ShangyuLei-HIT/v2d-ego/issues) describing your use case and we can grant read-only access or ship an offline runnable bundle.

Pipeline entry points (inside the private workspace):

```bash
# 1. Video -> 4D reconstruction + hands + object
bash tools/run_official_ego.sh --mounted-runtime \
  --foundation-pose-backend nvlabs_pytorch \
  --video reconstruction/data/inputs/airplane_26s_640x400.mp4 \
  --output-dir reconstruction/data/outputs/airplane_official_26s_provided_mesh \
  --object-mesh reconstruction/assets/textured_mesh.obj \
  --skip-object-scale-estimation --reference-frame 30

# 2. Retarget to Sharpa dual hands / Vega whole robot
bash tools/run_robot_retarget.sh
bash tools/run_whole_robot_retarget.sh

# 3. Train a policy in Isaac Lab
python scripts/rsl_rl/train.py --task Sharpa-V2D-v0
```

Requirements: Linux + NVIDIA GPU (validated on A100 80 GB), Docker + NVIDIA Container Toolkit, Python 3.10+, Isaac Sim 5.1 / Isaac Lab 2.3.

---

## Milestones

| Date | Progress |
|---|---|
| 2026-10-26 | First egocentric iPhone video through the upstream reconstruction pipeline (780 frames) |
| 2026-10-27 | Dual-hand and whole-robot retargeting with side-by-side comparisons and per-frame data |
| 2026-10-29 | Default profile frozen: quality gates, operation traces, cross-video generalisation |
| 2026-11-03 | Two tasks × 20,000 PPO updates complete (tissue box passes; airplane failure kept) |
| 2026-11-09 | Three public ego clips (cup stacking / bimanual dustpan / pan) batched into nine trajectories |
| 2026-12-01 | Fixed-budget CaP / RL / alternating comparison complete |

---

## What's next

- **Raise the pass rate**: 13-second tissue box passes today, 26-second airplane does not. Target: stable passes on 26-second bimanual tasks.
- **Real robot**: safe sim-to-real transfer of the policies to a physical Vega / Sharpa setup.
- **Scale throughput**: from "two days per video" to "two hours per video".
- **Commercial validation**: replace demo tasks with real warehouse picking and sorting tasks, together with robot OEM partners.

---

## Team

**Logistics Robot Team** ([ShangyuLei-HIT](https://github.com/ShangyuLei-HIT)) — embodied-AI data infrastructure for warehouse picking and sorting.

For technical questions, collaboration or reproduction requests, open an issue or reach us through GitHub.

---

## Licence & acknowledgements

- Upstream software: [NVIDIA Video-to-Data](https://github.com/nvidia-isaac/video_to_data), Apache-2.0 / CC-BY-4.0.
- Content of this repository (README, demo page, demo videos): CC-BY-4.0 — please attribute if you reuse it.
- Robot models shown in the demos (Sharpa Wave, Vega / Dexmate) remain the property of their vendors and appear for technical demonstration only.
- Warehouse scenarios, model weights and commercial details are outside this public repository.

See [NOTICE.md](NOTICE.md).
