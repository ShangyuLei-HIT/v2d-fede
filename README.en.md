<div align="center">

# V2D-Ego

**From one egocentric video to whole-robot motion data**

Monocular video · 4D scene reconstruction · Whole-robot retargeting · Physics-based RL · Auditable at every step

[🌐 Live demo](https://shangyulei-hit.github.io/v2d-ego/) · [中文](README.md) · [Evidence index](docs/evidence.md) · [Relation to NVIDIA Video-to-Data](#relation-to-nvidia-video-to-data) · ![CI](https://github.com/ShangyuLei-HIT/v2d-ego/actions/workflows/ci.yml/badge.svg)

[![V2D-Ego: iPhone egocentric footage on the left, retargeted Vega + Sharpa whole-robot replay on the right](docs/media/hero.gif)](https://shangyulei-hit.github.io/v2d-ego/)

<sub>Left: iPhone egocentric footage (26 s / 780 frames). Right: whole-robot replay driven by the reconstructed trajectory.</sub>

</div>

---

## In 30 seconds

| Input | Pipeline | Output |
|---|---|---|
| A phone video of a manipulation demo<br>(1280×800, 26 s, no depth, no calibration, no mocap) | Video understanding → 4D reconstruction → robot retargeting → physics-based RL<br>every stage gated by an independent audit | Per-frame trajectory data (npz/csv)<br>Whole-robot motion<br>Deployable policies |

**Why it matters**: the bottleneck in embodied AI is not models — it is **data**. V2D-Ego turns "a human demos once" into "a robot trains thousands of times". Video is the cheapest supervision signal available; we turn it into assets a robot can train on directly.

> This repository is part of a mid-term course submission: **live demo page + this README (product note) + code**. Raw run artifacts and model weights live in a private workspace and can be opened up for review on request.

**Jump to**: [Background](#background-two-high-frequency-workstations-in-logistics) · [Two data routes](#team-roadmap-cap--v2d) · [Official baseline vs our retargeting](#1-retargeting-official-baseline-vs-ours) · [Verified results](#how-far-does-it-actually-get) · [Quick start](#quick-start) · [Scope statements](#scope-statements)

---

## Background: two high-frequency workstations in logistics

The project targets two high-frequency workstations in parcel sorting. Instead of building a general-purpose robot that "does everything", we harden the motion data for two real stations first, then test whether one body and one motion model can be reused across them.

| First-wave station | Key operations | Why this station |
|---|---|---|
| **Parcel induction** | Pick parcels from the feed chute; locate and scan the barcode; place onto the conveyor and hand off | Covers high-frequency manual work at the front of the sorting line; parcel shape, material and barcode orientation vary widely, requiring grasp generalisation, barcode search and sequence planning |
| **Tote exchange** | Retrieve the loaded tote and deliver it; pick an empty tote and refill the slot; align and hand off | Connects sorting and tote circulation; requires handling slot offset, payload variation and contact anomalies; good for validating bimanual coordination and heavy-payload task switching |

**Customer value**: one robot system covering different stations — provided both tasks meet the efficiency, reliability and cost requirements. That cross-station reuse is the differentiation we intend to validate.

> **Scope**: dedicated automation already solves individual steps of these stations. What this repository discusses is *reuse of one body and one motion model across stations* — a product goal under validation, not a capability already proven by the current demos. Initial customer conversations and scenario confirmation are done on the business side; efficiency targets, cost thresholds and other commercially sensitive data are not public.

---

## Team roadmap: CaP + V2D

| Module | Approach | Status |
|---|---|---|
| **Data Engine**<br>motion data generation | **CaP**: generate task programs and execution trajectories in EAL environments<br>**V2D**: video reconstruction, motion retargeting, RL physics execution | ✅ Simulation prototypes and sample validation for both routes |
| **System One**<br>task model and motion capability | Integrate video and simulation action data; train a base motion model and fine-tune on logistics tasks | Planned |
| **Agent Harness**<br>execution monitoring and recovery | Adjust strategy from execution state and failure context; keep replayable, evaluable recovery records | Planned |

This repository and demo page focus on the **V2D route**: turn real human video into a 4D scene and motion, retarget it onto a whole robot, then train a policy in physics simulation. CaP samples are also shown in the "Data routes" section of the [live demo](https://shangyulei-hit.github.io/v2d-ego/#routes).

Hardware: one body, different end effectors per station — dexterous hand or three-finger gripper for induction, a fixed-shape hook for tote exchange (15–30 kg whole-tote design target). End-effector selection and payload are design targets to be confirmed on real hardware.

---

## Results

> All clips are real runs, no speed-up or splicing. Failed runs are kept as-is. Full videos, side-by-side playback and per-item notes are on the [live demo](https://shangyulei-hit.github.io/v2d-ego/).

### 1. Retargeting: official baseline vs ours

This is the key comparison of this stage. On the **26 s / 780-frame airplane task**, the official fixed-torso per-frame IK gives a mean wrist error of **12.73 cm**, a maximum adjacent-frame arm joint jump of **159.96°**, and not a single frame with both wrists under 4 cm.

We replace it with **whole-sequence sparse IK + forearm-direction conditioning + velocity/acceleration constraints**. On the same clip the mean wrist tracking error drops to **5.55 mm** (P95 22.76 mm), with joint velocities kept inside limits (max limit ratio 0.990).

[![Official baseline vs whole-sequence IK + forearm: top row full robot, bottom row upper body](docs/media/poster_ik_compare_airplane_26s.jpg)](https://shangyulei-hit.github.io/v2d-ego/#retarget)

<sub>Top row: full-robot view; bottom row: upper-body view. Left to right: official fixed-torso per-frame IK (baseline) / whole-sequence sparse IK / whole-sequence sparse IK + forearm direction. The official result is kept as a control group — no deleting, no padding, no lowering thresholds.</sub>

| Metric | Official fixed-torso per-frame IK (baseline) | Whole-sequence IK + forearm (current default) |
|---|---|---|
| Wrist position error · mean | 127.3 mm | **5.55 mm** |
| Wrist position error · P95 | 174.3 mm | **22.76 mm** |
| Max adjacent-frame arm joint jump | 159.96° | within velocity / acceleration constraints |
| Frames with both wrists < 4 cm | 0 / 780 | see whole-robot acceptance record |
| Acceptance | ❌ failed | ✅ passed (61 joints × 780 frames) |

**What changed (engineering, not a new model)**: whole-sequence sparse IK instead of independent per-frame solves; original joint-angle / joint-velocity constraints restored in the optimisation; forearm direction as an explicit condition; joint velocity and acceleration constrained in real time; joint limits, self-collision and hand–object collision kept. The official path fixes the torso, fits only wrists/fingertips and never observes the forearm or elbow — the main source of that error. We also fixed an upstream simple-2DGS mesh-scale export bug (4.74% relative offset); that is a local bug fix, not claimed as a method contribution.

> **Boundary**: the two sets of numbers come from the official baseline audit and from the whole-robot acceptance record respectively. Both are **tracking errors against the reconstruction target**, not absolute accuracy against the real world; the two runs use different baseline configurations.

### 2. Footage → whole robot

[![Original footage and whole-robot retargeting side by side](docs/media/poster_compare_whole_robot_26s.jpg)](https://shangyulei-hit.github.io/v2d-ego/#pipeline)

A 26-second clip is retargeted onto a Vega + Dexmate mobile manipulator: 95 visual parts, **61 actuated joints** (14 arms + 44 fingers + 3 waist), solved for all 780 frames. Mean wrist tracking error **5.55 mm**, P95 **22.76 mm**; fingertips 5.53 / 22.45 mm; rigid-transform composition error 1.71e-07.

### 3. 4D reconstruction: camera / object / both hands

[![Four-view reconstruction comparison](docs/media/recon.gif)](https://shangyulei-hit.github.io/v2d-ego/#recon)

From a single monocular stream: camera intrinsics and trajectory, object 6-DoF pose with a textured mesh, MANO hand parameters (15 joints, axis-angle), dense depth and masks. The four-view viewer lets you check hands and object aligned in the real camera frame: object reprojection mask IoU **0.703 mean** (0.433 minimum), hand-depth alignment **780/780** frames, world-consistency error 1.04e-07.

### 4. Tissue-box task: four stages of video → motion

One 13-second tissue-box task, four clips, all full-length at original speed. The boundaries matter: **reconstruction is an estimate, retargeting is a physics-free kinematic replay, RL is where contact, friction and collision enter**.

| Stage | Clip | Note |
|---|---|---|
| ① Egocentric source | [play](https://shangyulei-hit.github.io/v2d-ego/#pipeline) | human egocentric recording |
| ② 3D motion reconstruction | [play](https://shangyulei-hit.github.io/v2d-ego/#pipeline) | BEFORE: official MANO hand-only model, no forearm mesh; AFTER: visible forearm completed |
| ③ Robot retargeting | [play](https://shangyulei-hit.github.io/v2d-ego/#pipeline) | three methods, same scene and camera; physics-free kinematic replay |
| ④ RL physics execution | [play](https://shangyulei-hit.github.io/v2d-ego/#rl) | 20k PPO updates, 13/13 s unassisted single episode |

### 5. RL policies: one pass, one honest failure

Retargeted motion drives an Isaac Lab environment with RSL-RL PPO for **20,000 updates** per task. Evaluation turns off object assist forces/torques and does not allow resets or external intervention.

- **Tissue box (13 s)**: first unassisted episode passes the full **260 control steps / 13 s**, mean object position error 3.95 cm / P95 5.60 cm. ~68 h 59 m of training.
- **Airplane (26 s)**: terminates at **24.4 of 26 s** on an object position error. ~70 h 06 m of training. **The failure is kept as-is** — no padding, no splicing into a fake success.

[![Tissue-box task: unassisted physics evaluation](docs/media/rl_win.gif)](https://shangyulei-hit.github.io/v2d-ego/#rl)

### 6. Cross-video generalisation: new videos, same parameters

Three public egocentric videos that were never used for tuning (cup stacking / bimanual dustpan / pan): 696 frames, 34.80 s, nine 58-DOF trajectories with the same default parameters. Wrist tracking error drops substantially against official IK (29.4 / 51.7 / 26.3 mm → 15.9 / 4.3 / 2.5 mm), and further to 20.7 / 6.6 / 4.0 mm with forearm conditioning; forearm-direction error drops as well.

> **Honest labelling**: the precision gate is `acceptance_passed = false` for all three cases; the dustpan case is kept only as a diagnostic branch (object workspace infeasible), not as a success sample.

---

## Three-stage pipeline

```
  one egocentric video
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ① Video understanding & reconstruction                        │
│ AnyCalib / GeoCalib intrinsics · DROID-SLAM camera trajectory │
│ MoGe depth · GroundingDINO + SAM2 masks                       │
│ FoundationPose 6-DoF pose · WiLoR / HaMeR hands               │
│ object mesh registration and scale calibration                │
└──────────────────────────────────────────────────────────────┘
        │  result.npz: camera / object / wrist world transforms (780 frames)
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ② Robot retargeting                                          │
│ MANO forward kinematics · whole-sequence sparse IK           │
│ original joint-angle / velocity constraints                  │
│ forearm-direction conditioning · limits / collision          │
└──────────────────────────────────────────────────────────────┘
        │  robot_trajectory.npz: wrist SE(3) + 22 joints/hand / 61 whole-body
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ③ Physics simulation & policy                                │
│ Isaac Lab 2.3 + RSL-RL PPO · 1024 parallel envs · 20k updates │
│ unassisted eval: object assist forces off, policy only        │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
   deployable policy + trainable data asset
```

**Quality gates** are the design principle throughout: every stage writes an independent acceptance artifact (`retarget_validation.json`, `acceptance.json`, `physical_replay_acceptance.json`); anything that fails is **rejected**, not waved through with lower thresholds. The diagnostic branches kept for the three public egocentric tasks are the proof of that principle.

---

## How far does it actually get?

Every number comes from an independent audit artifact (JSON/CSV), not from eyeballing a video. We deliberately separate "passed", "not passed" and "in progress" (sources in the [evidence index](docs/evidence.md)):

| Stage | Verified result | Status |
|---|---|---|
| Input | 1280×800 egocentric, 26.000 s / 780 frames / 30 fps, full decode | ✅ |
| 4D reconstruction | Camera, object and both wrists valid in all 780 frames; hand-depth alignment 780/780; object mask IoU 0.703 mean | ✅ |
| Dual-hand retargeting | Sharpa, 22 joints/hand × 780 frames; limit error 5.5e-08 rad; finger speed ≤ 6 rad/s | ✅ |
| Whole-robot retargeting | Vega + Dexmate, 61 actuated joints × 780 frames; wrist error 5.55 mm / P95 22.76 mm | ✅ |
| Official baseline | Fixed-torso per-frame IK: wrist error 127.3 mm / P95 174.3 mm; max adjacent-frame joint jump 159.96° | ❌ kept as control |
| RL · tissue box | 20,000 PPO updates; first unassisted episode passes 13/13 s | ✅ |
| RL · airplane | 20,000 PPO updates; fails at 24.4/26 s, kept as-is | ❌ recorded as failure |
| Generalisation | A 13 s held-out video runs through with the same default parameters | ✅ |
| Three public egocentric tasks | 696 frames / nine 58-DOF trajectories; wrist error 29.4/51.7/26.3 → 15.9/4.3/2.5 mm; precision gate not fully passed | ⚠️ not passed |
| CaP / RL budget study | 6 groups × 3 h fixed budget; 0/6 complete unassisted physics replay | ⚠️ in progress |

**What we do not claim**: monocular depth has no independent measurement validation, and absolute scale remains an estimate. All millimetre-level errors are **tracking errors against the reconstruction target**, not accuracy against the real world. The robot runs are kinematic replay + physics simulation — no real-robot deployment yet. A single passed episode does not imply a batch success rate.

---

## Trajectory data and validator

Every transform in `result.npz` is a 4×4 homogeneous matrix: per-frame world poses of camera, object and both wrists, plus MANO parameters and a gravity-alignment transform. The bundled `v2d_ego` package is a NumPy-only reader/validator so a data bundle can be checked independently:

```bash
python -m v2d_ego validate result.npz        # frame consistency + rigidity + validity masks
python -m v2d_ego export result.npz out.csv  # long-table CSV: 4 entities × N frames
```

```python
from v2d_ego import ResultBundle, validate

bundle = ResultBundle.load("result.npz")
report = validate(bundle)      # {"frames": 780, "rigid": {...}, "passed": True}
```

That is the first quality-gate check: orthonormal rotation blocks, determinant 1, homogeneous bottom row `[0,0,0,1]`, consistent frame counts, non-empty validity masks. CI runs 18 tests on Python 3.10 / 3.12 / 3.13.

---

## Quick start

The full workspace (upstream snapshot, Docker runtime, model weights, all run data, ~50 GiB) is maintained in a **private repository** and not public — weights and images are large, and some experiments are not yet accepted.

To reproduce or review, open an [Issue](https://github.com/ShangyuLei-HIT/v2d-ego/issues) describing the purpose; we can grant read-only access or provide an offline bundle.

Pipeline entry points (inside the private workspace):

```bash
# ① video → 4D reconstruction + hands + object
bash tools/run_official_ego.sh --mounted-runtime \
  --foundation-pose-backend nvlabs_pytorch \
  --video reconstruction/data/inputs/airplane_26s_640x400.mp4 \
  --output-dir reconstruction/data/outputs/airplane_official_26s_provided_mesh \
  --object-mesh reconstruction/assets/textured_mesh.obj \
  --skip-object-scale-estimation --reference-frame 30

# ② retarget to Sharpa hands / Vega whole body
bash tools/run_robot_retarget.sh
bash tools/run_whole_robot_retarget.sh

# ③ train a policy in Isaac Lab
python scripts/rsl_rl/train.py --task Sharpa-V2D-v0
```

Requirements: Linux + NVIDIA GPU (A100 80 GB verified), Docker + NVIDIA Container Toolkit, Python 3.10+, Isaac Sim 5.1 / Isaac Lab 2.3.

---

## Relation to NVIDIA Video-to-Data

This project is a derivative of NVIDIA's open-source [Video-to-Data / V2D](https://github.com/nvidia-isaac/video_to_data) (Apache-2.0). It is **not an official NVIDIA project** and does not represent NVIDIA's views. Upstream provides the containerised reconstruction modules, retargeting tools and Isaac Lab environments; we added the egocentric end-to-end path plus engineering and experimental increments:

1. **Egocentric default pipeline and quality gates**: reconstruction → retargeting → audit as one reproducible, rejectable default path; failures are not silently relaxed.
2. **Whole-sequence sparse IK + forearm-direction conditioning**: replaces the official fixed-torso per-frame IK; on the 26 s task the whole-robot wrist error drops from 127.3 mm to 5.55 mm, with velocity/acceleration constraints and joint-limit, self-collision and hand–object collision constraints kept.
3. **Whole-robot retargeting**: from floating hands to a 61-joint whole body including waist, both arms and a mobile base, preserving the original torso pose and collision constraints.
4. **RL training and unassisted acceptance**: 20,000 PPO updates per task, one pass and one failure, both reported as measured.
5. **Cross-video generalisation**: the same default parameters re-run on held-out videos.
6. **Training-budget study**: pure RL vs pure CaP (code-as-policy) vs alternating schedule under a fixed 3-hour budget, compared on native reward.

**Upstream dependencies (each under its own licence)**: AnyCalib, GeoCalib, DROID-SLAM, MoGe, GroundingDINO, SAM2, FoundationPose, HaMeR, WiLoR, MANO, Isaac Sim / Isaac Lab, RSL-RL, Sharpa Wave, Vega / Dexmate.

---

## Milestones

| Date | Progress |
|---|---|
| 2026-10-26 | First iPhone egocentric video through the official reconstruction pipeline (780 frames) |
| 2026-10-27 | Dual-hand and whole-robot retargeting done; side-by-side videos and per-frame data |
| 2026-10-29 | Default algorithm frozen: quality gates, run trails, cross-video generalisation |
| 2026-11-03 | 20,000 PPO updates per task done (tissue box passes / airplane fails, kept as-is) |
| 2026-11-09 | Three public egocentric videos (cup / dustpan / pan) reconstructed, nine trajectories |
| 2026-12-01 | Fixed-budget CaP / RL / alternating study completed |

---

## Next steps

1. **Harden both routes**: finish CaP task-program/trajectory generation and the V2D reconstruction–retargeting–RL path into a stable, reusable data-generation process.
2. **Scale data generation**: expand randomised scenes, run batch tasks, improve simulation trajectory throughput.
3. **Train a task-specific "cerebellum" model**: use generated data to train a small dedicated motion model for induction and tote exchange.
4. **Sim-to-Real transfer**: adapt and validate on real hardware; iterate data and models from real execution feedback.

Current focus: harden the CaP + V2D dual routes into a data capability that can generate simulation motion trajectories at scale and speed.

---

## Team

**Logistics Robotics Team**: Shangyu Lei, Lihong Wang, Yingjie Wang, Haoran Gong, Wei Zhang — embodied-AI data infrastructure for warehousing and sorting.

For technical questions, collaboration or reproduction requests, open an Issue or reach us via the GitHub profile. Mid-term course showcase, December 2026.

---

## Scope statements

- "Robot motion" in the demos is **kinematic replay** (retargeting) or **physics simulation** (RL), not real-robot execution.
- All millimetre/angle errors are **tracking errors against the reconstruction target**, not real-world 3D accuracy; monocular depth and absolute scale have no independent measurement validation.
- Reconstruction uses the official provided object mesh; hands and forearms cover only per-frame visible surfaces, occluded backs are not completed.
- The "official baseline" results are kept from the official pipeline audit (fixed-torso per-frame IK) and use a different baseline configuration from the improved version; the two sets of numbers are labelled with their sources.
- A single unassisted episode passing does not imply a batch success rate; the RL airplane failure is kept as-is.
- Commercially sensitive data (efficiency targets, cost thresholds, partnership terms) is not public.

---

## Licence and acknowledgements

- Upstream software: [NVIDIA Video-to-Data](https://github.com/nvidia-isaac/video_to_data), Apache-2.0 / CC-BY-4.0.
- Content of this repository (README, demo page, demo videos): CC-BY-4.0; please cite the source when reusing.
- Robot models in the demo videos (Sharpa Wave, Vega / Dexmate) belong to their respective vendors and are used for technical demonstration only.
- Warehousing/sorting scenarios, model weights and commercial partnership details are not part of this public repository.

See [NOTICE.md](NOTICE.md).
