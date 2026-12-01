# Dual-Source Embodied Data Engine (V2D × FEDE)

**Two sources of robot motion data for logistics.** V2D recovers motion from human egocentric video. FEDE generates and executes tasks in simulation. The project uses both routes to develop motion data for parcel induction and tote exchange.

[Live demo](https://shangyulei-hit.github.io/v2d-ego/) · [Airplane comparison](https://shangyulei-hit.github.io/v2d-ego/#retarget) · [FEDE source](fede/) · [Evidence index](docs/evidence.md) · [中文](README.md)

| Source | Pipeline | Outputs |
| --- | --- | --- |
| **V2D · Human video** | Reconstruct hand and object trajectories, solve whole-sequence IK, and evaluate contact-based execution in simulation | Reconstructed and robot trajectories, kinematic replay, RL evaluation records |
| **FEDE · Simulated tasks** | Generate seeded EAL scenes and use CaP (Code as Policies) to generate task programs, call robot skills, and record execution | Scene configurations, programs, execution trajectories, acceptance records |

V2D supplies timed human demonstrations. FEDE generates and validates logistics trajectories in simulation. In reference-conditioned experiments, CaP used V2D retargeted trajectories to generate candidate programs for physical evaluation. The two sources target a shared logistics task model. Joint training, reuse across workstations, and real-robot transfer remain to be validated.

## V2D · Airplane motion retargeting

| Whole-sequence IK with forearm-direction constraints | Official fixed-torso, per-frame IK control |
| :---: | :---: |
| [![Improved retargeting, upper-body view](docs/media/airplane_optimized_upper.jpg)](https://shangyulei-hit.github.io/v2d-ego/#retarget) | [![Official control, upper-body view](docs/media/airplane_baseline_upper.jpg)](https://shangyulei-hit.github.io/v2d-ego/#retarget) |

Both kinematic replays use the same 26-second, 780-frame human demonstration. The improved method calibrates the workspace in front of the chest, then solves the full sequence with forearm-direction, joint-velocity, and acceleration constraints.

| Displayed trajectory | Improved method | Official control |
| --- | ---: | ---: |
| Largest frame-to-frame arm joint change | **5.11°** | 159.96° |
| Mean wrist tracking error | **1.17 mm** | 127.3 mm |
| P95 wrist tracking error | **2.79 mm** | 174.3 mm |

Joint changes are measured directly from the displayed trajectories. Wrist errors are measured against reconstructed targets under the respective workspace configurations. [Synchronized playback](https://shangyulei-hit.github.io/v2d-ego/#retarget) · [Trajectory provenance and metrics](docs/evidence.md#飞机对照的轨迹与指标)

The [tissue-box demo](https://shangyulei-hit.github.io/v2d-ego/#pipeline) shows source video, reconstruction, retargeting, and contact-based RL execution. With object assist forces and torques disabled, the tissue-box episode completed **13/13 s**. The airplane episode terminated at **24.4/26 s** after exceeding the object position error threshold. Both evaluations ran in simulation.

## FEDE · Logistics simulation and CaP execution

EAL uses seeds to reproduce workstations, inventory, and lighting. CaP generates task programs, calls robot skills, runs them in physics simulation, and records trajectories, key events, and acceptance results.

| Parcel induction · Unitree G1 | Tote exchange · PAL TIAGo++ |
| :---: | :---: |
| [![G1 transporting a parcel](docs/media/fede/g1-lift.jpg)](https://shangyulei-hit.github.io/v2d-ego/#g1_parcel_sorting) | [![TIAGo++ delivering a loaded tote](docs/media/fede/tiago-delivery.jpg)](https://shangyulei-hit.github.io/v2d-ego/#tiago_tote_exchange) |
| The selected parcel completed one pick, barcode scan, and conveyor handoff cycle. | The robot delivered a loaded tote and refilled the shelf with an empty one. The source execution and replay passed native success checks. |

The site includes 20-second highlights and full first-person and third-person recordings. The G1 and TIAGo++ examples run for approximately **1:23** and **11:05** respectively and each show a single simulation execution.

- **Reproducible scenes.** Two tasks, two robots, and two seeds produce eight scene instances. Robots share the sampled world for a given task and seed. The gallery and parameter table cover fixture layout, stock, target shelf positions, clutter, and lighting. [Scenes and parameters](https://shangyulei-hit.github.io/v2d-ego/#variations)
- **Historical runs.** P01 and P03 passed single-item acceptance. P11 sorted the target with incidental contact. The deeper-stance P03 run was excluded from independent acceptance. The Qwen and GLM continuous runs each completed one of five items and failed full-round acceptance. [Execution recordings](https://shangyulei-hit.github.io/v2d-ego/#appendix)

## Public code

- [`fede/`](fede/) contains the FEDE and CaP implementations and configuration. Dependencies are listed in [`fede/pyproject.toml`](fede/pyproject.toml).
- [`v2d_ego/`](v2d_ego/) provides a NumPy-based trajectory validator and CSV exporter. The full V2D runtime, model weights, and original audit artifacts are maintained in the research workspace.

```bash
python -m pip install -e .
python -m v2d_ego validate result.npz
python -m v2d_ego export result.npz out.csv
```

The team independently extends NVIDIA [Video-to-Data](https://github.com/nvidia-isaac/video_to_data). See [LICENSE](LICENSE.md) and [NOTICE](NOTICE.md) for licensing and attribution.
