# Dual-Source Embodied Data Engine

**A dual-source motion data engine for logistics robots.** The project collects motion data from human demonstrations and logistics simulations to support training and evaluation for tasks such as picking, barcode scanning, and tote exchange.

- **V2D (Video to Data)** reconstructs hand and object motion from human demonstrations and converts that motion into robot joint trajectories.
- **FEDE (Failure-aware Embodied Data Engine)** generates and executes logistics tasks in simulation, recording motion trajectories and both successful and failed outcomes for training and review.

[Live showcase](https://shangyulei-hit.github.io/v2d-fede/) · [V2D cases](https://shangyulei-hit.github.io/v2d-fede/#v2d) · [FEDE demos](https://shangyulei-hit.github.io/v2d-fede/#fede) · [中文](README.md)

Both routes have simulation prototypes. The team has used video-derived trajectories to propose candidate motions for simulation programs and evaluated the candidates in physics simulation. Joint training, reuse across workstations and real-robot transfer remain to be validated.

## V2D · Video to robot motion

V2D reconstructs hand and object motion from a first-person video and calculates how the robot's joints should move. The resulting trajectories can be replayed or used as references for training in simulation.

### The four stages

| Stage | Stage description | Case 1 · 26 s | Case 2 · 13 s |
| --- | --- | --- | --- |
| **Human demonstration** | The first-person recording captures how the operator holds and moves the object. | [Play](https://shangyulei-hit.github.io/v2d-fede/media/ego_26s.mp4) | [Play](https://shangyulei-hit.github.io/v2d-fede/media/tissue_ego_13s.mp4) |
| **Pose reconstruction** | The system estimates the position and orientation of the hands and object over time and reconstructs the visible forearms. | [Play](https://shangyulei-hit.github.io/v2d-fede/media/airplane_pose_26s.mp4) | [Play](https://shangyulei-hit.github.io/v2d-fede/media/tissue_pose_13s.mp4) |
| **Motion retargeting** | The recovered motion is translated into joint trajectories for the robot's arms and fingers. | [Play](https://shangyulei-hit.github.io/v2d-fede/media/airplane_optimized_upper.mp4) | [Play](https://shangyulei-hit.github.io/v2d-fede/media/tissue_optimized_13s.mp4) |
| **Physics simulation** | The trajectory guides reinforcement learning, and the robot is evaluated in simulation with contact and friction. | [Play](https://shangyulei-hit.github.io/v2d-fede/media/rl_airplane_third.mp4) | [Play](https://shangyulei-hit.github.io/v2d-fede/media/tissue_rl_13s.mp4) |

With object assist forces and torques disabled, Case 2 completed **13/13 s** on its first episode. Case 1 reached **24.4/26 s** before exceeding the object position error threshold. [Watch all four stages of both cases](https://shangyulei-hit.github.io/v2d-fede/#pipeline)

### Motion retargeting comparison

Both replays use the same human demonstration from Case 1. The improved method solves the sequence as a whole, constrains forearm direction and calibrates the robot's working area in front of its chest. The synchronized replays show smoother arm motion.

| Improved sequence-wide IK with forearm-direction constraints | Official fixed-torso, per-frame IK control |
| :---: | :---: |
| [![Improved upper-body replay](docs/media/airplane_optimized_upper.jpg)](https://shangyulei-hit.github.io/v2d-fede/#retarget) | [![Official upper-body replay](docs/media/airplane_baseline_upper.jpg)](https://shangyulei-hit.github.io/v2d-fede/#retarget) |
| **5.11°** maximum arm-joint change between frames | **159.96°** on the same measure |

The joint angle changes are calculated from the trajectories used for playback. Mean wrist tracking errors are **1.17 mm** and **127.3 mm** against targets in the respective workspace configurations. [Synchronized comparison](https://shangyulei-hit.github.io/v2d-fede/#retarget) · [Evidence](docs/evidence.md#飞机对照的轨迹与指标)

The public [`v2d_ego/`](v2d_ego/) package validates trajectory bundles and exports CSV. The team independently extends NVIDIA [Video-to-Data](https://github.com/nvidia-isaac/video_to_data). [Attribution and licensing](NOTICE.md)

```bash
python -m pip install -e .
python -m v2d_ego validate result.npz
python -m v2d_ego export result.npz out.csv
```

## FEDE · Logistics simulation and motion generation

FEDE builds virtual logistics workstations with EAL and varies fixture layout, stock and lighting. CaP lets a model write an executable program for a task. A simulated robot follows the program, and the system logs each action and the outcome for training or review.

### Full logistics workflows

| Parcel induction · Unitree G1 | Tote exchange · PAL TIAGo++ |
| :---: | :---: |
| [![G1 transporting the target parcel](docs/media/fede/g1-lift.jpg)](https://shangyulei-hit.github.io/v2d-fede/#g1_parcel_sorting) | [![TIAGo++ delivering a loaded tote](docs/media/fede/tiago-delivery.jpg)](https://shangyulei-hit.github.io/v2d-fede/#tiago_tote_exchange) |
| A selected parcel goes through picking, barcode scanning and conveyor handoff in one complete simulation cycle. | The robot delivers a loaded tote and refills its shelf position with an empty one. The execution and replay passed their simulation checks. |

Each example includes a 20-second highlight and full first-person and third-person recordings, running about **1:23** and **11:05** respectively. The gallery adds six execution stills and eight reproducible static scenes. [Workflow videos](https://shangyulei-hit.github.io/v2d-fede/#actions) · [Scene variations](https://shangyulei-hit.github.io/v2d-fede/#variations)

### Motion generation and execution across models

The same CaP framework has been used with **GLM** and **locally deployed Qwen**. Both models produced task programs that yielded replayable robot trajectories in simulation. Qwen completed a single-item sorting run, and each model completed one of five items in its continuous run. The showcase displays ten clips from the model and reference-script runs. [Model demos](https://shangyulei-hit.github.io/v2d-fede/#appendix)

The public [`fede/`](fede/) directory contains the FEDE and CaP implementations and configuration. [Runtime dependencies](fede/pyproject.toml)
