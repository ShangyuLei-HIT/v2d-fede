<div align="center">

# V2D-Ego

**一段第一人称操作视频 → 整台机器人的动作 + 可训练策略**

单目视频 · 4D 场景重建 · 整机重定向 · 物理仿真 RL · 每一步可复核

[🌐 在线演示](https://shangyulei-hit.github.io/v2d-ego/) · [English](README.en.md) · [已验证指标](#已验证到什么程度) · [与上游的关系](#与-nvidia-video-to-data-的关系) · ![CI](https://github.com/ShangyuLei-HIT/v2d-ego/actions/workflows/ci.yml/badge.svg)

[![V2D-Ego：左侧为 iPhone 第一人称原片，右侧为重定向后的 Vega + Sharpa 整机机器人](docs/media/hero.gif)](https://shangyulei-hit.github.io/v2d-ego/)

<sub>左：iPhone 第一人称原片（26 秒 / 780 帧）　右：由重建轨迹驱动、61 个活动关节全部求解后的整机机器人回放</sub>

</div>

---

## 三十秒看懂

| 输入 | 管线 | 输出 |
|---|---|---|
| 手机拍的一段操作视频<br>（1280×800，26 秒，无深度、无标定、无动捕） | 视频理解 → 4D 重建 → 机器人重定向 → 物理仿真 RL<br>每一步都有独立审计与质量闸门 | 逐帧轨迹数据（npz/csv）<br>整机机器人动作<br>可部署策略 |

**一句话定位**：具身智能的瓶颈不是模型，是**数据**。V2D-Ego 把「人拍一次」变成「机器人练一万次」——视频是最便宜的监督信号，我们把它变成机器人能直接训练的资产。

---

## 为什么做这件事

- **遥操作采集太贵**。一条高质量操作轨迹需要专业设备、熟练操作员和大量真机时间，规模化复制困难。
- **视频是免费且海量的**。人类每天都在拍操作视频，但它对人有用、对机器人无用——缺的是从像素到关节的转换。
- **仿真能守门**。把动作放进物理仿真跑 RL，跑不过的轨迹就是坏数据。这让「数据质量」第一次变得可度量。

我们做的不是又一个 VLA 大模型，而是**数据生产管线 + 质量闸门**：把不规则的人类视频，压成有指标、可拒收、可追溯的机器人训练数据。

---

## 效果展示

> 全部视频均为真实运行输出，未剪辑加速；失败的结果也如实保留。点击图片进入[在线演示](https://shangyulei-hit.github.io/v2d-ego/)，可对比原片、同步播放、切换第一/第三人称。

### 一、原片 → 整机机器人

[![原片与整机机器人并排对照](docs/media/poster_compare_whole_robot_26s.jpg)](https://shangyulei-hit.github.io/v2d-ego/#pipeline)

26 秒视频被重定向到 Vega + Dexmate 移动操作机器人：95 个可视部件、61 个活动关节（双臂 14 + 手指 44 + 腰部 3），780 帧逐帧求解。手腕跟踪平均误差 **5.55 mm**，P95 **22.8 mm**。

### 二、4D 重建：相机 / 物体 / 双手

[![四视角重建对照](docs/media/recon.gif)](https://shangyulei-hit.github.io/v2d-ego/#recon)

单目视频解出：相机内参与会聚轨迹、物体 6-DoF 位姿与纹理网格、左右手 MANO 参数（15 关节轴角）、稠密深度与掩码。四视角查看器里可以看到重建的手与物体在真实相机坐标系下对齐。物体重投影掩码 IoU 均值 **0.703**（最低 0.433）。

### 三、双手灵巧手重定向

[![原片与 Sharpa 双灵巧手对照](docs/media/poster_compare_hands_26s.jpg)](https://shangyulei-hit.github.io/v2d-ego/#recon)

人类双手被重定向到 Sharpa Wave 双浮动灵巧手：每只手 22 个关节，780 帧全部有效，关节限位数值误差 **5.5e-08 rad**，指关节角速度限制在 **6 rad/s** 以内。

### 四、RL 训练出来的策略

[![纸盒任务：无辅助物理评估](docs/media/rl_win.gif)](https://shangyulei-hit.github.io/v2d-ego/#rl)

用重定向轨迹驱动 Isaac Lab 环境，RSL-RL PPO 训练 **20000 次更新**。
**纸盒任务**：无辅助首回合 **13/13 秒完整通过**（物体位置误差均值 3.95 cm）。
**飞机任务**：在 **24.4/26 秒**因物体位置误差超限终止——我们把失败原样保留，不补帧、不拼接成"成功"。

---

## 已验证到什么程度

所有数字都来自独立审计产物（JSON/CSV），不是目测。我们刻意区分"通过"与"未通过"（每个数字的出处见 [证据索引](docs/evidence.md)）：

| 环节 | 已验证结果 | 状态 |
|---|---|---|
| 输入视频 | 1280×800 第一人称，26.000 秒 / 780 帧 / 30 fps，完整解码 | ✅ |
| 4D 重建 | 相机、物体、左右腕各 780 帧全有效；双手深度对齐 780/780；物体重投影 IoU 均值 0.703 | ✅ |
| 双手重定向 | Sharpa，22 关节/手 × 780 帧；限位误差 5.5e-08 rad；指速 ≤ 6 rad/s | ✅ |
| 整机重定向 | Vega+Dexmate，61 活动关节 × 780 帧；手腕误差 5.55 mm / P95 22.8 mm | ✅ |
| RL · 纸盒 | 20000 次 PPO 更新；无辅助首回合 13/13 秒通过 | ✅ |
| RL · 飞机 | 20000 次 PPO 更新；24.4/26 秒失败，如实保留 | ❌ 如实记录 |
| 泛化 | 换一段未参与调参的 13 秒视频，同一套默认参数直接跑通 | ✅ |
| 三个公开 ego 任务 | 696 帧 / 9 条 58-DOF 轨迹；腕部误差官方 IK 29.4/51.7/26.3 mm → 优化 15.9/4.3/2.5 mm；精度闸门未全通过 | ⚠️ 未通过 |
| CaP / RL 预算对照 | 6 组 × 3 小时固定预算；0/6 通过完整无辅助物理回放 | ⚠️ 进行中 |

**我们不说的话**：单目深度没有独立测量验证，绝对尺度仍是估计值；以上毫米级误差都是**对重建目标的跟踪误差**，不等于相对真实世界的三维精度；机器人是运动学回放 + 物理仿真，尚未做真机部署。

---

## 三阶段管线

```
  一段第一人称视频
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ① 视频理解与重建                                             │
│ AnyCalib / GeoCalib 内参 · DROID-SLAM 相机轨迹 · MoGe 深度   │
│ GroundingDINO + SAM2 物体掩码 · FoundationPose 6-DoF 位姿    │
│ WiLoR / HaMeR 双手 · 物体网格配准与尺度标定                  │
└──────────────────────────────────────────────────────────────┘
        │  result.npz：相机 / 物体 / 左右腕世界变换（780 帧）
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ② 机器人重定向                                               │
│ MANO 正运动学 · 双手 Pinocchio/Pink/DAQP 约束 IK             │
│ 整段稀疏 IK + 原始关节角/角速度约束 + 小臂方向条件化         │
└──────────────────────────────────────────────────────────────┘
        │  robot_trajectory.npz：腕部 SE(3) + 每手 22 关节 / 整机 61 关节
        ▼
┌──────────────────────────────────────────────────────────────┐
│ ③ 物理仿真与策略                                             │
│ Isaac Lab 2.3 + RSL-RL PPO · 1024 环境并行 · 20000 次更新    │
│ 无辅助评估：关掉物体辅助力/力矩，只靠策略自己完成            │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
   可部署策略 + 可训练数据资产
```

**质量闸门**是贯穿始终的设计原则：每一阶段都写独立的验收产物（`retarget_validation.json`、`acceptance.json`、`physical_replay_acceptance.json`），任何一项不达标就**拒绝接受**，而不是调低阈值。三条公开 ego 任务里，我们把未通过精度的结果保留为诊断分支，就是这条原则的证明。

---

## 轨迹数据与校验工具

`result.npz` 里每个变换都是 4×4 齐次矩阵：相机、物体、左右腕的逐帧世界位姿，加上 MANO 参数与重力对齐变换。仓库里的 `v2d_ego` 是一个只依赖 NumPy 的读取与校验工具，拿到数据包就能独立验：

```bash
python -m v2d_ego validate result.npz        # 帧数一致性 + 刚体性 + 有效性掩码
python -m v2d_ego export result.npz out.csv  # 导出 4 实体 × N 帧的长表 CSV
```

```python
from v2d_ego import ResultBundle, validate

bundle = ResultBundle.load("result.npz")
report = validate(bundle)      # {"frames": 780, "rigid": {...}, "passed": True}
```

它做的正是质量闸门的第一道检查：旋转块是否正交、行列式是否为 1、齐次末行是否为 `[0,0,0,1]`、各数组帧数是否一致、有效性掩码是否整段为零。CI 在 Python 3.10 / 3.12 / 3.13 上跑 18 个测试（`python -m pytest`）。

---

## 与 NVIDIA Video-to-Data 的关系

本项目基于 NVIDIA 开源的 [Video-to-Data / V2D](https://github.com/nvidia-isaac/video_to_data)（Apache-2.0）做二次开发，**不是 NVIDIA 官方项目**，也不代表 NVIDIA 立场。上游提供了重建模块容器化、重定向工具与 Isaac Lab 环境的坚实底座，我们在此基础上补齐了第一人称全链路并做了工程与实验上的增量：

**我们的增量**

1. **第一人称（ego）全链路默认算法与质量闸门**：把重建 → 重定向 → 审计固化成一条可复现、可拒绝的默认路径，失败不静默放宽。
2. **小臂方向条件化 IK**：人类小臂朝向被显式纳入跟踪目标，整机手腕/指尖跟踪进入毫米级。
3. **整机重定向**：从"悬空双手"扩展到含腰部、双臂、移动底座的 61 关节整机，并保留原始躯干姿态与碰撞约束。
4. **RL 训练与无辅助验收**：双任务各 20000 次 PPO 更新，一次通过、一次失败，均按实际结果报告。
5. **跨视频泛化验证**：在未参与调参的视频上复跑同一套默认参数。
6. **训练预算研究**：固定 3 小时预算下对比纯 RL、纯 CaP（代码即策略）与交替调度三种路线，用原生 reward 做可比终点。

**上游依赖（全部遵循各自许可）**：AnyCalib、GeoCalib、DROID-SLAM、MoGe、GroundingDINO、SAM2、FoundationPose、HaMeR、WiLoR、MANO、Isaac Sim / Isaac Lab、RSL-RL、Sharpa Wave、Vega / Dexmate。

---

## 快速开始

完整工作区（含上游代码快照、Docker 运行时、模型权重、全部运行数据，约 50 GiB）目前在**私有仓库**维护，未公开发布。原因是模型权重与镜像体积大、且部分实验尚未完成验收。

需要复现或评审核验，请在 [Issues](https://github.com/ShangyuLei-HIT/v2d-ego/issues) 留言说明用途，我们可以按需开放只读访问或提供可离线运行的镜像包。

管线入口（私有工作区内）：

```bash
# ① 视频 → 4D 重建 + 双手 + 物体
bash tools/run_official_ego.sh --mounted-runtime \
  --foundation-pose-backend nvlabs_pytorch \
  --video reconstruction/data/inputs/airplane_26s_640x400.mp4 \
  --output-dir reconstruction/data/outputs/airplane_official_26s_provided_mesh \
  --object-mesh reconstruction/assets/textured_mesh.obj \
  --skip-object-scale-estimation --reference-frame 30

# ② 重定向到 Sharpa 双手 / Vega 整机
bash tools/run_robot_retarget.sh
bash tools/run_whole_robot_retarget.sh

# ③ 在 Isaac Lab 中训练策略
python scripts/rsl_rl/train.py --task Sharpa-V2D-v0
```

环境要求：Linux + NVIDIA GPU（A100 80 GB 已验证）、Docker + NVIDIA Container Toolkit、Python 3.10+、Isaac Sim 5.1 / Isaac Lab 2.3。

---

## 里程碑

| 时间 | 进展 |
|---|---|
| 2026-10-26 | 首条 iPhone 第一人称视频跑通官方重建管线（780 帧） |
| 2026-10-27 | 双手 + 整机重定向完成，产出并排对照视频与逐帧数据 |
| 2026-10-29 | 默认算法固化：质量闸门、操作留痕、跨视频泛化验证 |
| 2026-11-03 | 两个任务各 20000 次 PPO 更新跑完（纸盒通过 / 飞机失败如实保留） |
| 2026-11-09 | 三条公开 ego 视频（杯堆叠 / 簸箕双手 / 锅具）批量重建与九条轨迹 |
| 2026-12-01 | 固定预算下 CaP / RL / 交替调度三方对照实验完成 |

---

## 下一步

- **把"通过率"做上去**：当前 13 秒纸盒任务通过、26 秒飞机任务失败，目标是在 26 秒级双手任务上稳定通过。
- **真机部署**：仿真策略 → 真实 Vega / Sharpa 的安全迁移与在线自适应。
- **数据规模化**：从"一条视频两天"到"一条视频两小时"，打通批量吞吐。
- **商业验证**：与仓储/分拣场景的机器人厂商合作，用真实产线任务替换演示任务。

---

## 团队

**物流机器人团队**（[ShangyuLei-HIT](https://github.com/ShangyuLei-HIT)）—— 面向仓储与分拣场景的具身智能数据基础设施。

技术问题、合作意向、复现请求，欢迎提 Issue 或通过 GitHub 主页联系。

---

## 许可与致谢

- 上游软件：[NVIDIA Video-to-Data](https://github.com/nvidia-isaac/video_to_data)，Apache-2.0 / CC-BY-4.0。
- 本仓库内容（README、演示页、演示视频）：CC-BY-4.0，转载与引用请注明来源。
- 演示视频中的机器人模型（Sharpa Wave、Vega / Dexmate）版权归各自厂商所有，仅用于技术展示。
- 仓储与分拣场景、模型权重与商业合作细节不在本仓库公开范围内。

详见 [NOTICE.md](NOTICE.md)。
