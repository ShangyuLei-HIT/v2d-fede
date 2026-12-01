# 具身双源（V2D × FEDE）

**给物流机器人做训练数据。** 学会抓取、扫码和换箱，机器人需要知道每一步怎么动。我们从真人示范里提取动作，也让机器人在虚拟工位里做任务，把每一步的动作记录下来，用于后续训练和评估。

[在线展示](https://shangyulei-hit.github.io/v2d-ego/) · [V2D 视频案例](https://shangyulei-hit.github.io/v2d-ego/#v2d) · [FEDE 物流演示](https://shangyulei-hit.github.io/v2d-ego/#fede) · [English](README.en.md)

两路已有仿真原型。团队已用视频得到的轨迹为仿真程序提供候选动作，并在物理仿真中评估。两路数据的联合训练、跨工位复用和实机迁移仍待验证。

## V2D · 视频到动作

给系统一段第一人称操作视频，它会重建手和物体的运动，算出机器人各关节该怎么动。输出的关节轨迹可直接回放，也能作为仿真训练的参考。

### 任务的四个阶段

| 阶段 | 这一步在做什么 | 案例一 · 26 秒 | 案例二 · 13 秒 |
| --- | --- | --- | --- |
| **真人操作示范** | 第一人称视频记录双手如何抓持和移动物体，是系统的输入。 | [播放](https://shangyulei-hit.github.io/v2d-ego/media/ego_26s.mp4) | [播放](https://shangyulei-hit.github.io/v2d-ego/media/tissue_ego_13s.mp4) |
| **位姿重建** | 估计手和物体每一帧的位置与朝向，并补出可见的小臂。 | [播放](https://shangyulei-hit.github.io/v2d-ego/media/airplane_pose_26s.mp4) | [播放](https://shangyulei-hit.github.io/v2d-ego/media/tissue_pose_13s.mp4) |
| **动作重定向** | 把人的动作换算成机器人双臂和手指的关节轨迹，观察机器人能否复现同样的操作。 | [播放](https://shangyulei-hit.github.io/v2d-ego/media/airplane_optimized_upper.mp4) | [播放](https://shangyulei-hit.github.io/v2d-ego/media/tissue_optimized_13s.mp4) |
| **物理仿真验证** | 用轨迹指导强化学习，在有接触和摩擦的仿真里检验机器人能否完成整段任务。 | [播放](https://shangyulei-hit.github.io/v2d-ego/media/rl_airplane_third.mp4) | [播放](https://shangyulei-hit.github.io/v2d-ego/media/tissue_rl_13s.mp4) |

关闭物体辅助力与力矩后，案例二首回合完成 **13/13 秒**。案例一运行到 **24.4/26 秒**，因物体位置偏差超限终止。 [四阶段视频并排观看](https://shangyulei-hit.github.io/v2d-ego/#pipeline)

### 动作重定向对照

两段回放用的是案例一的同一段真人视频。改进版在整个序列上计算机器人关节动作，约束小臂朝向，并校准机器人胸前的操作范围。同步播放时，可以看到机器人手臂的动作更连贯。

| 改进版 · 连续 IK＋小臂方向约束 | 对照组 · 官方固定躯干逐帧 IK |
| :---: | :---: |
| [![改进版上半身回放](docs/media/airplane_optimized_upper.jpg)](https://shangyulei-hit.github.io/v2d-ego/#retarget) | [![官方基线上半身回放](docs/media/airplane_baseline_upper.jpg)](https://shangyulei-hit.github.io/v2d-ego/#retarget) |
| **5.11°** · 相邻帧手臂关节最大角度变化 | **159.96°** · 同一指标 |

关节跳变由两段回放使用的轨迹计算。手腕位置误差均值分别为 **1.17 mm** 和 **127.3 mm**，衡量各自工作区配置下，机器人对视频重建轨迹的跟随程度。 [同步播放](https://shangyulei-hit.github.io/v2d-ego/#retarget) · [计算口径](docs/evidence.md#飞机对照的轨迹与指标)

公开的 [`v2d_ego/`](v2d_ego/) 可校验轨迹数据并导出 CSV。该路线在 NVIDIA [Video-to-Data](https://github.com/nvidia-isaac/video_to_data) 基础上由团队独立二次开发。 [上游归属与许可](NOTICE.md)

```bash
python -m pip install -e .
python -m v2d_ego validate result.npz
python -m v2d_ego export result.npz out.csv
```

## FEDE · 物流仿真与动作生成

FEDE 在仿真里搭建物流工位（EAL），可以改变设备位置、库存和光照。同一个任务因此能在不同工位布置下生成样例。CaP 让模型把任务写成可执行程序，机器人据此抓取、扫描和搬运。系统记录动作轨迹和执行结果，供后续训练或复查。

### 完整作业流程

| 包裹供包 · Unitree G1 | 周转箱更换 · PAL TIAGo++ |
| :---: | :---: |
| [![G1 搬运目标包裹](docs/media/fede/g1-lift.jpg)](https://shangyulei-hit.github.io/v2d-ego/#g1_parcel_sorting) | [![TIAGo++ 搬运载货箱](docs/media/fede/tiago-delivery.jpg)](https://shangyulei-hit.github.io/v2d-ego/#tiago_tote_exchange) |
| 抓取目标包裹、扫码并送上输送带。选定包裹完成一次完整的仿真作业。 | 取走载货箱并交付，再把空箱补回货位。原任务与轨迹重放均通过仿真验收。 |

两组各有 20 秒关键片段，以及机器人视角和第三人称的全程录像，分别约 **1 分 23 秒**和 **11 分 05 秒**。场景区另展示 6 张动作截图和 8 个可复现的静态场景。 [作业录像](https://shangyulei-hit.github.io/v2d-ego/#actions) · [随机场景](https://shangyulei-hit.github.io/v2d-ego/#variations)

### 多模型动作生成与执行

同一套 CaP 框架已接入 **GLM** 和**本地部署的千问（Qwen）**。两种模型均生成了任务程序，机器人在仿真中执行后留下了可回放的动作轨迹。千问有单件分拣完成记录，两种模型在连续五件任务中各完成 1 件。展示页并列放出两个模型的录像和参考脚本的验收记录，共 10 段视频。 [多模型演示](https://shangyulei-hit.github.io/v2d-ego/#appendix)

公开的 [`fede/`](fede/) 包含 FEDE 和 CaP 的核心实现与配置。 [运行依赖](fede/pyproject.toml)
