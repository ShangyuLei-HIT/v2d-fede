# 具身双源（V2D × FEDE）

**面向物流机器人的双源动作数据引擎。** 从真人第一人称视频提取动作，也用仿真生成可执行的任务和轨迹。两路围绕包裹供包与周转箱更换积累动作数据、回放和验收记录。

[在线演示](https://shangyulei-hit.github.io/v2d-ego/) · [飞机动作对照](https://shangyulei-hit.github.io/v2d-ego/#retarget) · [FEDE 源码](fede/) · [证据索引](docs/evidence.md) · [English](README.en.md)

| 数据来源 | 处理流程 | 产出 |
| --- | --- | --- |
| **V2D · 第一人称操作视频** | 重建手与物体的时序轨迹，整段 IK 重定向到机器人，进入物理仿真训练与评估 | 重建与关节轨迹、运动学回放、RL 评估记录 |
| **FEDE · 仿真任务** | EAL 按任务和种子生成场景，CaP（Code as Policies）生成任务程序、调用机器人技能并监督执行 | 场景配置、任务程序、执行轨迹与验收结果 |

V2D 提供真人示范的时序动作，FEDE 可生成和验证物流仿真任务轨迹。V2D 的重定向轨迹也已作为 CaP 候选程序生成的参考，用物理执行评估候选。两路动作数据面向同一套物流任务模型，联合训练、跨工位复用和实机迁移仍待验证。

## V2D · 飞机动作重定向

| 改进版 · 连续 IK＋小臂方向约束 | 对照组 · 官方固定躯干逐帧 IK |
| :---: | :---: |
| [![改进版飞机动作，上半身视角](docs/media/airplane_optimized_upper.jpg)](https://shangyulei-hit.github.io/v2d-ego/#retarget) | [![官方基线飞机动作，上半身视角](docs/media/airplane_baseline_upper.jpg)](https://shangyulei-hit.github.io/v2d-ego/#retarget) |

两段运动学回放使用同一条 26 秒、780 帧的真人视频，提供上半身与整机两个视角。改进版校准胸前工作区，在整段轨迹上加入小臂方向约束，并约束关节速度与加速度。

| 回放所用轨迹 | 改进版 | 官方对照组 |
| --- | ---: | ---: |
| 相邻帧手臂关节最大跳变 | **5.11°** | 159.96° |
| 手腕位置跟踪误差 · 均值 | **1.17 mm** | 127.3 mm |
| 手腕位置跟踪误差 · P95 | **2.79 mm** | 174.3 mm |

关节跳变直接从两段回放的轨迹计算。手腕误差衡量各自工作区配置下对重建目标的跟踪。 [同步播放](https://shangyulei-hit.github.io/v2d-ego/#retarget) · [轨迹出处与计算口径](docs/evidence.md#飞机对照的轨迹与指标)

[纸盒任务四阶段演示](https://shangyulei-hit.github.io/v2d-ego/#pipeline)串起第一人称视频、三维重建、运动学重定向和强化学习接触执行。关闭物体辅助力与力矩后，纸盒首回合通过 **13/13 秒**，飞机在 **24.4/26 秒**因物体位置误差超限终止。评估在仿真中完成。

## FEDE · 物流仿真与 CaP 执行

EAL 用种子复现工位、库存和光照，CaP 将任务拆成可执行程序，调用机器人技能，在物理仿真中执行，并保存轨迹、关键事件和验收结果。

| 包裹供包 · Unitree G1 | 周转箱更换 · PAL TIAGo++ |
| :---: | :---: |
| [![G1 执行场景中的包裹搬运](docs/media/fede/g1-lift.jpg)](https://shangyulei-hit.github.io/v2d-ego/#g1_parcel_sorting) | [![TIAGo++ 在交付区搬运载货箱](docs/media/fede/tiago-delivery.jpg)](https://shangyulei-hit.github.io/v2d-ego/#tiago_tote_exchange) |
| 抓取目标包裹、读码、放置到输送带，选定包裹完成一次物理执行周期。 | 取出并交付载货箱、取空箱并补位，原任务与重放通过原生成功检查。 |

展示页提供两段 20 秒原速速览，以及完整执行的第一、第三人称录像。完整 G1 和 TIAGo++ 样例分别约 **1 分 23 秒**与 **11 分 05 秒**，均为单次仿真执行。

- **可复现场景**。两类任务各用两个种子生成世界，对 G1 与 TIAGo++ 分别部署，共 8 个场景实例。同任务同种子的两种机器人共享世界采样。随机项包括工作台位置与尺寸、任务库存、货位、杂物和光照。展示页提供场景图与参数范围。 [场景与参数](https://shangyulei-hit.github.io/v2d-ego/#variations)
- **历史验收**。P01、P03 有单件通过记录，P11 完成分拣时碰动了相邻包裹，P03 较深站位版在独立验收中被排除。Qwen 与 GLM 的连续回合各完成 1/5，整轮未通过。 [执行录像](https://shangyulei-hit.github.io/v2d-ego/#appendix)

## 公开代码

- [`fede/`](fede/) 包含 FEDE、CaP 核心实现与配置。运行环境和可选依赖见 [`fede/pyproject.toml`](fede/pyproject.toml)。
- [`v2d_ego/`](v2d_ego/) 提供 NumPy 轨迹包校验与 CSV 导出。完整 V2D 运行环境、模型权重和原始审计产物保存在研究工作区。

```bash
python -m pip install -e .
python -m v2d_ego validate result.npz
python -m v2d_ego export result.npz out.csv
```

V2D 路线以 NVIDIA [Video-to-Data](https://github.com/nvidia-isaac/video_to_data) 为上游，由团队独立二次开发。许可与上游归属见 [LICENSE](LICENSE.md) 和 [NOTICE](NOTICE.md)。
