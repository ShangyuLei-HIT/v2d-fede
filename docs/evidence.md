# 证据索引 / Evidence index

本页说明演示页与 README 中每个数字的出处与记录方式。公开仓库不包含原始审计 JSON
（体积大、且上游权重与未验收实验不便公开），可按需提供给评审核验。

## 记录方式

每次运行在其输出目录内留下三类产物：

1. **验收 JSON**：`*_acceptance.json`、`*_validation.json`、`final_validation_checks.json`
   —— 阈值、逐项通过/失败、失败原因。
2. **对比 CSV**：`comparison_summary.csv`、`comparison.csv`、`*_trajectory.csv`
   —— 多种方法的逐项指标与逐帧轨迹。
3. **运行日志与资源台账**：`*.log`、`*_resources.json`、`operations.json`
   —— 实际执行命令、耗时、被拒绝的尝试与失败记录。

所有运行目录位于私有工作区：

```
video_to_data/reconstruction/data/outputs/
├── airplane_official_26s_provided_mesh/   26 秒视频的重建结果
├── airplane_official_physical_26s/        官方基线（固定躯干逐帧 IK）审计与物理诊断
├── airplane_robot_26s/                    Sharpa 双手重定向
├── airplane_whole_robot_26s/              Vega + Dexmate 整机重定向
├── v2d_default_v1/                        默认算法、质量闸门、第二段视频泛化
├── three_ego_tasks_20261109/              三段公开 ego 视频、九条轨迹
└── cap_rl_20261125/                       CaP / RL 预算对照
```

## 1. 输入与重建（26 秒 / 780 帧）

| 声明 | 数值 | 记录位置 |
|---|---|---|
| 视频规格 1280×800 / 780 帧 / 30 fps / 26.000 s | 完整解码通过 | `airplane_official_26s_provided_mesh/video_validation.json` |
| 相机、物体、左右腕逐帧有效 | 780 / 780 | 同目录 `official_acceptance.json`（`frames=780`、`failures=[]`、`passed=true`） |
| 物体重投影掩码 IoU | 均值 0.703 / 最低 0.433 | 该运行的验收记录与审计日志 |
| 双手深度对齐 | 780 / 780 | 该运行的验收记录 |
| 世界坐标自洽（独立相机组合误差） | 1.04e-07 | `result_slam_gravity_aligned/independent_world_consistency.json` |

> `official_acceptance.json` 明确声明其检查范围是"轨迹包完整性与运动有效性"，
> 并写明 `accuracy_note`：文件完整与运动检查**不证明**米制尺度或视觉重建精度。

## 2. 双手重定向（Sharpa）

| 声明 | 数值 | 记录位置 |
|---|---|---|
| 每手关节数 / 有效帧 | 22 / 780 | `airplane_robot_26s/retarget_validation.json` |
| 关节限位数值误差 | 5.46e-08 rad | 同目录验收与审计记录 |
| 相邻帧指关节角度变化上限 | 0.200001 rad（6 rad/s） | `airplane_robot_26s/temporal_filter.json` |
| 镜像左手等价性 | 32 组随机姿态误差 0 | `reconstruction/data/weights/mano_mirror/mirror_provenance.json` |
| IK 目标位置平均误差 | 约 2.2–2.3 cm | 该运行验收记录 |

## 3. 整机重定向（Vega + Dexmate）

| 声明 | 数值 | 记录位置 |
|---|---|---|
| 可视部件 / 活动关节 | 95 / 61 | `airplane_whole_robot_26s/whole_robot_acceptance.json` |
| 关节有效帧 | 61 关节 × 780 帧 | 同上 |
| 手腕跟踪误差 | 均值 5.55 mm / P95 22.76 mm | 同上及其审计记录 |
| 指尖跟踪误差 | 均值 5.53 mm / P95 22.45 mm | 同上 |
| 最大角速度限值比 | 0.99004 | 同上 |
| 刚体变换组合误差 | 1.71e-07 | `airplane_whole_robot_26s/sequence_optimization.json` |

## 4. RL 策略（Isaac Lab / RSL-RL）

| 声明 | 数值 | 记录位置 |
|---|---|---|
| 每任务 PPO 更新 | 20000 次 | 训练日志与最终 checkpoint 校验 |
| 纸盒无辅助首回合 | 260 控制步 / 13 s 通过 | 最终评估验收记录 |
| 纸盒物体位置误差 | 均值 3.95 cm / P95 5.60 cm / 最大 5.98 cm | 同上 |
| 飞机任务 | 24.4 / 26 s 失败（物体位置误差） | 同上（失败原样保留） |
| 训练耗时（并行去重，含失败与续训） | 飞机 ≈70 h06m；纸盒 ≈68 h59m；合计 ≈71 h49m | 训练计时汇总 JSON / CSV |

## 5. 跨视频泛化与公开任务

| 声明 | 数值 | 记录位置 |
|---|---|---|
| 第二段 13 s 视频同一默认参数跑通 | 通过 | `v2d_default_v1/heldout_revision_notes.json`、`final_validation_checks.json` |
| 三段公开 ego 视频 | 696 帧 = 137+260+299；34.80 s；9 条 58-DOF 轨迹 | `three_ego_tasks_20261109/delivery_manifest.json` |
| 腕部跟踪误差（杯 / 簸箕 / 锅） | 官方 IK 29.45 / 51.66 / 26.27 mm → 优化后 15.93 / 4.29 / 2.54 mm | `three_ego_tasks_20261109/comparison_summary.csv` |
| 加前臂方向条件后 | 20.69 / 6.62 / 3.98 mm（前臂方向误差同时下降） | 同上 |
| 前臂方向误差（官方 → 加前臂条件） | 27.81°→23.73° / 25.38°→21.06° / 29.41°→23.55° | 同上 |
| 精度闸门 | 三个案例 `acceptance_passed=false` | 同上、`delivery_selection.json` |

> 表中能直接落到 `comparison_summary.csv` 的数字已逐行核对。该 CSV 同时记录了
> 关节限位、限速、原始躯干姿态、碰撞球、加速度、腕/物工作空间等分项通过情况。

## 6. CaP / RL 预算对照

| 声明 | 数值 | 记录位置 |
|---|---|---|
| 每组固定预算 | 10800 s（3 小时） | `cap_rl_20261125/study/protocol.json` |
| 六组实验 | 纸盒 / 飞机 × alternating / pure_rl / pure_cap | `cap_rl_20261125/study/comparison.csv` |
| 完整无辅助物理回放 | 0 / 6 通过 | `cap_rl_20261125/study/physical_replay_acceptance.json` |
| 终点评分 | 各分支原生 reward，禁止事后挑选主路 | `cap_rl_20261125/study/final_report.md` |

## 7. 官方基线对照（26 秒飞机任务）

演示页第 04 节与 README「官方基线 vs 我们的改进」中的对照组数字来自官方流程审计：

| 声明 | 数值 | 记录位置 |
|---|---|---|
| 官方固定躯干逐帧 IK · 手腕位置误差 | 均值 12.73 cm / P95 17.43 cm / 最大 27.47 cm | `airplane_official_physical_26s` 审计记录 |
| 官方固定躯干逐帧 IK · 手腕朝向误差 | 均值 56.37° | 同上 |
| 官方固定躯干逐帧 IK · 相邻帧手臂关节最大跳变 | 159.96° | 同上 |
| 双手腕同时 < 4 cm 的帧 | 0 / 780 | 同上 |
| 官方验收结论 | 不合格（未满足官方建议验收要求） | 同上 |
| 上游 simple 2DGS 网格尺度导出偏差 | 相对 4.7367%，最大顶点偏差 7.56 mm | `mesh_scale_export_audit.json` |
| 修正后重建与位姿一致性 | 780 帧位姿数组不变 | 同上 |

> 官方基线审计页（`official_v2d_airplane_26s_media_package.html`，生成时间
> 2026-10-28T04:19:06Z）同时说明了审计边界：该审计针对官方重建默认配置、支撑面推断
> 与固定躯干逐帧 IK 路径，**不构成**对 V2D 完整 CHORD 算法本身的否定。
> 两组误差都是对重建目标的跟踪误差；官方基线与改进版使用不同的基线配置。

## 8. 展示素材与来源

演示页 `docs/index.html` 的视频均为真实运行输出的直接导出或无损转码，未做内容修改：

| 演示素材 | 来源 | 说明 |
|---|---|---|
| `compare_whole_robot_26s.mp4` 等 26 s 对照 | `airplane_whole_robot_26s` 渲染产物 | 原片 / Sharpa / 整机 / 重建对照 |
| `ik_compare_airplane_26s.mp4` | `airplane_whole_robot_26s` 的 `current_render/three_methods` | 官方初版 / 整段 IK / 整段 IK+小臂；原始 1440×800 素材在私有工作区，公开版为 960×534 转码 |
| `official_vega_26s.mp4` | `airplane_official_physical_26s` 审计包 | 官方固定躯干逐帧 IK 基线单路回放（sha256 `216ee985…`） |
| `ik_compare_tissue_13s.mp4`、`tissue_*.mp4` | 纸盒（纸巾盒）任务运行与 held-out 复跑 | 四段均为 13 s 完整原速；重定向为无物理运动学回放 |
| `rl_tissue_*.mp4`、`rl_airplane_*.mp4` | RL 最终评估回放 | 第一 / 第三人称；飞机片段止于 24.4 s |
| `ego3_*.mp4`、`robot3_*.mp4` | `three_ego_tasks_20261109` | 三段公开 ego 视频与九条轨迹对应的回放 |
| `cap_g1_20s.mp4`、`cap_tiago_20s.mp4` | EAL / CaP 运行 | 原速关键片段拼接，各 20 s；对应单次任务验证 |
| `heldout_mesh.mp4` | `v2d_default_v1` | 第二段 13 s 未参与调参视频的联合网格重建 |

> 视频中的机器人动作是运动学回放或物理仿真，不是真机执行；机器人模型版权归各厂商所有，
> 仅用于技术展示。

## 关于"误差"的定义

以上所有毫米/角度误差都是**对重建目标的跟踪误差**，不是相对真实世界的绝对精度。
单目深度没有独立测量验证，绝对尺度来自估计与标定假设。README 与演示页均已写明这一点。
