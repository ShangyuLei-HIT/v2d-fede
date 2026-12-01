# NOTICE

## 本项目与上游的关系 / Relation to upstream

V2D-Ego 是一个**基于 NVIDIA 开源的 Video-to-Data（V2D）** 进行二次开发的工程项目。

- 上游仓库：<https://github.com/nvidia-isaac/video_to_data>
- 上游许可：源码 Apache-2.0；文档与技能文件 CC-BY-4.0（见上游仓库 `LICENSE`）
- **本项目不是 NVIDIA 官方项目，未获 NVIDIA 背书，不代表 NVIDIA 立场。**
- 本仓库（公开演示仓库）不包含上游源代码副本，仅包含我们自己撰写的文档、演示页面与运行输出的视频素材。

## 上游与第三方组件

管线在私有工作区中调用下列开源组件与资产，各自遵循其原始许可：

| 组件 | 用途 | 许可 |
|---|---|---|
| NVIDIA Video-to-Data | 重建/重定向/仿真框架 | Apache-2.0 |
| AnyCalib, GeoCalib | 相机内参与重力对齐 | 各自许可 |
| DROID-SLAM | 单目相机轨迹 | 各自许可 |
| MoGe | 单目深度 | 各自许可 |
| GroundingDINO, SAM2 | 物体检测与分割 | 各自许可 |
| FoundationPose | 物体 6-DoF 位姿 | 各自许可 |
| HaMeR, WiLoR | 手部重建 | 各自许可 |
| MANO | 手部参数化模型 | Max Planck 许可，仅限研究用途 |
| Isaac Sim / Isaac Lab | 物理仿真 | NVIDIA 许可 |
| RSL-RL | PPO 实现 | BSD-3-Clause |
| Sharpa Wave | 灵巧手资产 | 厂商资产，仅展示用途 |
| Vega / Dexmate | 移动操作机器人资产 | 厂商资产，仅展示用途 |

## 本仓库内容许可 / Licence of this repository

- 代码（`v2d_ego/`、`tests/`）：**Apache-2.0**。
- 文档（`README.md`、`README.en.md`、`NOTICE.md`、`LICENSE.md`、`docs/` 下的文字内容）与演示媒体（`docs/media/` 下的视频与图片）：**CC-BY-4.0**。
- 引用时请注明：`V2D-Ego, Logistics Robot Team (ShangyuLei-HIT), https://github.com/ShangyuLei-HIT/v2d-ego`。

## 数据与隐私

- 演示视频中出现的操作者为项目组成员，已同意用于技术展示。
- 飞机、纸盒、杯堆叠、簸箕、锅具等操作视频分别来自项目组自拍素材与 NVIDIA 公开发布的示例数据（`video_to_data` 仓库 assets 与 video_to_data_challenge 公开集）。
- 仓库内不包含任何真实客户数据、生产环境数据或个人敏感信息。

## 免责声明

演示视频中的机器人行为均为**运动学回放或物理仿真**结果，**不是真机执行**。重建精度指标是相对重建目标的跟踪误差，不等同于相对真实世界的绝对精度。毫米级数字不构成性能承诺。
