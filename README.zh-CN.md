# Card2Strand Hair Generator

*将游戏和二次元角色的发片网格转换为可实时随动的 Blender 原生立体毛发曲线（`CURVES`）。无需安装第三方依赖，运行时无需 Python 回调。*

[English](README.md) | 简体中文

[![CI](https://github.com/springfieldpsk/card2strand-blender/actions/workflows/ci.yml/badge.svg)](https://github.com/springfieldpsk/card2strand-blender/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/springfieldpsk/card2strand-blender)](https://github.com/springfieldpsk/card2strand-blender/releases/latest)
![Blender](https://img.shields.io/badge/Blender-4.2%2B%20%7C%205.3%20Verified-E87D0D)
[![License](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
![Dependencies](https://img.shields.io/badge/Dependencies-None%20(Stdlib%20%2B%20NumPy)-brightgreen)

**[下载 v2.7.0](https://github.com/springfieldpsk/card2strand-blender/releases/tag/v2.7.0)**
· [使用指南](docs/USER_GUIDE.zh-CN.md)
· [性能实测](docs/VERIFICATION.zh-CN.md)
· [本版更新](CHANGELOG.zh-CN.md#270)

保留角色现有的绑定和动画。默认的 **Next Gen 动态** 模式沿每张发片追踪发流，
在路径周围生成有厚度的发束，再将发丝绑定到原网格。
像往常一样为发片制作动画，即可在 Cycles 中渲染发丝，或导出 Alembic 动画缓存。

## 为什么选择 Card2Strand？

- **原生几何节点实时绑定。** 发丝随骨骼、形态键和拓扑不变的缓存一起运动。
  实测发根误差 **≤ 0.0002 mm**，达到亚微米精度。即使停用插件并通过 `--disable-autoexec`
  禁用脚本自动执行，已保存的发丝仍可随发片运动。
- **适配多种制作管线和发型。** 根据几何形状和 UV 识别发片，无需针对角色编写规则。
  支持双面厚壳发片、旋转 UV 图集、多材质槽，以及经过镜像或缩放的绑定模型。
  已测试高马尾、低马尾、双马尾、半扎发的分层披发、分段式及腰长辫、
  短刺发与呆毛、紧密螺旋卷、跨顶发带辫、双侧辫和无刘海发型。
- **绑定时贴合肩部，播放时逐帧避让。** 发束沿肩部曲面的三维法线绕行，
  再复查耳廓附近的残余穿插，沿颅骨曲面逐点抬升发冠。
  主发可启用纯几何节点逐帧碰撞，单独控制视口开关，
  还可跨帧检查绑定和穿插。
- **Cycles 丝质毛发与自动发色校准。** Chiang 模型的 Principled Hair BSDF
  结合双层高光和仅相机可见的 Kajiya–Kay 窗光。
  按材质槽采样漫反射贴图，保留局部色差，并对深色和高饱和度发色做保护。
- **向量化生成与 Alembic 回读验证。** NumPy 批量提取网格、分类发片并预筛碰撞候选。
  程序化样例生成 5 千根预览发丝约需 **0.34–0.39 秒**，
  实际角色生成 5 万根、每根 28 个控制点约需 **7–9 秒**。
  测试中的 Alembic 动画缓存自动回读后，控制点坐标误差为 **0.0 m**。
- **经典静态模式。** 保留 v1.x 的椭圆截面体积散射算法，
  无 UV 发片也能生成发丝，并可将发根吸附到头皮。

## 三步上手

1. **任选一种安装包。** 从[发行页](https://github.com/springfieldpsk/card2strand-blender/releases)
   下载 `card2strand-2.7.0-ext.zip`。在 **编辑 → 偏好设置 → 获取扩展 → 从磁盘安装**
   中选择该 ZIP 并启用 Card2Strand。使用旧式插件安装方式时，
   请在 **偏好设置 → 插件** 中安装 `card2strand-2.7.0-legacy.zip`。
2. **选中发片。** 回到静息姿态，在物体模式下选中仅包含发片的网格。
   默认 +Z 向上、−Y 向前，1 个 Blender 单位等于 1 米。
   建议使用带 UV 的开放条带状发片，也可按下文说明指定浮点属性。
   在 **3D 视图 → N 侧栏 → Card2Strand** 中保留 **Next Gen 动态** 模式。
   处理完整发型时，建议在颅骨中心放置空物体，指定为「头部中心参照」。
3. **生成预览。** 依次点击「分析发片」→「预览 5 千」→「生成并绑定」。
   拖动时间轴检查随动效果。正式渲染前回到静息姿态，点击「成品 5 万」，
   再点一次「生成并绑定」。两个预设都将每根发丝设为 28 个控制点，
   重新生成后才会更新已有曲线。

### 试用动画示例

在仓库根目录执行以下命令，单独启动 Blender 后台进程。
脚本会清空该进程的场景，并将包含全部素材的示例工程和静帧写入 `dist/`。

```sh
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P scripts/build_demo.py
```

打开 `card2strand-demo.blend`，播放第 1–49 帧。
九张发片通过形态键驱动 5,000 根发丝。按 **F12** 查看 Cycles 渲染效果，
也可直接打开 `card2strand-preview.png`。工程已内嵌贴图，可离线播放。

### 检查生成结果

- **发流方向不对？** 将「横向坐标」手动设为 U 或 V，或勾选「交换发根与发梢」。
  无 UV 时可指定逐顶点的「浮点属性」，让属性值沿发片宽度变化，
  沿发流方向保持不变。
- **检查动画。** 保留原网格作为驱动，勾选「隐藏源发片」可单独查看发丝。
  先运行「检查动态绑定」。如果已指定碰撞体，还可运行「检查穿插」。
  快速运动的镜头还需复查抽样帧之间的画面。
- **调整外观。** 留空「颜色贴图」可按材质槽分别采色。
  仅修改着色参数时，点击「创建或更新毛发材质」即可。
  更换源贴图、修改 UV、引导线或发丝几何形状后，需要重新生成。
- **导出。** 在「导出 Alembic」中指定帧范围和 `.abc` 文件。
  「导出后回读检查」会核对首帧、中间帧和尾帧。
  v2.7.0 需要分别选择主发和独立编发，导出到两个文件。

> **保持拓扑稳定。** 绑定依赖求值后的顶点序号。请保持视口和渲染的细分级别一致。
> 更换网格、重排顶点或面、修改细分级别后，需回到静息姿态重新绑定。

## 验证概览

扩展清单声明的最低版本为 **Blender 4.2**。云端 CI 已实测通过
**Blender 4.2.23 LTS**、**4.5.18 LTS** 与 **5.3.1**；角色参考渲染环境为 **Windows 上的 Blender 5.3.1 / Cycles**。

| 验证项目 | 实测结果 |
| --- | --- |
| 实际角色覆盖 | 4 条制作管线 · 5 个实际角色 |
| 自动化回归 | 116 项核心测试（CI 门禁总体 `≥88%` / 单模块 `≥85%`；实测总体 `93.6%`，最低模块 `87.3%`） · 8 套 Blender 套件（`--blender-coverage` 实测 Blender 侧行覆盖率 `82.5%`） |
| 静态质检与类型检查 | `ruff` 0 报错 · 全仓 41 文件 `mypy` 0 报错（全局开启 `disallow_untyped_defs = true`，100% 完整签名） |
| 多版本兼容 CI | `ci.yml` 三版本 `strategy.matrix` 自动验证：Blender 4.2.23 LTS · 4.5.18 LTS · 5.3.1 |
| 生成耗时 | 程序化预览 5,000 × 28 约 0.34–0.39 秒 · 实际角色 50,000 × 28 约 7–9 秒 |
| 动态绑定 | 测试姿态下发根误差 ≤ 0.0002 mm |
| Alembic 动画 | 抽样控制点坐标误差 0.0 m · 曲线数和控制点数一致 · 半径属性保留 |

另外两组 50,000 × 28 冷启动基准测试分别耗时 **8.840 秒**和 **9.755 秒**。
耗时受网格、碰撞体和硬件影响。公开 CI 使用程序化生成的网格。
外部角色测试、测量方法和适用范围见[验证与性能基准](docs/VERIFICATION.zh-CN.md)。

## 仓库结构

```text
card2strand/
├── core/           几何计算、发流追踪、梳理与颜色处理
└── blender_ops/    网格提取、几何节点、材质与导出
assets/             品牌图标与色卡资产（不打入运行期插件包）
scripts/            打包、示例构建与本地 CI 脚本
tests/              核心单元测试与 Blender 后台集成测试
docs/               使用指南、开发文档、性能基准与路线图
.github/workflows/  三版本 Blender 矩阵 CI 与标签发布工作流
```

## 构建、本地冒烟测试与云端 CI

插件运行时仅使用 Blender 自带的 Python、NumPy 和 mathutils。
在 Blender 之外运行核心测试时，需使用已安装 NumPy 的 Python 环境。
在仓库根目录运行第一条命令即可执行核心测试并打包。
如需完整验证，请将第二条命令中的占位路径换成 Blender 可执行文件的路径后运行。

```sh
python -B scripts/ci_verify.py --core-only --strict-qa
python -B scripts/ci_verify.py --blender /path/to/blender --strict-qa
```

如果只需构建扩展包和旧式插件包，依次执行以下命令，产物位于 `dist/`。

```sh
python scripts/build_extension.py
python scripts/build_extension.py --legacy
```

[GitHub Actions CI](https://github.com/springfieldpsk/card2strand-blender/actions/workflows/ci.yml)
运行核心测试、Blender 官方 `extension validate` 校验、隔离环境下的
`extension install-file` 安装冒烟测试，以及全部 8 套 Blender 集成测试。
云端构建的 `-ext.zip`、`-legacy.zip` 和 `SHA256SUMS.txt` 会作为构建产物上传。
推送 `vX.Y.Z` 标签会触发
[release.yml](https://github.com/springfieldpsk/card2strand-blender/actions/workflows/release.yml)，
自动验证构建结果并发布到 GitHub Releases。

## 路线图 · v3.0 规划

[v3.0 路线图](docs/ROADMAP.zh-CN.md)聚焦 Blender 原生工作流。
**以下功能仍在规划中，未包含在 v2.7.0 中。** 规划不含 UE5 Groom 导出。

- 将界面拆分为子面板，支持按物体保存生成配置和预设，方便在多个角色间切换。
- 在 3D 视图中直接显示绑定和碰撞诊断结果。
- 成对导出主发与编发的 Alembic 缓存，并通过 Blender 原生功能导出 USD 毛发曲线。

## 文档与社区

- [使用指南](docs/USER_GUIDE.zh-CN.md) — 准备发片、调整发型和排查绑定问题。
- [架构与曲线数据](docs/ARCHITECTURE.zh-CN.md) — 了解生成流程、节点绑定和属性域。
- [验证与性能基准](docs/VERIFICATION.zh-CN.md) — 复现测试并解读实测数据。
- [路线图](docs/ROADMAP.zh-CN.md) — 查看计划中的 Blender 工作流。
- [更新日志](CHANGELOG.zh-CN.md) — 查阅各版变更和复现旧版效果的设置。
- [贡献指南](CONTRIBUTING.zh-CN.md) — 报告问题、提出改进或运行测试。
- [安全政策](SECURITY.zh-CN.md) — 私下报告安全漏洞。

## 许可证

Copyright (c) 2026 prsk — [GPL-3.0-or-later](LICENSE)（英文原文）。
