# Card2Strand Hair Generator (Blender 4.2+ / 5.3+ Add-on)

将游戏/二次元角色的多边形头发面片（Hair Cards）一键转换为**原生 Blender `CURVES` 立体发丝**的零外部依赖插件。

本仓库封装自初代 **18k Card-to-Strand 体积发丝生成器**核心算法，剥离了 `scipy` / `trimesh` / `numba` / `PIL` 等外部依赖，全部改写为 Blender 内置 `numpy` + C++ `mathutils.bvhtree.BVHTree` / `mathutils.kdtree.KDTree`，开箱即用。

---

## 核心特性 / Features

- **双面封闭发壳自动配对与厚薄测量（Double-Shell Deduplication）**：自动按 UV 岛切分并基于量化 3D 缝合顶点聚类正反双壳，剔除内背壳防重复/倒插生发，同时实测艺术家雕刻发束厚度（`sculpted_thickness`）。
- **UV 主轴自适应 + 无 UV 回退（Auto U/V Axis & Scalp-Distance Fallback）**：同时兼容常规沿 `V` 轴与旋转 90° 沿 `U` 轴排布的刘海/鬓角 UV 岛；缺失或忽略 UV 时自动回退至头皮距离场 + PCA，配合贴颅高 Z 消歧防止贴额刘海倒置。
- **Bishop 平行传输标架 + 2D Halton 椭圆体积散射**：沿每片中心引导线构建正交标架 `(T, N, B)` 与局部宽厚包络 `w(t), h(t)`，通过同心圆低差异 Halton 序列在三维椭圆截面内散射发丝，彻底消除侧视纸片感。
- **自然造型与发根/头骨约束**：多子束发梢聚合（1–3 子束）、发根归零的 3 倍频伪旋度噪波、可控游离发（Flyaways）、发根精确吸附头皮三角面（带最大吸附距离保护，不扯断高马尾根部）以及头骨碰撞体安全推离。
- **UV 贴图逐点采色 + 一键 Chiang 丝发材质**：在施加噪波前按最近三角面重心坐标插值采样漫反射贴图，写入 `POINT` 域线性 `hair_color` 与 `hair_uv` 属性；一键生成抗 4K 闪烁的 `Principled Hair BSDF (Chiang)` 材质（`SNAP(Random, 0.025)` + 发根 AO 压暗 + 逆光透射 + 游离发柔影）。
- **静态/动态 Alembic (`.abc`) 导出（含 Blender 5.3 `AnimTimeTag` 修复）**：导出多帧动画时自动挂载临时零偏移 `SceneTime → SetPosition` 几何节点防止 Blender 5.3 静默跳过 2..N 帧，导出后自动清理并支持一键往返校验。

---

## 安装方式 / Installation

### 方式 A：Blender 4.2+ / 5.3+ Extension（推荐）

1. 运行打包脚本生成安装包：
   ```bash
   python scripts/build_extension.py
   ```
   产物位于 `dist/card2strand-1.0.0-ext.zip`。
2. 打开 Blender → **Edit > Preferences > Get Extensions** → 右上角下拉菜单 **Install from Disk...** → 选择生成的 `.zip` 文件并启用。

### 方式 B：旧版 Add-on 安装

```bash
python scripts/build_extension.py --legacy
```
通过 **Edit > Preferences > Add-ons > Install from Disk...** 安装 `dist/card2strand-1.0.0-legacy.zip`。

---

## 快速上手 / Quick Start

1. 在 3D 视图按 `N` 打开右侧边栏，切换到 **Card2Strand** 标签页。
2. 选中头发面片网格（或在 **Input Meshes** 中指定 `Hair Cards Mesh`），按需指定可选的 `Scalp Mesh`（头皮）与 `Head Collider`（头骨碰撞体）。
3. 点击 **Analyze Hair Cards** 查看识别到的 UV 岛数、内外壳剔除数及实测发束厚度。
4. 调整 **Total Strands**（默认 `18,000`）、**Points / Strand**（默认 `16`）、**Clump Strength**、**Curl Noise**、**Root Radius** 等参数，点击 **Generate Volumetric Strands**。
5. 如需交付或进入下游物理/渲染管线，展开 **Alembic Export**，一键导出 `.abc` 并校验零误差往返。

---

## 输出曲线属性说明 / Curve Attributes

| 属性名 | 域 (Domain) | 类型 (Type) | 说明 |
| --- | --- | --- | --- |
| `position` | `POINT` | `FLOAT_VECTOR` | 3D 曲线控制点（世界坐标，米制） |
| `radius` | `POINT` | `FLOAT` | 发根至发梢渐细半径（米） |
| `hair_color` | `POINT` | `FLOAT_COLOR` | 逐点采样自发片贴图的场景线性 RGBA 颜色 |
| `hair_uv` | `POINT` | `FLOAT2` | 逐点重心插值的源发片 UV 坐标 |
| `curve_id` | `CURVE` | `INT` | 确定性发丝编号（跨机渲染零闪烁） |
| `card_id` | `CURVE` | `INT` | 来源 UV 岛编号 |
| `is_flyaway` | `CURVE` | `BOOLEAN` | 游离发丝标记（材质中用于柔化阴影） |

---

## 开发与测试 / Development & Testing

- **纯 Python/NumPy 核心单元测试（无需 Blender）**：
  ```bash
  python -m unittest discover -s tests -p "test_core_*.py" -v
  ```
- **Blender 5.3 无头全链路集成测试（注册、分析、18k 生成、材质、静态/动态 Alembic 往返校验）**：
  ```bash
  blender --background --factory-startup --python-exit-code 1 -P tests/test_blender_integration.py
  ```

## License

MIT — see [LICENSE](LICENSE).
