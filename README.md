# Card2Strand Hair Generator 2.0

把带 UV 的头发面片生成为 Blender 原生毛发曲线（`CURVES`），发片弯曲时整束发丝随之运动。默认使用 **Next Gen**，也保留 1.x 的 **Classic** 静态生成器。插件只用 Blender 自带的 Python、NumPy 和 mathutils，不需要联网、外部角色工程或独立解算器。

## 安装与试用

本版在 Windows 的 **Blender 5.3.1 / Cycles** 实测。扩展清单沿用 4.2 最低版本，旧版 Blender 尚未逐版验证。

1. 在 Blender 的 **编辑 → 偏好设置 → 获取扩展** 右上角菜单中选择 **从磁盘安装**（Install from Disk），选择 `card2strand-2.0.0-ext.zip` 并启用。用旧式插件目录时，改用 `card2strand-2.0.0-legacy.zip`。两种包只需安装一种。
2. 打开随发行版单独提供的 `card2strand-demo.blend`，播放第 1–49 帧。九张发片通过形态键驱动 5,000 根曲线。按 F12 查看 Cycles 材质。示例已内嵌颜色贴图，可以在禁用自动脚本的环境中播放。
3. 回到第 1 帧，在 3D 视图按 **N → Card2Strand**。切换到物体模式，调整「每束发丝数」「发束弯曲」「束内散开」，点击 **生成并绑定**。点击 **成品 5 万** 只会改密度和采样数，再点一次 **生成并绑定** 才会更新曲线。
4. 也可以直接打开 `card2strand-preview.png` 看静帧，或播放 `card2strand-motion.mp4` 看 48 帧渲染。演示文件与预览独立于安装 ZIP，源码用户可以运行下方示例构建命令生成工程与静帧。

## 在自己的发片上使用

| 步骤 | 操作 |
| --- | --- |
| 准备 | 在静息姿态选中仅包含发片的 Mesh。默认按 1 Blender 单位等于 1 米处理，Z 向上，脸朝 −Y。可把一个空物体放在头骨中心，指定为「头部中心参照」，帮助区分内外壳和前后区域。 |
| 发流 | 在输入网格中指定「发片网格」，留空会使用当前活动网格。默认逐 UV 岛自动选横向坐标。发流横穿发片时可手动指定固定 U 或固定 V。方向倒置时勾选「交换发根与发梢」。 |
| 自定义发流 | 选择「浮点属性」，填写网格上逐顶点的 Float 属性名。属性值应沿宽度变化、沿发流大致不变。该模式允许没有 UV，颜色使用备用颜色。 |
| 识别 | 点击「分析发片」。检查岛数、外壳数和被剔除的内壳。单面网格被误配时可关闭去重。小发束丢失时调低「最短发束」或「最少三角面数」。 |
| 预览 | 先使用「预览 5 千」和 28 控制点。按需在「颜色与材质」指定单张漫反射图集。多材质发片请先合并图集或分批生成。勾选「隐藏源发片」可单独查看发丝，保留网格作为驱动。 |
| 绑定 | 点击「生成并绑定」。修改器 **Hair • Surface Follow** 的 **Hair Cards** 输入指向原网格。拖动时间轴或修改发片形态键，再点「检查动态绑定」检查当前帧。 |
| 调整 | 在静息帧调整参数再生成。「替换旧结果」仅允许替换本插件 2.x 标记的同名本地曲线，成功后才移除旧结果。保留手工编辑或 1.x 结果时请改用新名字。只改材质可点击「创建或更新毛发材质」。 |
| 导出 | 在「导出 Alembic」中指定 .abc 路径和帧范围。勾选回读检查会比较首帧、中间帧和尾帧的曲线数、点数、半径属性及局部点坐标。请保留源 .blend 以便继续调参。 |

### Next Gen 如何生成

- **表面追踪**。按面积采样三角形，沿连通的横向等值线双向追踪。按弧长在每个三角形内部重采样，用原评估网格的三个顶点及两个混合系数记录锚点。支持稀疏四边形、UV 接缝和旋转图集。
- **空间分束**。按真实三维轨迹分组，平行输运标架控制扫弯、椭圆散射、发梢聚拢、长短错落、飞丝和后发填充。默认每束目标 86 根。「刘海分层」按头部中心附近的发梢位置筛选，拆成底层、凸束和散丝。可调整半宽、前向距离和高度范围。
- **动态绑定**。从几何节点实测法线、横向和切线方向，把空间偏移投影回 `lift / drift / ext`。前 3 点的体积偏移为零，最终平滑跳过发根。生成后检查评估态并对异常曲线减弱偏移。播放与渲染只使用原生节点，无逐帧 Python 回调。
- **着色**。逐点线性颜色、Chiang 毛发、细反射瓣、逆光透射和相机可见的 Kajiya-Kay 窗光。将「窗光强度」调至 0 可关闭窗光。静态着色器参数通过更新材质生效，发丝颜色、粗细和分束变动需要重新生成。

### 输入与限制

绑定基于**当前评估态的顶点序号**。骨骼、形态键和保持拓扑的缓存可用。请保持细分修改器的视图和渲染级别一致。更换网格、重排点面、改变细分级别以后需要回静息姿态重建。检查绑定会验证拓扑指纹、发根锚点误差、最短段长及大于 90° 的反折。该检查只覆盖当前帧。

Next Gen 适用于开放条带。封闭环路、缺少稳定横向坐标的整块发帽，以及自交严重的 UV 需要预处理。角色专属的发冠、编发、眉眼遮罩、碰撞修形和动力学解算不随本插件提供。动画运动来自源发片。需要无 UV 的静态生成、头皮吸附或初始碰撞体推离时使用 Classic。

## Classic 模式

切换到 **Classic / 经典静态** 后，默认生成 18,000 × 16 点。使用主轴或头皮距离提取引导线，通过 Bishop 标架与 Halton 椭圆截面散射生成体积，提供卷曲、子束聚拢、飞丝、头皮吸附和头部碰撞体推离。可将静态结果交给下游修改器再导出。

## 曲线数据

| 属性 | 域 | 用途 |
| --- | --- | --- |
| `position`, `radius` | POINT | 控制点与半径。动态模式中的原始坐标为绑定帧快照 |
| `curve_id`, `card_id`, `is_flyaway` | CURVE | 稳定编号、来源岛和散丝标记 |
| `hair_uv`, `hair_color` | POINT | 有 UV 时的纹理坐标与有采色时的线性 RGBA |
| `edge_a`, `edge_b`, `face_c`, `edge_t`, `face_t` | POINT | 动态模式的原网格索引和插值系数 |
| `lift`, `drift`, `ext` | POINT | 法线、横向和切线偏移 |
| `bundle_id`, `fringe_layer` | CURVE | 二级束编号与刘海层，非刘海为 −1 |
| `fuzz`, `hair_tone` | POINT | 散丝柔影权重，以及使用备用颜色时的明暗倍率 |

## 构建与测试

从仓库根目录执行，发行文件位于 `dist/`。将命令中的 `blender` 换成本机可执行文件即可。示例脚本会清空当前场景，只在单独的后台进程运行。

```sh
python scripts/build_extension.py
python scripts/build_extension.py --legacy
blender -b --factory-startup --command extension validate dist/card2strand-2.0.0-ext.zip
python -m unittest discover -s tests -p "test_core_*.py"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_blender_live.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_blender_integration.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P scripts/build_demo.py
```

## License

MIT — see [LICENSE](LICENSE).
