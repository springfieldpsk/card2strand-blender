# 贡献指南

[English](CONTRIBUTING.md) | 简体中文

欢迎美术、技术美术和开发者参与贡献。一个能够暴露发根错位问题的小型程序化场景，
有时与一份补丁同样有价值。我们聚焦于将发片网格转换为 Blender 原生立体毛发、
在动画播放期间保持动态随动绑定、在 Cycles 中完成着色，以及交换求值后的曲线数据。

工作流程相关问题可先查阅[使用指南](docs/USER_GUIDE.zh-CN.md)，
数据格式说明请参阅[架构与曲线数据](docs/ARCHITECTURE.zh-CN.md)。
提交错误报告或改进建议前，请先搜索[现有 Issue](https://github.com/springfieldpsk/card2strand-blender/issues)。
安全漏洞请遵循[安全政策](SECURITY.zh-CN.md)。

## 四项工程不变量

1. **零角色硬编码。** 仅使用几何特征、实测尺度、材质槽和显式用户输入。
   避免针对角色、骨骼、文件或材质名称编写分支。请用程序化合成发片复现边界情况，
   并包含一组本应保持不变的对照用例。
2. **零额外依赖。** 仅使用 Python 标准库及 Blender 自带的 NumPy 与 Blender API，
   保持生成流程完全离线。独立 Python 解释器只需安装 NumPy 即可运行核心测试。
3. **零运行时 Python 帧回调。** 通过 Python 构建输出结果，并将播放随动与着色
   保存为原生几何节点与 Cycles 节点图。生成的场景必须在停用插件并以
   `--disable-autoexec` 重新打开后依然正常运作。
4. **确定性且向后兼容的默认值。** 尊重随机种子、稳定排序、既有属性标识符与已保存属性。
   新增选项时需测试未改变的默认路径。如有刻意变更，请记录差异以及复现旧结果的方法。

## 准备开发环境

Fork [本仓库](https://github.com/springfieldpsk/card2strand-blender)，创建特性分支并在仓库根目录运行命令。
核心开发需要带 NumPy 的 Python 环境；集成测试需要支持 Alembic 的 Blender 构建版本。
扩展清单声明最低版本为 Blender 4.2；v2.7.0 参考测试使用 Blender 5.3.1。

### 运行检查

验证脚本支持快速核心检查与完整检查两种模式，两者均会在 `dist/` 目录构建安装包。
完整模式还会校验扩展包并测试隔离安装。请将 `/path/to/blender` 替换为本机 Blender 可执行文件路径。

```sh
python -B scripts/ci_verify.py --core-only --strict-qa
python -B scripts/ci_verify.py --blender /path/to/blender --strict-qa
```

也可直接通过 `unittest` 发现并运行全部核心测试，或按文件名筛选。
每套 Blender 测试均须在独立的后台进程中启动；测试会重置场景数据，请勿与生产场景混用。

```sh
python -B -m unittest discover -s tests -p "test_core_*.py"
python -B -m unittest discover -s tests -p "test_core_archetypes.py" -v
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_blender_live.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_blender_archetypes.py
```

[验证与性能基准](docs/VERIFICATION.zh-CN.md)列出了全部八套 Blender 集成测试及测量说明。
涉及绑定或导出的改动，请额外检查运动姿态以及停用插件后重新打开的已保存场景。

### 构建与校验

```sh
python -B scripts/build_extension.py
python -B scripts/build_extension.py --legacy
blender -b --factory-startup --command extension validate dist/card2strand-2.7.0-ext.zip
```

校验其他版本时，请使用[扩展清单](card2strand/blender_manifest.toml)中的对应版本号。
手动测试时请仅安装一种安装包变体。

## 代码归属位置

| 路径 | 职责 |
| --- | --- |
| `card2strand/core/` | 严格保持无 `bpy` 依赖。在此实现数组算法，并在 Blender 之外用 `unittest` 测试。 |
| `card2strand/blender_ops/` | 提取求值几何、构建数据块与节点图、管理场景状态以及执行文件 I/O。即便出错也要恢复临时状态。 |
| `card2strand/operators.py` | 协调操作流程、校验输入并报告可执行的错误信息。 |
| `card2strand/properties.py`, `ui.py`, `translations.py` | 保持属性标识符、单位、界面可见性与翻译标签一致。 |
| `tests/` | 几何回归测试放在 `test_core_*.py`，Blender 行为测试放在 `test_blender_*.py`。测试夹具须在代码中构造。 |

请遵循 [.editorconfig](.editorconfig)。保持改动聚焦，勿提交构建产物、个人本机路径、第三方模型或生产贴图。

## 提交 Pull Request 前

- [ ] 说明问题并关联相关 Issue，描述改动对现有场景的预期影响。
- [ ] 包含最小回归测试，并汇报执行的命令、软件版本及结果，注明未能运行的检查。
- [ ] 视觉改动请对比相同视角、种子、密度与姿态；性能改动请区分冷启动耗时与重复运行耗时。
- [ ] 对照四项工程不变量自查，更新受影响的文档，并运行 `git diff --check`。
- [ ] 确认你拥有权利共享所有提交内容与附件。

所有贡献均依项目许可证 [GNU GPL version 3 or later](LICENSE)（英文原文，`GPL-3.0-or-later`）授权。
维护者为 **prsk**。
