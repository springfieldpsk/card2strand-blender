# 安全政策

[English](SECURITY.md) | 简体中文

## 支持的版本

| Card2Strand 版本 | 安全支持状态 |
| --- | --- |
| 2.7.x | 受支持，请使用最新补丁版本。 |
| 2.6.x 及更早版本 | 请先升级至最新受支持版本后再复测。 |

## 报告安全漏洞

当仓库开启私密报告功能时，请通过 [GitHub Security Advisories](https://github.com/springfieldpsk/card2strand-blender/security/advisories/new)
私下向维护者 **prsk** 报告漏洞。适用范围包括意外的文件写入、对工程或缓存路径的不安全处理、
数据丢失，以及由特制输入触发的崩溃。

如果私密报告渠道不可用，请提交一个简短、不含敏感信息的 [GitHub Issue](https://github.com/springfieldpsk/card2strand-blender/issues/new/choose)，
请求维护者提供私密沟通渠道。请勿在公开 Issue 中包含利用细节、敏感路径、工程文件或触发载荷。
常规可复现的普通缺陷请直接使用缺陷报告表单提交。

提交私密报告时，请包含受影响的 Card2Strand 与 Blender 版本、操作系统、安装方式、复现步骤、
实际影响及任何临时规避方法。请说明被读取或写入的文件，以及在 `--disable-autoexec` 参数下问题是否仍然存在。
请优先提供可再分发的最小程序化样例，并在修复准备期间与维护者协调披露时间。

## 执行方式与文件访问

Card2Strand 完全离线运行，不发起网络请求，也不收集任何遥测数据。生成、审计与导出均在本地完成。
生成的 Next Gen 动态发丝使用原生几何节点播放，使用原生 Cycles 着色器渲染；
场景在停用插件且禁用自动脚本执行（`--disable-autoexec`）后仍可正常播放，无需任何 Python 帧回调。

[扩展清单](card2strand/blender_manifest.toml)声明了 Alembic 导出与可选回读验证所需的文件访问权限。
导出功能可能会创建父目录并写入所选目标路径。**导出前请仔细核对输出路径**，打开他人工程时尤其如此。
回读验证会将刚写入的缓存归档临时导入 Blender。

打开不受信任的场景时，请保持禁用自动脚本执行。此设置无法校验其他插件、
关联资源或导入文件的内容。排查报告时，请使用工程副本和全新的导出目标路径。
