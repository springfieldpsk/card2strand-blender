# Security policy

English | [简体中文](SECURITY.zh-CN.md)

## Supported versions

| Card2Strand version | Security support |
| --- | --- |
| 2.7.x | Supported. Use the latest patch release. |
| 2.6.x and earlier | Upgrade to the latest supported release before retesting. |

## Report a vulnerability

Use [GitHub Security Advisories](https://github.com/springfieldpsk/card2strand-blender/security/advisories/new) to report privately to **prsk** when private reporting is available. This includes unexpected file writes, unsafe handling of project or cache paths, data loss and crashes triggered by crafted input.

If private reporting is unavailable, open a [GitHub issue](https://github.com/springfieldpsk/card2strand-blender/issues/new/choose) with a brief, non-sensitive description and ask the maintainer for a private channel. Keep exploit details, sensitive paths, project files and triggering payloads out of public issues. Ordinary reproducible bugs can use the bug report form directly.

For a private report, include the affected Card2Strand and Blender versions, operating system, installation method, steps to reproduce, observed impact and any workaround. Describe the files read or written and whether the issue persists with `--disable-autoexec`. Prefer a minimal procedural example that you can redistribute. Coordinate disclosure with the maintainer while a fix is prepared.

## Execution and file access

Card2Strand works offline. It makes no network calls and collects no telemetry. Generation, audits and export run locally. Generated Next Gen hair uses native Geometry Nodes for playback and native Cycles shaders for rendering. The scene can play with the add-on disabled and automatic script execution disabled (`--disable-autoexec`). No Python frame handler is required.

The [extension manifest](card2strand/blender_manifest.toml) declares file access for Alembic export and optional verification. Export can create parent directories and write to the selected destination. **Check the output path before export**, particularly when opening someone else's project. Verification temporarily imports the written archive into Blender.

Keep automatic execution disabled for untrusted scenes. This setting does not validate other add-ons, linked resources or the contents of imported files. Use a copy of the project and a fresh export destination when investigating a report.
