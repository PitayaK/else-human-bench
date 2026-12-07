# else human bench · 本地试用

解压后，在解压目录打开终端，运行下面的一条命令。需要 Python 3.10 或以上；建议使用 Python 3.14，以便直接读取压缩的 Codex 日志。

**macOS / Linux**

```sh
python3 else-human-bench.pyz
```

**Windows PowerShell**

```powershell
py -3 .\else-human-bench.pyz
```

也可以请能执行本机命令的 Agent 在解压目录代跑。程序默认从上海时间 2026 年 1 月 1 日起，扫描当前用户可读取的本地会话，完成 L1 清洗与 M1–M5 统计。无需 LLM、API key 或登录。

## 看结果

打开 **`outputs/local/card_summary.json`**。里面依次是使用规模、指令与执行、项目与文件、并行工作、积累与复用。「指令与执行」的平均步数只针对记录完整的运行，包含确认零步的运行。可一起查看完整运行覆盖了多少真人输入。材料再次使用按确认件数统计。把这份摘要发给邀请你试用的人即可。如果某个常用客户端没出现，可一并提供 `outputs/local/source_coverage.md`、操作系统和 Python 版本。

更细的数值、可判样本数和未观测部分在 `raw_telemetry.json`。标准会话和工具证据库含有个人对话、文件路径和工具回执，请留在本机。

## 运行选项

- 完全离线运行，可在命令末尾加 `--offline`。默认只向四家模型厂商的固定公开网址核对 API 价目；本地日志留在本机。金额按使用当时的原厂标准 API 公开价估算，摘要同时列出可定价的 token 比例。
- 自定义日志目录或已有导出可用 `--source "路径"`，可重复指定。程序将结果写入当前目录下的 `outputs/local/`，也可用 `--output "个人结果目录"` 指定一个空目录。
- 可用 `python3 --version`（Windows 用 `py -3 --version`）检查版本。在 Python 3.10–3.13 上读取 Codex 的 zstd 压缩日志还需要本机已有的 `zstd` 命令。以本次来源覆盖报告为准。
