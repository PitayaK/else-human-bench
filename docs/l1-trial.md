# else human bench · L1 本地试用

L1 从这台电脑上已有的 AI 客户端日志或导出中，整理出本人的会话和发言，去掉机器派单与重复副本。全程在本机运行，无需模型、API key、账户登录或联网。

## 运行

解压 ZIP，在解压目录打开终端。使用 Python 3.10 或以上版本。

**macOS / Linux**

```sh
python3 --version
python3 else-human-bench-l1.pyz
```

**Windows PowerShell（已安装 Python 启动器）**

```powershell
py -3 --version
py -3 .\else-human-bench-l1.pyz
```

输出默认在当前目录的 `outputs/l1/`。第一次先打开 `source_coverage.md`，看到了哪些客户端、多少场会话，以及哪些来源只留下索引或缺少时间。标准会话在 `canonical_sessions.jsonl`，核验结果在 `validation.json`。试用包只运行 L1。

也可以让能执行本机命令的 Agent 代跑。让它在解压目录运行上面的命令即可。若 Agent 运行在云端或隔离目录，在本人电脑的终端运行通常更直接。

## 扫描范围

默认扫描当前用户可读取的本地记录，起点为上海时间 2026 年 1 月 1 日。通过 `--source "目录或导出文件"` 增加自定义来源，通过 `--output "个人结果目录"` 选择专用空目录。其他选项见 `--help`。仅在云端保存的内容，需先由本人导出到本机才能纳入。

Python 3.14 自带 zstd 解码；较早版本可以使用系统已有的 `zstd`。部分网页缓存可使用本机已有的 Node.js 解码 Brotli。不同操作系统和客户端版本的日志覆盖以本次输出为准。随包提供默认时区的 IANA 时区数据（Asia/Shanghai，2026e）。

## 反馈

反馈试用结果时，提供操作系统、Python 版本、预期和实际识别的客户端以及会话数即可。生成的标准会话与工具回执含个人对话原文，请留在本机。
