# IDE 和云端编程 Agent 日志覆盖核对

核对日期为 2026-11-25。CLI、Qoder IDE 和办公客户端的适配状态见对应条目。表内区分产品界面、底层 Agent 和日志版本。同一个编辑器可以运行多个 Agent；只有相应的历史数据实际落到本机，并且数据结构、角色和时间能被识别，才有进入报告的依据。

## 主流编辑器

| 产品及入口 | 厂商证据 | 本版能读到什么 |
|---|---|---|
| GitHub Copilot Chat，VS Code | VS Code 支持导出 JSON。其源码同时识别旧版 JSON 及新版 JSONL，后者需要按顺序回放初始状态和修改操作；启用会话索引时还有独立的本地 SQLite 数据。[官方历史及导出说明](https://code.visualstudio.com/docs/agents/run/sessions/session-history) · [2026-10-14 版存储源码](https://github.com/microsoft/vscode/blob/56fbe952be272d6339245835320ee4e794967d5a/src/vs/workbench/contrib/chat/common/model/chatSessionStore.ts) | **部分支持。** 已用合成样本验证旧 `chatSessions/*.json` 里的 `sessionId + requests[]` 和旧 `interactive.sessions` 键，可读人类正文、部分回复及已有时间。现代 VS Code JSONL 被原生读取器登记为不支持并跳过，也没有 Copilot Chronicle 专用读取器。独立 Copilot CLI 的事件流已由另一原生适配器读取。旧 JSON 离开预期目录后不能仅靠 `--source` 恢复。工具和用量字段未经此读取器核实。 |
| Cursor IDE，本地 Agent | Cursor 支持团队在 2026-11 的 3.29 讨论中确认，本地历史正文位于项目的 `agent-transcripts` JSONL；聊天列表另有数据库索引。另有本地聊天 Markdown 导出功能。[Cursor 支持答复](https://forum.cursor.com/t/all-chat-threads-and-historical-data-lost-after-3-29-15-update/177907) · [原生 JSONL 消息示例及团队答复](https://forum.cursor.com/t/afteragentthought-hook-cutting-off-start-of-message/161788) · [导出说明](https://forum.cursor.com/t/dump-to-md-file-menu-entry-gone/156366) | **原生缺口。** 仓库没有 Cursor 逐条事件或专用数据库读取器。通用读取器暂不支持外层 `role`、内层 `message.content` 的 Cursor JSONL。Markdown 只在具体角色标题等字段匹配通用规则时有机会恢复，导出兼容性待真实样本验证。 |
| Windsurf / Devin Desktop，本地 Agent | Cognition 于 2026-06-02 将 Windsurf 更名为 Devin Desktop，推出本地 Devin Local 接替 Cascade，同时支持通过 ACP 运行 Claude Agent、Codex 和 OpenCode。[更名与架构公告](https://devin.ai/blog/windsurf-is-now-devin-desktop) | **宿主原生缺口。** 没有 Cascade 或 Devin Local 专用读取器。只有底层 Claude Code、Codex 或 OpenCode 留下兼容日志的会话，才能按其来源计入。 |
| Google Gemini Code Assist，VS Code / JetBrains | 官方说明 VS Code Agent 模式使用 Gemini CLI；IDE 普通聊天和历史另有产品入口。个人版及 Google AI Pro/Ultra 自 2026-06-18 停止通过原消费者授权提供服务，Standard/Enterprise 自 10 月 9 日停止新购，已有订阅按官方时间表过渡。[Agent 模式](https://docs.cloud.google.com/gemini/docs/codeassist/use-agentic-chat-pair-programmer) · [IDE 历史](https://docs.cloud.google.com/gemini/docs/codeassist/chat-gemini) · [个人版公告](https://developers.google.com/gemini-code-assist/docs/deprecations/code-assist-individuals) · [企业订阅公告](https://docs.cloud.google.com/gemini/docs/codeassist/sunset) | **CLI 格式有条件支持，IDE 原生未验收。** 若 VS Code 的底层执行留下可辨认的 Gemini CLI 会话，可进入现有解析器。JetBrains、历史聊天列表及普通 IDE 聊天均缺独立验收。Gemini 桌面应用属于另一个来源。 |
| JetBrains AI Assistant / Junie | AI Assistant 分项目保存聊天；JetBrains 针对 2026.1 部分版本说明了从 IDE 配置目录的 workspace XML 导出 Markdown 的办法。Junie 旧任务还可以迁入 AI Chat 或 CLI，迁移产生的副本需去重。[AI Assistant 支持文章](https://youtrack.jetbrains.com/projects/JUNIE/articles/SUPPORT-A-4167/Export-AI-Assistant-chat-history-to-Markdown) · [Junie 官方插件记录](https://plugins.jetbrains.com/plugin/26104-junie-the-ai-coding-agent-by-jetbrains) | **原生缺口。** 没有 JetBrains workspace XML 或 Junie 任务解析器。IDE 导出需要单独验证角色、时间、步骤和用量。其他 Agent 留下的日志按其自身格式处理。 |

## 其他编辑器与插件

| 产品 | 已知历史载体及本项目状态 |
|---|---|
| Cline VS Code | 官方说明每个 task 自动保存在本机，带对话、执行记录和用量。现有代码未将同一 task 的 UI、人类输入、模型消息和工具回执组合成统一会话。仅看 role 数组无法保证人类轮次或费用正确。[Cline 官方任务说明](https://docs.cline.bot/core-workflows/task-management) |
| Roo Code 历史版本 | 原扩展、云产品和 Router 于 2026-05-15 结束服务；已留存的旧记录仍可独立审计。上游列出 `api_conversation_history.json`、`ui_messages.json` 等文件。本项目没有相应的任务级合并器。[官方终止说明](https://github.com/RooCodeInc/Roo-Code-Docs/blob/main/docs/sunset.md) · [原生文件名](https://github.com/RooCodeInc/Roo-Code/blob/main/src/shared/globalFileNames.ts) |
| Kilo Code | 2026-04-02 正式发布的新版 VS Code 扩展基于 OpenCode server；官方故障指南列出保存会话的 `kilo.db`。本项目按表结构探测 OpenCode 库，原生 Kilo DB 与旧扩展任务需要各自的导入验证。[新版公告](https://blog.kilo.ai/p/new-kilo-for-vs-code-is-live) · [本地数据库](https://kilo.ai/docs/getting-started/troubleshooting/troubleshooting-extension) |
| Continue IDE | 上游按会话 ID 写 JSON，正文放在 `history`，可另带 usage，sessions 列表保存索引。通用读取器暂不支持这种会话结构。[会话存储源码](https://github.com/continuedev/continue/blob/ae32a1b865002c5438fa5e08d0141f33a7c3b034/core/util/history.ts) · [路径源码](https://github.com/continuedev/continue/blob/main/core/util/paths.ts) |
| Google Antigravity IDE / 独立 App | Google 于 2026-05-19 发布独立 App 2.0，并保留独立 IDE 形态；App/CLI 的官方 hook 文档给出每个会话的 `brain/<conversationId>/.system_generated/logs/transcript.jsonl` 路径。现有 Gemini CLI 解析仅识别它自己的协议。Antigravity 各端的正文、工具与多代理记录仍需验证。[产品形态](https://antigravity.google/blog/introducing-google-antigravity-2-0) · [官方日志路径](https://antigravity.google/docs/hooks) |
| TRAE CN IDE / SOLO | 2026-03-26 的官方版本记录确认两种入口均可导出历史对话。当前缺少对应原生或官方导出样本的验收；诊断日志和 SessionID 本身不能证明可恢复会话正文。[发布记录](https://docs.trae.cn/ide_changelog) · [诊断文件说明](https://docs.trae.cn/ide_get-logs-or-session-id) |
| Kiro IDE / Amazon Q Developer IDE | Kiro IDE 提供 Markdown 对话导出；Amazon Q IDE 支持 Markdown、HTML。现有通用 Markdown 读取器要求角色标题符合约定；官方导出均未实机验收，HTML 没有通用对话读取器。[Kiro IDE](https://kiro.dev/docs/ide/chat/) · [Amazon Q IDE](https://docs.aws.amazon.com/amazonq/latest/qdeveloper-ug/ide-chat-conversation.html) |
| Zed Agent / 外部 ACP Agent | Zed 保存线程历史，并可导入外部 Agent 的线程；历史恢复与 token 展示能力随外部集成变化。Zed 原生线程存储没有专用读取器；外部原始日志只有在实际存在时才按其协议读取。[Agent Panel](https://zed.dev/docs/ai/agent-panel) · [导入外部线程](https://zed.dev/docs/ai/external-agents) |
| 通义灵码 / Qoder CN | 阿里云公告说明原灵码自 2026-09-15 停止新购，升级 Qoder CN 后原账号的会话历史可保留。已按 Qoder 官方 `transcript` 协议接入 IDE 的人类消息、回复、工具调用和结果，并通过构造样本；缺少原生用量证据时金额留空。历史灵码数据及 Qoder CLI 须按各自格式验证。[Qoder 官方协议](https://docs.qoder.com/extensions/hooks) · [读取器](../parsers/qoder.py)[阿里云迁移公告](https://help.aliyun.com/zh/lingma/notice-of-discontinuation-of-new-purchases-and-service-support-for-yuanling-code) |
| 腾讯 CodeBuddy IDE / 百度 Comate | CodeBuddy IDE 官方指南允许将历史对话导出备份至本地；Comate 官方指南确认历史面板。这两种入口的角色、时间及原生用量仍待独立验证。[CodeBuddy 历史](https://cloud.tencent.com/document/product/1749/123665) · [Comate Agent](https://comate.baidu.com/docs/IDE%E5%8A%9F%E8%83%BD/%E6%99%BA%E8%83%BD%E4%BD%93/%E6%A6%82%E8%A7%88/) |

## 云端会话

| 产品 | 服务端及本机之间的边界 |
|---|---|
| GitHub Copilot cloud agent | GitHub 提供远程会话日志及进度视图；PR、提交或本地仓库克隆只能证明代码活动。现有程序不会自动取得账户内全部会话，也未验证云端恢复到终端后的日志兼容性。[会话管理](https://docs.github.com/en/copilot/how-tos/copilot-on-github/use-copilot-agents/manage-and-track-agents) |
| Claude Code on the web | 官方 `--teleport` 可将选中的云会话带回本地终端，本机随后拥有独立副本。能观察到、且满足 Claude Code 格式的本地记录可经既有解析器进入，纯云端会话无账户级采集器。[官方云端与本地衔接说明](https://code.claude.com/docs/en/claude-code-on-the-web) |
| Cursor Cloud Agents | 官方服务可取得用户有权查看的 run 及 transcript；本项目没有此账户连接器。本地 Cursor Agent 导出入口与云端 transcript 权限分别核查。[Cursor 云端能力](https://cursor.com/docs/cloud-agent/capabilities) |
| Devin Cloud | CLI 可以创建、查看和引导云会话。程序未接入 Devin 账号；本机若仅有 PR、会话 URL 或状态，无法据此重建用户发言或模型回执。[Devin Cloud](https://docs.devin.ai/cli/cloud) |

## 复核方法与验收优先级

通过当前 [默认发现和导入入口](../parsers/registry.py)，在隔离的临时主目录同时放入 5 份合成记录，并显式指定下载目录里的 JSON 为额外来源。只有第 1 项产出可归属、带时间的人类会话。

| 合成输入 | 实际结果 |
|---|---|
| VS Code 原生 `chatSessions/old.json`，含 `sessionId` 与一条带时间的 `requests[]` | 1 个会话、1 轮；人类正文和回复可读 |
| 同位置 `new.jsonl`，含 `kind: 0` 的日志初始状态 | 0 个会话，读取器登记 1 个不支持的文件 |
| Cursor 本地 transcript 的外层 `role` 与内层 `message.content[]` 结构；另附 Continue `history[].message` | 两个来源分别为 0；Cursor 嵌套正文没有单独角色字段，Continue 的顶层 history 没有匹配读取器 |
| 将第 1 项 JSON 另存为 `Downloads/export.json`，再传入 `--source` | 0 个会话；此路径未调用 VS Code 原生 JSON 读取器 |

另外核对了 [VS Code 专用读取代码](../parsers/desktop_sources.py)、[通用 JSON / JSONL / Markdown 规则](../parsers/_exports.py) 以及 [SQLite 表匹配](../parsers/_discovery.py)。这些结果只证明表中的结构。验证新适配器时，应优先取 Cursor 当前原生 transcript 和 VS Code JSONL 操作日志，分别核对角色、时间、完整轮次与宿主/底层 Agent 副本。随后对 Devin Local、JetBrains XML 及 Cline 的多文件任务做独立验证。每项都需要真实脱敏样本及可复算的结果，才能升级相应的会话、工具或金额覆盖结论。
