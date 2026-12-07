# 主流 Agent 日志覆盖审计 · 2026-11-25

**当前版本尚未覆盖所有主流 Agent。** 在开发者调查使用率最高的十项里，Claude Code、Codex 和 OpenCode 有本项目实机读取其原生格式的证据。GitHub Copilot CLI 已通过独立事件流适配测试。VS Code 的旧格式可读一部分，现代 VS Code 操作日志仍有缺口。Cursor 原生会话也有明确缺口。编辑器调用另一个 Agent 时，同一条底层日志只应计一次。[终端与 CLI 的逐项证据](coverage-cli-2026-11-25.md) · [IDE 与云端的逐项证据](coverage-ide-2026-11-25.md)

## 哪些产品算入这次检查

编程 Agent 的主表取 Stack Overflow 2026 开发者调查「过去一年使用过哪些 coding agents or assistants」的前十项。该题有 12,255 名答题者，可多选。百分数表示该题受访者的选择比例，不代表全市场份额。另补查国内客户端、桌面通用 Agent 和云端建站服务。这些补充项没有套用开发者调查排名。[调查原表](https://survey.stackoverflow.co/2026/ai/data) · [JetBrains 对不同宿主和 Agent 的交叉调查](https://blog.jetbrains.com/research/2026/08/ai-coding-agent-adoption-2026/)

| 调查产品 | 受访者使用率 | 对目前代码的判定 |
|---|---:|---|
| Claude Code | 65.5% | 已用原生 JSONL 实跑。可处理子代理、分叉和消息用量重复；纯云端且本机无副本的会话在边界之外。 |
| GitHub Copilot | 58.7% | 按入口区分。Copilot CLI 原生事件流和 VS Code 旧聊天 JSON 已通过各自的协议样本测试。现代 VS Code 的 JSONL 操作序列、GitHub 云端会话仍缺完整支持。 |
| OpenAI Codex | 29.5% | 已用本地 rollout、压缩分卷与 SQLite 实跑；项目区分后台记录、导入副本和真人发起的会话。 |
| Cursor | 25.5% | IDE 原生 transcript 样本结构未通过，CLI 原生库也有缺口；导出的可见文字不能自动证明工具、模型和费用齐全。 |
| Google Antigravity | 16.0% | 官方提供会话 transcript 路径。缺少 Antigravity 各入口的原生验收；Gemini 的其他来源单列。 |
| Gemini Code Assist | 14.6% | 仅在具体入口确实写出兼容且可读的 Gemini CLI 记录时有覆盖。IDE 普通聊天及企业宿主的正文还缺独立验证。 |
| OpenCode | 13.6% | 已用嵌入其他宿主的 OpenCode 原生 SQLite 实跑。按库内记录重建会话、消息、步骤和可观测用量；其他代际和远端部署需另验。 |
| JetBrains AI | 12.8% | AI Assistant 的 workspace XML、Junie 原生任务都缺专用读取器。外部 Agent 的日志按实际协议计。 |
| Windsurf / Devin Desktop | 6.5% | 未验收 Cascade 或 Devin Local 的宿主原生记录；实际留下的 ACP 底层来源单列。 |
| Warp | 5.2% | 厂商确认本地 Agent 默认保存本机历史，也可导出 Markdown。历史版本的 SQLite 使用专用的 `agent_conversations` 表；项目没有该表的读取器，官方 Markdown 导出也缺带来源的验收样本。云端 run 另算。[本地会话说明](https://docs.warp.dev/agents/local-agents/interacting-with-agents/) · [数据库记录实例](https://github.com/warpdotdev/warp/issues/7760) · [导出命令](https://docs.warp.dev/agents/capabilities/slash-commands/) |

原生格式实跑、构造样本能读取、官方说可以导出，分别证明不同的事。即使能读到用户消息，也须单独核对时间、会话归属、工具回执、原生用量和模型身份，才能决定可算哪些指标。[解析入口](../parsers/registry.py) · [标准会话合同](canonical-session.schema.json)

**平台边界。** 实机验证范围为 macOS。CLI 当前使用 POSIX 文件锁 `fcntl`；即使某个适配器列出了 Windows 路径，也不能因此声称已在原生 Windows 端到端跑通。Linux 存储布局同样需要按客户端和版本验证。[命令入口](../else-human-bench)

## 本轮六项新增适配

六项适配在隔离目录中用协议样本和公开夹具验证。数据只有在相应客户端实际留下记录时才进入个人报告。

| 产品 | 已处理的记录 | 核验与边界 |
|---|---|---|
| GitHub Copilot CLI | 本地 `session-state/<id>/events.jsonl` 的人类输入、助手事件、工具起止及可归属的原生用量。 | 按固定版本官方协议构造样本，经正常入口验证。VS Code 现代聊天日志与 GitHub 云端 Copilot 是另外两种入口。[官方存储](https://docs.github.com/en/copilot/reference/copilot-cli-reference/cli-config-dir-reference) · [回归用例](../tests/test_copilot_qwen.py) |
| Qwen Code | 本地 ChatRecord JSONL 的 `message.parts`、消息来源、工具调用与回执、可观测的原生用量。 | 厂商写入格式的合成样本已验证，后台和代理注入单独处理。千问办公使用另一套桌面存储。[上游写入实现](https://github.com/QwenLM/qwen-code/blob/04942896f56f9c62a38762c23525620c76f72193/packages/core/src/services/chatRecordingService.ts) · [回归用例](../tests/test_copilot_qwen.py) |
| Qoder IDE | `session_meta` 头的 IDE transcript。字符串人类消息开启轮次，`tool_use_id` 关联工具回执，hook 进度和工具回显单独识别。 | 官方示例结构的合成样本已验证。该规范没有规定可用于计价的模型回执，用量保留未知。Qoder CLI 及历史灵码库需按各自格式检验。[Qoder 官方格式](https://docs.qoder.com/extensions/hooks) · [回归用例](../tests/test_workbuddy_qoder.py) |
| 豆包工作 | 独立 `DoubaoWork` 桌面应用和 `Doubao` 桌面应用内的工作模式。解析本地任务轨迹、SDK 事件以及有证据的执行结果，区分普通聊天。 | 独立客户端的公开夹具经 CLI 验证可还原人类输入及有回执的工具步骤。应用内工作模式另用构造样本验证。单有索引、关系不明或未暴露的模型耗用不能还原完整工具与 token 历史。[产品入口说明](https://www.feishu.cn/content/article/7677519271848610746) · [公开格式及夹具](https://github.com/alibaba/loongsuite-pilot/blob/3d9f44c08a2cb96d8a3878f1c6c69b24b30fb32c/tests/helpers/doubao-work-fixture.ts) · [本项目测试](../tests/test_doubao_work.py) |
| 腾讯 WorkBuddy | `~/.workbuddy` / `~/.workbuddy-ai` 的项目 JSONL。通过 `callId` 关联并行工具，按响应身份合并重复用量。有任务索引时按归属证据区分定时执行和不同账户。 | 上游公开合成日志经 CLI 验证可还原会话、工具调用和原生 token。缺少缓存拆分或实际模型证据的部分未定价。仅在云端保存的任务需另有本地副本。[腾讯任务模式](https://cloud.tencent.com/document/product/1831/138797) · [上游样本](https://github.com/alibaba/loongsuite-pilot/blob/3d9f44c08a2cb96d8a3878f1c6c69b24b30fb32c/tests/fixtures/workbuddy/multi-tool-wave.jsonl) |
| 千问办公 | 桌面 UI 库、Flash 引擎库、旧版项目转录，以及本地协作 `state.json`。UI 与引擎按绑定证据关联，协作投影只采有明确登录账户、人类提问和 Agent 回复关系的可见内容。 | 桌面库和旧转录经结构样本验证。CLI 可还原上游协作夹具中的人类会话。最终可读卡片能提供答复；协作投影本身没有模型 token 账本。纯网页、钉钉或云端记录不据此推算。[官方入口](https://docs.qwenwork.cn/getting-started/usage-entry) · [桌面数据库样本](https://github.com/alibaba/loongsuite-pilot/blob/3d9f44c08a2cb96d8a3878f1c6c69b24b30fb32c/tests/unit/inputs/qwen-work-cn-sqlite-input.test.ts) · [Flash 请求计量与关联字段](https://github.com/alibaba/loongsuite-pilot/blob/3d9f44c08a2cb96d8a3878f1c6c69b24b30fb32c/src/inputs/qwen-work-cn/qwen-work-cn-flash-usage.ts) · [协作样本](https://github.com/alibaba/loongsuite-pilot/blob/3d9f44c08a2cb96d8a3878f1c6c69b24b30fb32c/tests/helpers/qwen-work-collaboration-fixture.ts) · [本项目测试](../tests/test_qwen_work.py) |

## 桌面、浏览器、中文产品及云服务

| 入口 | 已有证据与边界 |
|---|---|
| ChatGPT / ChatGPT agent | 项目可读取受支持的本地消息缓存、特定结构的 JSON 对话树和导出 ZIP。OpenAI 的导出包含会话 JSON；agent 的远程浏览器运行在虚拟计算机上。恢复一段对话不能证明恢复了远程浏览器的所有步骤或原生 token。[账户导出](https://help.openai.com/en/articles/7260999-exporting-your-chatgpt-history-and-data) · [Agent 执行环境](https://openai.com/index/introducing-chatgpt-agent/) |
| Claude Chat / Cowork | 已验证兼容的桌面记录、审计镜像和会话响应格式。云端 Cowork 会话须在本机留下兼容记录才可读取。[Claude Cowork 的执行位置](https://support.claude.com/en/articles/13345190-get-started-with-claude-cowork) |
| Manus / Cue | 已从支持的桌面 IndexedDB 事件恢复会话、剔除宿主之间的镜像。Manus 还提供独立云计算机；现有程序没有账户级全历史采集器。[Manus 云计算机说明](https://www.manus.im/features/cloud-computer) · [桌面事件读取器](../parsers/desktop_sources.py) |
| Gemini 桌面、豆包网页、Perplexity 网页 | 按本地保存的证据判断。Gemini 的部分加密存储仅能确认人类角色和时间。豆包的兼容缓存可恢复已保存的消息。Perplexity 的公开阅读缓存需要单独确认提问者。只有元数据或公共网页时，相应内容、归属和用量各自标记。[桌面与浏览器读取器](../parsers/desktop_sources.py) · [浏览器消息格式](../parsers/_browser_chats.py) |
| Kimi Code、DeepSeek DSH、QClaw | 已验证的原生格式包括 Kimi 的 wire 及服务端记录、DSH v4 事件，以及 QClaw 使用的 OpenClaw 系 JSONL。DeepSeek 的其他存储代际各自验证。同一品牌的聊天 App、其他存储版本和云端任务各自验证。[CLI 格式明细](coverage-cli-2026-11-25.md) · [DSH 上游架构](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/architecture.md) |
| 腾讯 CodeBuddy | CodeBuddy Code 的 `projects/` 存放会话 JSONL 和子代理工具输出。WorkBuddy 桌面日志由独立适配器处理，CodeBuddy 自身各入口尚缺完整验收。[CodeBuddy 文件目录](https://www.codebuddy.cn/docs/cli/codebuddy-dir) |
| Lovable、Replit Agent、v0 | 三者在同一调查的 no-code 产品题中排名靠前。Lovable 的 Git 同步导出项目代码，Replit 的 checkpoint 记录项目状态，v0 提供账户历史和内容下载。现有项目未验收这些产品的完整账户会话格式；项目 ZIP、提交、checkpoint 本身不进入人类会话分母。[Lovable Git 同步](https://docs.lovable.dev/integrations/github) · [Replit checkpoint](https://docs.replit.com/replit-workspace/workspace-features/version-control) · [v0 账户历史](https://v0.app/docs/faqs) |

## 优先补哪些格式

1. **GitHub Copilot 的现代 VS Code JSONL、Cursor 的 IDE transcript 与 CLI 数据库。** 使用面大，且有可明确定位的本地数据。分别验证一条完整的人类指令、回复、工具回执、分叉或续跑，以及缺少原生用量时的留空策略。
2. **Antigravity、JetBrains AI / Junie、Devin Local、Warp。** 各取带版本的脱敏本机样本，先核对能否还原独立会话，再验证工具与费用。CLI 分册另列 OpenClaw 等产品的存储代际与待验证字段。
3. **云端和网页入口。** 独立验证官方导出或本机已经落盘的正文。只有索引、分享链接、源代码归档或授权范围不明的公共缓存时，应继续明示缺口。

本审计回答市场上哪些入口已有解析依据。每个人机器上实际找到哪些记录、能读到哪些字段，分别以当次运行的 `source_coverage.md`、`coverage_report.json` 和用量覆盖数为准。
